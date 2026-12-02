"""Record a fit of this project in the earlier project's runs database, so that it shows on the
same dashboard beside the earlier runs: a run row, a step row per logged state and per trial, a
birth or prune row per trial, a snapshot whenever the support changes, the scene and the results.

This is bookkeeping only; nothing here enters the algorithm.  The database module is the earlier
project's (`../cascade/src/anneal/db.py`), imported as a library; the layout of the rows and
files follows its recorder (`../cascade/src/core/record.py`).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cascade" / "src"))
from anneal.db import Runs  # noqa: E402

SCENE_KEYS = ("L", "k", "d", "n", "rho", "sigma", "snr", "seed", "eval_n", "tau", "rule_scale")


def point(state) -> dict[str, np.ndarray]:
    """A state as the dashboard reads it: ``weights_i`` (0 off the support) and ``atoms_i``
    as ``(b, vec A)`` row-major."""
    out = {}
    for i, (th, w, on) in enumerate(zip(state.theta, state.w, state.on, strict=True)):
        th, on = np.asarray(th, np.float64), np.asarray(on)
        out[f"weights_{i}"] = np.where(on, np.asarray(w, np.float64), 0.0)
        out[f"atoms_{i}"] = np.concatenate([th[:, :, 0], th[:, :, 1:].reshape(len(th), -1)], axis=1)
    return out


class DbRecorder:
    def __init__(self, name: str, scene: str | None, n: int, d: int, scales, sigma: float, truth_k: list[int],
                 extra: dict, experiment: str | None = None, label: str = "",
                 held: np.ndarray | None = None, truth=None, drawn: dict | None = None,
                 resume: str | None = None, elapsed: float = 0.0, group: str = "affine",
                 score=None, shown=None) -> None:  # fmt: skip
        """``scene``: a scene file of the earlier project, copied to the run; or ``None`` with
        ``drawn``, the arrays of a scene drawn here, written in the same layout.  ``resume``: the
        id of a recorded run to go on writing to, ``elapsed`` seconds into it.  ``group``: the
        rule, in the earlier project's word (``"affine"``, or ``"translation"``).  ``score``:
        ``(state, t) -> (fit, truth)``, the mean held-out ``−log p_t`` of both without the
        kernel's constant, for laws whose paths cannot be enumerated.  ``shown``: the arrays a
        state is stored as, if not ``point`` (a fit kept in other coordinates than the data's)."""
        self.held, self.truth, self.scales = held, truth, np.asarray(scales)
        self.score, self.shown_as = score, shown or point
        self.target: dict[float, float] = {}  # the truth's held-out score, per t
        self.db = Runs.default()
        self.n, self.d, self.truth_k = n, d, truth_k
        self.start = time.time() - elapsed
        self.trials: list[dict] = []
        self.base: dict | None = None  # the last logged state: nll per datum, K
        if resume:
            assert self.db.run(resume) is not None, f"no run {resume}"
            self.run_id = resume
            self.folder = self.db.path.parent / "snapshots" / self.run_id
            with self.db.conn:
                self.db.conn.execute("UPDATE runs SET status = 'running', finished = NULL, error = NULL WHERE id = ?", (resume,))
            self.seq = int(self.db.conn.execute("SELECT COALESCE(MAX(seq), 0) FROM steps WHERE run_id = ?", (resume,)).fetchone()[0])
            last = self.db.conn.execute("SELECT path FROM snapshots WHERE run_id = ? AND seq >= 0 ORDER BY seq DESC LIMIT 1", (resume,)).fetchone()
            self.shown = None
            if last:
                z = np.load(last[0])
                self.shown = [int((z[f"weights_{i}"] > 0).sum()) for i in range(len(truth_k))]
            return
        source = (self.db.run(Path(scene).parent.name) or {}) if scene else {}
        params = {k: v for k, v in (source.get("params") or {}).items() if k in SCENE_KEYS}
        params.setdefault("L", len(truth_k))
        params.setdefault("k", truth_k[0] if len(set(truth_k)) == 1 else truth_k)
        params.setdefault("rho", float(scales[1] / scales[0]) if len(scales) > 1 else 0.5)
        params.update(d=d, n=n, sigma=sigma, group=group, precision="float32",
                      algorithm="cascade-clean", **extra)  # fmt: skip
        if scene:
            params["scene_of"] = Path(scene).parent.name
        # the dashboard shows every parameter as one pill: scalars and lists only
        assert not any(isinstance(v, dict) for v in params.values())
        objective = {"priors": [{"Gaussian": {"variance": 1.0 / d}}, {"uniform weights": {}}, {"Laplace evidence": {}}]}
        self.run_id = self.db.create(name, params, int(params.get("seed", 0)), commit=None, objective=objective)
        self.db.start(self.run_id)
        self.folder = self.db.path.parent / "snapshots" / self.run_id
        self.folder.mkdir(parents=True, exist_ok=True)
        if scene:
            shutil.copyfile(scene, self.folder / "scene.npz")
        else:
            np.savez(str(self.folder / "scene.npz"), **drawn)
        if experiment:
            if self.db.experiment(experiment) is None:
                self.db.create_experiment(
                    experiment, "Clean-room algorithm (cascade-clean, ALGORITHM.md)",
                    "Does the algorithm derived in the clean room recover the endpoint law and the levels "
                    "on the scenes the earlier code was run on?",
                )  # fmt: skip
            self.db.add_to_experiment(experiment, self.run_id, label)
        self.seq = 0
        self.shown: list[int] | None = None  # the support of the last snapshot

    # --- rows ----------------------------------------------------------------------------

    def _step(self, t: float, base: dict) -> None:
        self.seq += 1
        k = base["K"]
        self.db.add_steps([(self.run_id, self.seq, 0, float(t), float(base["nll"]), None, None,
                            json.dumps([0.0] * len(k)), json.dumps(k), base["eval"], base["target"])])  # fmt: skip

    def held_out(self, state, t: float) -> tuple[float | None, float | None]:
        """Held-out ``−ℓ(t)/N`` of the state and of the truth, at the same ``t``, with the
        kernel's constant as in the train column."""
        const = 0.5 * self.d * math.log(2.0 * math.pi * t)
        if self.score is not None:
            fit, target = self.score(state, t)
            return (fit + const if math.isfinite(fit) else None), target + const
        if self.held is None or self.truth is None:
            return None, None
        from clean.scene import nll

        if t not in self.target:
            self.target[t] = float(nll(self.truth, self.held, self.scales, t).mean()) + const
        score = float(nll(state, self.held, self.scales, t).mean()) + const
        return (score if math.isfinite(score) else None), self.target[t]

    def _trial(self, row: dict, won: bool) -> None:
        """A birth row (split, insert) or a prune row (remove, merge) at the present ``seq``."""
        if row["try"] in ("promote", "demote"):  # a transfer between levels: the step row alone
            return
        delta = row.get("delta")
        delta = None if delta is None or not math.isfinite(delta) else float(delta)
        lv = int(row["level"])
        if row["try"] in ("split", "insert"):
            gain = None if delta is None else -delta / self.n  # nats per datum
            self.db.add_birth((self.run_id, self.seq, float(row["t"]), lv, json.dumps([lv, int(row.get("atom", -1))]),
                               gain, row.get("excess"), float(row.get("eps", 0.0)), row.get("a"), int(won), 0,
                               json.dumps([]), row.get("logg")))  # fmt: skip
        else:
            self.db.add_prune((self.run_id, self.seq, float(row["t"]), lv, int(row.get("atom", -1)), delta,
                               row.get("d_nll"), row.get("points"), row.get("d_rest"), int(won), 0.0))  # fmt: skip

    def _winner(self) -> dict | None:
        """The trial `Fit.best` kept: creations are tried first, removals only if none passed."""
        for kinds in (("split", "insert"), ("remove", "merge"), ("promote", "demote")):
            passed = [r for r in self.trials if r["try"] in kinds and r["verdict"] in ("lower", "accepted")]
            if passed:
                return min(passed, key=lambda r: -math.inf if r["verdict"] == "accepted" else r["delta"])
        return None

    def sink(self, row: dict, state) -> None:
        if "try" in row:
            self.trials.append(row)
            return
        if state is None or "nll" not in row:
            return
        nll = row["nll"] / self.n + 0.5 * self.d * math.log(2.0 * math.pi * row["t"])
        k = [int(c) for c in row["K"]]
        won = self._winner() if self.base is not None and k != self.base["K"] else None
        for r in self.trials:  # the refused ones, each at the state it was tried from
            if r is not won:
                self._step(r["t"], self.base)
                self._trial(r, False)
        score, target = self.held_out(state, float(row["t"]))
        self.base = {"nll": nll, "K": k, "eval": score, "target": target}
        self._step(row["t"], self.base)  # the state itself, with the trial that led to it
        if won is not None:
            self._trial(won, True)
        self.trials = []
        if k != self.shown:
            path = self.folder / f"{self.seq:06d}.npz"
            np.savez(str(path), **self.shown_as(state))
            self.db.add_snapshot(self.run_id, self.seq, float(row["t"]), str(path))
            self.shown = k

    def finish(self, state, kl: float | None, kl_se: float | None, error: str | None = None) -> None:
        for r in self.trials:
            self._step(r["t"], self.base)
            self._trial(r, False)
        path = self.folder / "final.npz"
        np.savez(str(path), **self.shown_as(state))
        self.db.add_snapshot(self.run_id, -1, 0.0, str(path))
        counts = [int(np.asarray(on).sum()) for on in state.on]
        nan = float("nan")
        rows = [SimpleNamespace(level=i, wfr=nan, wfr_rel=nan, separation=nan, alive=c, truth_atoms=self.truth_k[i])
                for i, c in enumerate(counts)]  # fmt: skip
        rows.append(SimpleNamespace(level=-1, wfr=nan, wfr_rel=nan, separation=nan, alive=int(np.prod(counts)),
                                    truth_atoms=int(np.prod(self.truth_k))))  # fmt: skip
        div = None if kl is None else SimpleNamespace(forward=kl, forward_se=nan if kl_se is None else kl_se,
                                                      reverse=nan, reverse_se=nan)  # fmt: skip
        self.db.add_results(self.run_id, SimpleNamespace(rows=rows, ll_fit=nan, ll_truth=nan, divergence=div))
        try:  # the transport distance to the true endpoint law, when the paths can be enumerated
            from transport import score_run

            score_run(self.db, self.run_id)
        except Exception as err:  # noqa: BLE001 — a missing score must not lose the run
            print(f"transport distance not scored: {err!r}", flush=True)
        self.db.finish(self.run_id, time.time() - self.start, error)
