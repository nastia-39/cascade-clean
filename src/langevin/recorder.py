"""A fit recorded in the runs database of the earlier project (``Recorder``), so that it shows
on its dashboard: a run row, a step row and a snapshot for every temperature, the scene and
the results.

Bookkeeping only: nothing here enters the walk.  The database module is the earlier project's
(``../cascade/src/anneal/db.py``), imported as a library.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cascade" / "src"))
from anneal.db import Runs  # noqa: E402

from langevin.transport import score_run  # noqa: E402

__all__ = ["Recorder"]


class Recorder:
    """One run of the database, written as the fit goes."""

    def __init__(
        self,
        name: str,
        scene: dict[str, np.ndarray],
        params: dict[str, Any],
        objective: dict[str, Any],
        truth_k: list[int],
        score: Callable[[Any, float], tuple[float, float]],
        shown: Callable[[Any], dict[str, np.ndarray]],
        constant: Callable[[float], float],
        experiment: str | None = None,
        label: str = "",
    ) -> None:
        """``scene``: the arrays of the scene drawn, in the layout of the earlier project.
        ``params``: what the dashboard shows of the run, scalars and lists only.  ``score``:
        ``(state, t) -> (fit, truth)``, the mean held-out ``−log p_t`` of both without the
        law's constant; ``constant``: ``t ->`` what of ``log p_t`` involves neither a datum
        nor an endpoint, taken from the scores as they are written.  ``shown``: the arrays a
        state is stored as.  ``experiment``: the experiment (slug) the run is added to, made
        if there is none, with ``label``."""
        assert not any(isinstance(value, dict) for value in params.values())
        self.score, self.shown, self.constant = score, shown, constant
        self.count, self.truth_k = int(params["n"]), truth_k
        self.db = Runs.default()
        self.start = time.time()
        self.run_id = self.db.create(
            name, params, int(params.get("seed", 0)), commit=None, objective=objective
        )
        self.db.start(self.run_id)
        self.folder = self.db.path.parent / "snapshots" / self.run_id
        self.folder.mkdir(parents=True, exist_ok=True)
        np.savez(str(self.folder / "scene.npz"), **scene)
        if experiment:
            if self.db.experiment(experiment) is None:
                self.db.create_experiment(
                    experiment,
                    "Langevin dynamics of the atoms (cascade-clean, langevin.walk)",
                    "With a fixed number of unweighted atoms per level moved by Langevin dynamics "
                    "under the annealed objective, is the endpoint law recovered?",
                )
            self.db.add_to_experiment(experiment, self.run_id, label)
        self.seq = 0
        self.kept: list[int] = []  # the atoms of every level of the last state written

    def sink(self, row: dict[str, Any], state: Any) -> None:
        """The row of a temperature and the state there: a step row with the train and the
        held-out ``−ℓ(t)/N``, each with the law's constant, and a snapshot."""
        t = float(row["t"])
        constant = self.constant(t)
        fit, target = self.score(state, t)
        self.seq += 1
        self.kept = [int(count) for count in row["K"]]
        self.db.add_steps(
            [
                (
                    self.run_id,
                    self.seq,
                    0,
                    t,
                    float(row["nll"] / self.count - constant),
                    None,
                    None,
                    json.dumps([0.0] * len(self.kept)),
                    json.dumps(self.kept),
                    fit - constant if math.isfinite(fit) else None,
                    target - constant,
                )
            ]
        )
        path = self.folder / f"{self.seq:06d}.npz"
        np.savez(str(path), **self.shown(state))
        self.db.add_snapshot(self.run_id, self.seq, t, str(path))

    def finish(self, state: Any, kl: float, kl_se: float) -> None:
        """The fit as it ends, its divergence from the truth, and the run closed."""
        path = self.folder / "final.npz"
        np.savez(str(path), **self.shown(state))
        self.db.add_snapshot(self.run_id, -1, 0.0, str(path))
        nan = float("nan")
        rows = [
            SimpleNamespace(
                level=level, wfr=nan, wfr_rel=nan, separation=nan, alive=kept, truth_atoms=true
            )
            for level, (kept, true) in enumerate(zip(self.kept, self.truth_k, strict=False))
        ]
        rows.append(
            SimpleNamespace(
                level=-1,
                wfr=nan,
                wfr_rel=nan,
                separation=nan,
                alive=math.prod(self.kept),
                truth_atoms=math.prod(self.truth_k),
            )
        )
        divergence = SimpleNamespace(forward=kl, forward_se=kl_se, reverse=nan, reverse_se=nan)
        self.db.add_results(
            self.run_id, SimpleNamespace(rows=rows, ll_fit=nan, ll_truth=nan, divergence=divergence)
        )
        try:  # the transport distance to the true endpoint law, when the paths can be enumerated
            score_run(self.db, self.run_id)
        except Exception as err:  # noqa: BLE001 — a missing score must not lose the run
            print(f"transport distance not scored: {err!r}", flush=True)
        self.db.finish(self.run_id, time.time() - self.start, None)

    def failed(self, error: str) -> None:
        """The run closed with ``error``: it must not stay ``running``."""
        self.db.finish(self.run_id, time.time() - self.start, error)
