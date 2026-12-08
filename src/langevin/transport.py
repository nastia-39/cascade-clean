"""Transport distance between a fitted and a true endpoint law (an evaluation, not part of the
algorithm; CLAUDE.md §1: a fit is judged by its endpoint law).

Both laws are finite sets of weighted endpoints, so the Wasserstein-2 distance is a linear
programme and is solved exactly: the least mass-weighted mean squared distance by which the
fitted endpoints must move to become the true ones, as a root, in data units.

Mass that sits on the right endpoint with the wrong weight must also be moved, across the cloud,
so the distance has a floor that no fit of the endpoints can go below: the weights are estimated
from N data.  The floor reported with it is the same distance for the true endpoints with level
weights counted from the training data; a ratio of 1 is as good as knowing the endpoints.

    python langevin/transport.py <run id> ...      score recorded runs and store the result in the runs database
    python langevin/transport.py --all         every finished run small enough to enumerate
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

MAX_PAIRS = 1_500_000  # fitted endpoints times true endpoints: the size of the programme


def endpoints(
    levels: list[tuple[np.ndarray, np.ndarray]], scales: np.ndarray, d: int
) -> tuple[np.ndarray, np.ndarray]:
    """Every endpoint and its weight.  ``levels``: per level ``(weights, atoms)`` with atoms as
    ``(b, vec A)`` row-major, or ``b`` alone for the translation rule; off-support atoms have
    weight 0 and are dropped."""
    x, pi = np.zeros((1, d)), np.ones(1)
    for (w, a), s in zip(levels, scales, strict=True):
        keep = np.asarray(w) > 0
        w, a = np.asarray(w, float)[keep], np.asarray(a, float)[keep]
        b = a[:, :d]
        step = (
            b[None]
            if a.shape[1] == d
            else b[None] + np.einsum("kij,pj->pki", a[:, d:].reshape(-1, d, d), x)
        )
        x = (x[:, None] + s * step).reshape(-1, d)
        pi = (pi[:, None] * (w / w.sum())[None]).reshape(-1)
    return x, pi


def counted(xt: np.ndarray, ks: list[int], y: np.ndarray) -> np.ndarray:
    """Path weights as products of level weights counted from the data, each datum given to its
    nearest true endpoint."""
    near = np.concatenate(
        [
            np.argmin(((c[:, None] - xt[None]) ** 2).sum(-1), 1)
            for c in np.array_split(y, max(1, len(y) * len(xt) // 2_000_000))
        ]
    )
    idx = np.stack(np.unravel_index(near, ks), 1)
    pi = np.ones(1)
    for i, k in enumerate(ks):
        pi = (pi[:, None] * (np.bincount(idx[:, i], minlength=k) / len(y))[None]).reshape(-1)
    return pi


def wasserstein2(xa: np.ndarray, a: np.ndarray, xb: np.ndarray, b: np.ndarray) -> float:
    """Exact W₂ between ``Σ a_i δ_{xa_i}`` and ``Σ b_j δ_{xb_j}``."""
    n, m = len(a), len(b)
    cost = ((xa[:, None] - xb[None]) ** 2).sum(-1)
    rows = sparse.kron(sparse.eye(n), np.ones((1, m)), format="csr")  # Σ_j γ_ij = a_i
    cols = sparse.kron(np.ones((1, n)), sparse.eye(m), format="csr")  # Σ_i γ_ij = b_j
    res = linprog(cost.ravel(), A_eq=sparse.vstack([rows, cols]), b_eq=np.concatenate([a / a.sum(), b / b.sum()]),
                  bounds=(0, None), method="highs")  # fmt: skip
    if not res.success:
        raise RuntimeError(res.message)
    return float(np.sqrt(max(res.fun, 0.0)))


def score(fit_levels, truth_levels, scales, d, y) -> tuple[float, float] | None:
    """``(W₂, its floor)``, or ``None`` when there are too many paths to enumerate."""
    counts = int(np.prod([int((np.asarray(w) > 0).sum()) for w, _ in fit_levels]))
    true_paths = int(np.prod([int((np.asarray(w) > 0).sum()) for w, _ in truth_levels]))
    if max(counts, true_paths) * true_paths > MAX_PAIRS or true_paths < 2:
        return None
    xt, pt = endpoints(truth_levels, scales, d)
    xf, pf = endpoints(fit_levels, scales, d)
    ks = [int((np.asarray(w) > 0).sum()) for w, _ in truth_levels]
    pc = counted(xt, ks, np.asarray(y, float))
    keep = pc > 0
    return wasserstein2(xf, pf, xt, pt), wasserstein2(xt[keep], pc[keep], xt, pt)


def _levels(z) -> list[tuple[np.ndarray, np.ndarray]]:
    n = sum(1 for k in z.files if k.startswith("weights_"))
    return [(z[f"weights_{i}"], z[f"atoms_{i}"]) for i in range(n)]


def score_run(db, run_id: str) -> tuple[float, float] | None:
    """Score a recorded run from its ``scene.npz`` and ``final.npz`` and store the result."""
    run = db.run(run_id)
    folder = db.path.parent / "snapshots" / run_id
    if run is None or not (folder / "scene.npz").exists() or not (folder / "final.npz").exists():
        return None
    params = run["params"]
    if params.get("start") == "ones" or params.get("group", "translation") not in (
        "translation",
        "affine",
    ):
        return None
    scene, final = np.load(folder / "scene.npz"), np.load(folder / "final.npz")
    d = int(scene["data"].shape[1])
    truth, fit = _levels(scene), _levels(final)
    if any(a.shape[1] not in (d, d + d * d) for _, a in truth + fit) or len(truth) != len(fit):
        return None
    out = score(fit, truth, np.asarray(scene["scales"], float), d, scene["data"])
    if out is not None:
        db.add_transport(run_id, *out)
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cascade" / "src"))
    from anneal.db import Runs

    db = Runs.default()
    ids = sys.argv[1:]
    if ids == ["--all"]:
        ids = [r["id"] for r in db.runs() if r["status"] == "done"]
    for rid in ids:
        try:
            out = score_run(db, rid)
        except Exception as err:  # noqa: BLE001 — one unreadable run must not stop the rest
            out = None
            print(rid, "failed:", repr(err)[:100], flush=True)
            continue
        print(
            rid,
            "not scored"
            if out is None
            else f"W2 {out[0]:.5g}, floor {out[1]:.5g}, ratio {out[0] / out[1]:.3f}",
            flush=True,
        )
