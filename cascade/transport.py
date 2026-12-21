"""Transport distance between a fitted and a true endpoint law (an evaluation, not part of the
algorithm; CLAUDE.md §1: a fit is judged by its endpoint law).

Both laws are finite sets of weighted endpoints, so the Wasserstein-2 distance is a linear
programme and is solved exactly: the least mass-weighted mean squared distance by which the
fitted endpoints must move to become the true ones, as a root, in data units.

Mass that sits on the right endpoint with the wrong weight must also be moved, across the cloud,
so the distance has a floor that no fit of the endpoints can go below: the weights are estimated
from N data.  The floor reported with it is the same distance for the true endpoints with level
weights counted from the training data; a ratio of 1 is as good as knowing the endpoints.

"""

from __future__ import annotations

from typing import Any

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
    # The two sets of sums have the same total, so the last is implied by the others; kept, it
    # disagrees with them in the last digit and the programme is found to have no solution.
    sums = sparse.vstack([rows, cols]).tocsr()[:-1]
    masses = np.concatenate([a / a.sum(), b / b.sum()])[:-1]
    # The stubs of scipy list no sparse CSR matrix for ``A_eq``; HiGHS takes one, and the
    # programme is too large to be held dense.
    held: Any = sums
    res = linprog(cost.ravel(), A_eq=held, b_eq=masses, bounds=(0, None), method="highs")
    if not res.success or res.fun is None:
        raise RuntimeError(res.message)
    return float(np.sqrt(max(res.fun, 0.0)))


def score(
    fit_levels: list[tuple[np.ndarray, np.ndarray]],
    truth_levels: list[tuple[np.ndarray, np.ndarray]],
    scales: np.ndarray,
    d: int,
    y: np.ndarray,
    fitted: np.ndarray | None = None,
) -> tuple[float, float] | None:
    """``(W₂, its floor)``, or ``None`` when there are too many paths to enumerate.
    ``fitted``: the scales of the fit, where they are not those of the truth."""
    counts = int(np.prod([int((np.asarray(w) > 0).sum()) for w, _ in fit_levels]))
    true_paths = int(np.prod([int((np.asarray(w) > 0).sum()) for w, _ in truth_levels]))
    if max(counts, true_paths) * true_paths > MAX_PAIRS or true_paths < 2:
        return None
    xt, pt = endpoints(truth_levels, scales, d)
    own = scales if fitted is None else fitted
    xf, pf = endpoints(fit_levels, own[: len(fit_levels)], d)  # it may have fewer levels
    ks = [int((np.asarray(w) > 0).sum()) for w, _ in truth_levels]
    pc = counted(xt, ks, np.asarray(y, float))
    keep = pc > 0
    return wasserstein2(xf, pf, xt, pt), wasserstein2(xt[keep], pc[keep], xt, pt)
