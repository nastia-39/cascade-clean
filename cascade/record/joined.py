"""Which atoms of a level are one: the rule ``cascade.density.merged`` makes them one by, in
NumPy alone, so that what reads the store may count them too.

Two atoms of the level ``l`` are one at the temperature ``t`` where they are nearer than
``within · √t`` in what they move a state by, ``s_l ‖θ_i − θ_j‖``, and so is every atom
joined to them through others.  An atom whose weight is the least a weight may be holds
nothing and is none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["EMPTY", "Joined"]

type Reals = npt.NDArray[np.floating[Any]]

EMPTY = -80.0
"""The logarithm of the weight of an atom that holds nothing: ``LEAST_LOGIT`` of
``cascade.density.euclidean``."""


@dataclass(frozen=True)
class Joined:
    """The rule of the top of this file."""

    within: float = 0.1
    """How near two atoms are to be one, in ``√t``.  Chosen, not derived."""

    def groups(self, atoms: Reals, reach: float) -> npt.NDArray[np.intp]:
        """``(K,)``: for every row of ``atoms`` ``(K, ·)`` the number of its group, the rows
        joined through distances no more than ``reach``."""
        apart = np.linalg.norm(atoms[:, None] - atoms[None], axis=-1)
        group = np.arange(len(atoms))
        for _ in range(len(atoms)):  # the least number of a group spreads along its links
            spread = np.where(apart <= reach, group[None], len(atoms)).min(axis=1)
            if np.array_equal(spread, group):
                break
            group = spread
        return np.unique(group, return_inverse=True)[1]

    def holding(self, logged: Reals) -> npt.NDArray[np.bool_]:
        """Which atoms hold something, from the logarithms of their weights ``(Q,)``; the
        heaviest, where none does."""
        held = logged > EMPTY + 1e-6
        return held if held.any() else logged >= logged.max()

    def count(self, atoms: Reals, weights: Reals, scale: float, t: float) -> int:
        """The atoms of a level that are apart at ``t``: ``atoms`` ``(Q, ·)`` row by row,
        ``weights`` ``(Q,)`` and ``scale`` those of the level."""
        tiny = np.finfo(np.float64).tiny
        held = self.holding(np.log(np.maximum(np.asarray(weights, np.float64), tiny)))
        flat = np.asarray(atoms, np.float64)[held]
        return int(self.groups(scale * flat, self.within * float(np.sqrt(t))).max()) + 1
