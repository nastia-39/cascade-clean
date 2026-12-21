"""Atoms of a level that are one made one: what a fit is rid of before a level is added.

Atoms of a fit that start together stay together until the kernel can tell their data apart:
at a temperature ``t`` a group of the data is held by many atoms at one place.  Two atoms of
the level ``l`` are taken as one where they are nearer than ``within · √t`` in what they move
a state by,

    s_l ‖θ_i − θ_j‖ ≤ within · √t,

and so is every atom joined to them through others (the groups are the connected ones).  A
group becomes one atom: its weight the sum of theirs, itself their mean by weight, which
leaves the endpoint law as it was up to the distance ``within · √t``.  An atom whose logit
is at its least holds nothing and is left out.

Done in NumPy on the host: the number of atoms of a level changes, which no compiled step
can do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from cascade.base import jx
from cascade.base.geometry import Point
from cascade.density.euclidean import (
    AffineMaps,
    Coordinates,
    Level,
    Logits,
    Shifts,
)
from cascade.record.joined import Joined

__all__ = ["Merge"]

type Reals = npt.NDArray[np.floating[Any]]


@dataclass(frozen=True)
class Merge:
    """The merge of the top of this file."""

    within: float = 0.1
    """How near two atoms are to be one, in ``√t``.  Chosen, not derived."""

    def groups(self, atoms: Reals, reach: float) -> npt.NDArray[np.intp]:
        """``(K,)``: for every row of ``atoms`` ``(K, ·)`` the number of its group, the rows
        joined through distances no more than ``reach`` (``cascade.record.joined``)."""
        return Joined(self.within).groups(atoms, reach)

    def of_level(self, level: Level, scale: float, t: float) -> Level:
        """The level with its atoms that are one made one."""
        logits = np.asarray(level.logits.value, np.float64)
        held = Joined(self.within).holding(logits)
        leaves = [np.asarray(leaf, np.float64)[held] for leaf in jx.tree_leaves(level.atoms)]
        flat = np.concatenate([leaf.reshape(leaf.shape[0], -1) for leaf in leaves], axis=1)
        weights = np.exp(logits[held] - logits[held].max())
        group = self.groups(scale * flat, self.within * float(np.sqrt(t)))
        count, dtype = int(group.max()) + 1, level.logits.value.dtype
        total = np.bincount(group, weights, count)

        def mean(leaf: Reals) -> Any:
            rows = leaf.reshape(leaf.shape[0], -1) * weights[:, None]
            summed = np.zeros((count, rows.shape[1]))
            np.add.at(summed, group, rows)
            return jx.asarray((summed / total[:, None]).reshape(count, *leaf.shape[1:]), dtype)

        merged = [mean(leaf) for leaf in leaves]
        atoms = (
            AffineMaps(merged[0], merged[1])
            if isinstance(level.atoms, AffineMaps)
            else Shifts(merged[0])
        )
        return Level(atoms, Logits(jx.asarray(np.log(total / total.sum()), dtype)))

    def __call__(self, x: Point[Coordinates], scales: list[float], t: float) -> Point[Coordinates]:
        """``x`` with the atoms of every level that are one at ``t`` made one; ``scales``
        are those of its levels."""
        levels = tuple(
            self.of_level(level, scale, t)
            for level, scale in zip(x.value.levels, scales, strict=True)
        )
        return Point(Coordinates(levels))
