"""A table of paths, and its rows grouped by the atoms they share (ALGORITHM.md §9).

A path is the slot of its atom on every level.  The sums of the algorithm run over the rows of
a table of paths; full enumeration is the table of every path through the atoms.

**Every row is a path through atoms.**  A slot of a level that holds no atom
(``AtomicMeasure.support``) is on no path of a table: such a path is no part of the model, and
nothing is evaluated on it or differentiated through it.  ``PathTable.through`` makes the
table of a cascade's levels and ``PathTable.lies_in`` says whether a table is one.

Rows that share their atoms up to a level share the input state of the next one, and rows that
share their atoms from a level on share how that level's atom moves the endpoint.  A sum over
rows of a product of two such factors is then a sum over groups, with one factor summed inside
each group first: the same sum in another order, and far fewer large terms
(``clear.affine``).

A table is made outside compiled code: the number of groups is read from its rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .measure import AtomicMeasure

__all__ = ["Grouping", "PathTable"]


class Grouping(eqx.Module):
    """The rows of a table in groups."""

    group: Array
    """``(rows,)``: the group of every row."""
    first: Array
    """``(groups,)``: one row of every group."""

    @classmethod
    def by(cls, keys: Array) -> Self:
        """Rows with the same integers ``keys`` ``(rows, k)`` are one group."""
        first, group = jx.unique_rows(keys)
        return cls(group, first)

    @property
    def size(self) -> int:
        """The number of groups."""
        return self.first.shape[0]


class PathTable(eqx.Module):
    """Paths, and for every level their rows grouped two ways."""

    slots: Array
    """``(rows, L)``: the slot of the atom of every row on every level."""
    before: tuple[Grouping, ...]
    """Per level: the rows that share their atoms up to and including the level."""
    after: tuple[Grouping, ...]
    """Per level: the rows that share their atoms from the level on."""

    @classmethod
    def of(cls, slots: Array) -> Self:
        """The table of the given paths ``(rows, L)``."""
        levels = range(slots.shape[1])
        before = tuple(Grouping.by(slots[:, : level + 1]) for level in levels)
        after = tuple(Grouping.by(slots[:, level:]) for level in levels)
        return cls(slots, before, after)

    @classmethod
    def through(cls, levels: Sequence[AtomicMeasure[Any]]) -> Self:
        """Full enumeration: every path through the atoms of the levels, and no other."""
        held = [jx.flatnonzero(level.support) for level in levels]
        places = jx.grid([slots.shape[0] for slots in held])
        columns = [slots[places[:, index]] for index, slots in enumerate(held)]
        return cls.of(jnp.stack(columns, axis=1))

    def lies_in(self, levels: Sequence[AtomicMeasure[Any]]) -> bool:
        """Whether every row is a path through atoms of the levels."""
        held = [level.support[self.slots[:, index]] for index, level in enumerate(levels)]
        return bool(jnp.all(jnp.stack(held)))

    @property
    def rows(self) -> int:
        """The number of paths."""
        return self.slots.shape[0]

    @property
    def depth(self) -> int:
        """``L``."""
        return self.slots.shape[1]
