"""What the things of a cascade are numbered by, and the structures so numbered.

Two numberings are in use and they are two types:

    LevelIdx    which level, ``l``: an integer known when a function is traced
    AtomIdx     which atom of a level, for many paths at once: an array of integers

A structure takes the index it is numbered by and no other:

    PerLevel[T]    one ``T`` for every level, read with a ``LevelIdx``
    Paths          for every path the atom it takes on every level; read with a ``LevelIdx``
                   it gives the ``AtomIdx`` of that level
    the atoms      (``cascade.density.euclidean``) are read with an ``AtomIdx``

A ``LevelIdx`` is had from a ``PerLevel`` (``items``), which knows how many levels there are:
none is made by arithmetic, and the level after the last is ``None`` (``after``), not a number.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import NewType

import equinox as eqx
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen

__all__ = ["AtomIdx", "LevelIdx", "Paths", "PerLevel"]


LevelIdx = NewType("LevelIdx", int)
"""Which level, ``l = 0, …, L − 1``, the coarsest first."""


class AtomIdx(Frozen):
    """Which atom of one level, for each of many paths."""

    value: Array = eqx.field(converter=jx.asarray)
    """``(…,)`` integers in ``0, …, Q − 1``."""

    @property
    def shape(self) -> tuple[int, ...]:
        """``(…,)``: the paths."""
        return self.value.shape

    def take(self, table: Array) -> Array:
        """``(…, *rest)``: the rows of ``table`` ``(Q, *rest)`` of these atoms."""
        return table[self.value]


class PerLevel[T](Frozen):
    """One ``T`` for every level, the coarsest first."""

    each: tuple[T, ...]

    @classmethod
    def of(cls, each: Iterable[T]) -> PerLevel[T]:
        """``each`` in the order of the levels; a ``PerLevel`` is given back as it is."""
        return each if isinstance(each, PerLevel) else PerLevel(tuple(each))

    def __getitem__(self, level: LevelIdx) -> T:
        return self.each[level]

    def __len__(self) -> int:
        return len(self.each)

    def __iter__(self) -> Iterator[T]:
        return iter(self.each)

    @property
    def first(self) -> T:
        """That of the coarsest level."""
        return self.each[0]

    def items(self) -> Iterator[tuple[LevelIdx, T]]:
        """Every level with what it has, the coarsest first."""
        return ((LevelIdx(index), item) for index, item in enumerate(self.each))

    def reversed_items(self) -> Iterator[tuple[LevelIdx, T]]:
        """Every level with what it has, the finest first."""
        return reversed(tuple(self.items()))

    def after(self, level: LevelIdx) -> T | None:
        """That of the next finer level; none after the last."""
        return self.each[level + 1] if level + 1 < len(self.each) else None

    def is_first(self, level: LevelIdx) -> bool:
        """``level`` is the coarsest: no level is before it."""
        return level == 0

    def map[U](self, f: Callable[[T], U]) -> PerLevel[U]:
        """``f`` of that of every level."""
        return PerLevel(tuple(f(item) for item in self.each))


class Paths(Frozen):
    """For each of many paths, the atom it takes on every level."""

    value: Array = eqx.field(converter=jx.asarray)
    """``(…, L)`` integers: ``κ_l`` for the level ``l`` along the last axis."""

    @property
    def shape(self) -> tuple[int, ...]:
        """``(…,)``: the paths."""
        return self.value.shape[:-1]

    def __getitem__(self, level: LevelIdx) -> AtomIdx:
        return AtomIdx(self.value[..., level])
