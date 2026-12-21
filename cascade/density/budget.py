"""The budget of a level: what its measure may add to the endpoint law.

A level ``l`` with the atoms ``b_i`` and the weights ``w_i`` moves a state by ``s_l b`` with
the mean square

    s_l² U_l,        U_l = Σ_i w_i ‖b_i‖²,

and the levels are drawn apart, so the mean squares add: that of an endpoint is
``Σ_l s_l² U_l``.  The prior of this file is that no level adds more than its scale squared,

    U_l ≤ 1,

in place of every coordinate of every atom being ``N(0, 1/d)``.  ``U_l`` is of the measure of
the level: atoms that are one count once, whatever their number, and an atom of no weight
counts for nothing.

A point is held to it by one factor for the atoms of a level (``Budget.held``),

    b_i ← b_i / √max(1, U_l),

which is what the multiplier of the bound does to the atoms where a step is that of the data
they hold (``cascade.dynamics.held``): the charge of an atom is ``ν_l w_i ‖b_i‖²`` and the
data it holds are ``N w_i``, so every atom of the level is drawn in by the same part.  The
weights are left as they are.

Shifts alone.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from cascade.base.geometry import Frozen, Point
from cascade.base.index import PerLevel
from cascade.base.jx import Scalar
from cascade.density.euclidean import Coordinates, Level, Shifts

__all__ = ["Budget"]


class Budget(Frozen):
    """The prior of the top of this file."""

    def shifts(self, level: Level) -> Array:
        """``(Q, d)``: the shifts of ``level``."""
        atoms = level.atoms
        if not isinstance(atoms, Shifts):
            raise NotImplementedError("the budget of a level is that of shifts alone")
        return atoms.value

    def of_level(self, level: Level) -> Scalar:
        """``U_l`` of ``level``."""
        weights = jnp.exp(level.logits.log_weights())
        return jnp.sum(weights * jnp.sum(self.shifts(level) ** 2, axis=1))

    def used(self, coordinates: Coordinates) -> PerLevel[Scalar]:
        """``U_l`` of every level."""
        return coordinates.levels.map(self.of_level)

    def held(self, x: Point[Coordinates]) -> Point[Coordinates]:
        """The point with the atoms of every level over its budget drawn in to it, by one
        factor a level; a level within its budget is as it was."""

        def of_level(level: Level) -> Level:
            over = jnp.maximum(self.of_level(level), 1.0)
            return Level(Shifts(self.shifts(level) / jnp.sqrt(over)), level.logits)

        return Point(Coordinates(x.value.levels.map(of_level)))
