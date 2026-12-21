"""The level that is fitted at a temperature, and the cascade up to it.

A level adds no more than its scale squared to the endpoint law (``cascade.density.budget``),
so nothing of the level ``l`` can be told apart while ``t`` is above ``s_l²``.  The level fitted
at ``t`` is the finest that can be:

    l(t) = the last l with s_l² ≥ t,        the first level where there is none.

The levels before it are the coarse ones, those after it the fine ones.  The cascade up to it
is the cascade of the levels ``0, …, l(t)`` alone, at the same temperature: the fine levels
are left out, which is what they are while every atom of theirs is at the origin.

The band of a level, ``(s_{l+1}², s_l²]``, is chosen, not derived: a level need not be told
apart whole by the end of its band.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.index import PerLevel
from cascade.density.euclidean import Coordinates
from cascade.density.model import Model

__all__ = ["Current"]


class Current(Frozen):
    """The rule of the top of this file."""

    def level(self, model: Model) -> Array:
        """``l(t)`` at the temperature of ``model``, an integer."""
        squares = jnp.stack([scale**2 for scale in model.scales])
        reached = jnp.sum(squares >= model.temperature)
        return jnp.clip(reached - 1, 0, squares.shape[0] - 1)

    def count(self, x: Point[Coordinates], model: Model) -> Array:
        """The levels of the cascade fitted at ``x``: those up to the level fitted at the
        temperature of ``model``."""
        return self.level(model) + 1

    def upto(
        self, count: int, x: Point[Coordinates], model: Model
    ) -> tuple[Point[Coordinates], Model]:
        """The first ``count`` levels of ``x``, and their model at the temperature of
        ``model``."""
        levels = tuple(x.value.levels)[:count]
        scales = PerLevel(tuple(model.scales)[:count])
        return Point(Coordinates(levels)), Model(scales, model.law, model.temperature)

    def within(self, x: Point[Coordinates], moved: Point[Coordinates]) -> Point[Coordinates]:
        """``x`` with its first levels those of ``moved``, the others as they were."""
        kept = tuple(x.value.levels)[moved.value.depth :]
        return Point(Coordinates((*moved.value.levels, *kept)))

    def each[R](
        self, x: Point[Coordinates], model: Model, of: Callable[[Point[Coordinates], Model], R]
    ) -> R:
        """``of`` the cascade up to the level fitted at the temperature of ``model``.  What
        ``of`` gives is to have one shape whatever the levels it is given."""

        def among(count: int) -> Callable[[], R]:
            return lambda: of(*self.upto(count, x, model))

        return jx.switch(
            self.count(x, model) - 1, [among(count + 1) for count in range(x.value.depth)]
        )
