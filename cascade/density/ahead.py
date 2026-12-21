"""The heaviest prefixes of a datum, with the finer levels spread as their atoms are.

A prefix is the atoms a path takes on the first levels.  One that has reached the state
``x`` after the level ``l`` with the mass ``π`` is scored as if the levels after ``l`` moved
the endpoint about ``x`` as a Gaussian of their own mean and variance,

    log π − |y − x − μ_l|² / 2(t + ρ_l),
    μ_l = Σ_{m>l} s_m Σ_i w_i b_i,        ρ_l = Σ_{m>l} s_m² Σ_i w_i ‖b_i − b̄‖² / d,

the atoms ``b`` and the weights ``w`` those of the point: no scale and no prior is in it but
through them.  The guess is chosen, not derived; after the last level it is the path's own
score.  ``found`` gives every atom of the last level after each prefix kept, as
``cascade.density.search.Fan`` does.

Shifts alone, seen through a Gaussian.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen
from cascade.base.index import Paths, PerLevel
from cascade.density.euclidean import Coordinates, Level, Shifts
from cascade.density.model import Model

__all__ = ["Ahead"]


class Ahead(Frozen):
    """The search of the top of this file."""

    width: int = eqx.field(static=True)
    """``W``: the prefixes kept for a datum at every level."""

    def __check_init__(self) -> None:
        if self.width <= 0:
            raise ValueError("a prefix at least is kept")

    def shifts(self, level: Level) -> Array:
        """``(Q, d)``: the shifts of ``level``."""
        atoms = level.atoms
        if not isinstance(atoms, Shifts):
            raise NotImplementedError("the finer levels are spread as shifts are")
        return atoms.value

    def finer(self, coordinates: Coordinates, model: Model) -> PerLevel[tuple[Array, Array]]:
        """``(μ_l, ρ_l)`` for every level ``l``: the mean ``(d,)`` and the variance of a
        coordinate of what the levels after it add; none after the last."""

        def of_level(numbered: tuple[int, Level]) -> tuple[Array, Array]:
            index, level = numbered
            moves = tuple(model.scales)[index] * self.shifts(level)
            weights = jnp.exp(level.logits.log_weights())
            mean = weights @ moves
            return mean, jnp.sum(weights * jnp.sum((moves - mean) ** 2, axis=1)) / moves.shape[1]

        own = [of_level(numbered) for numbered in enumerate(coordinates.levels)]
        nothing = (jx.zeros((coordinates.dimension,), model.dtype), jx.zeros((), model.dtype))
        after = [
            (
                sum((mean for mean, _ in own[index + 1 :]), nothing[0]),
                sum((wide for _, wide in own[index + 1 :]), nothing[1]),
            )
            for index in range(len(own))
        ]
        return PerLevel[tuple[Array, Array]].of(after)

    def prefixes(self, coordinates: Coordinates, model: Model, point: Array, levels: int) -> Array:
        """``(P, levels)``: the atoms the ``P = min(W, Q_0 ⋯)`` heaviest prefixes of the datum
        ``point`` ``(d,)`` take on the first ``levels`` levels, heaviest first."""
        odds, finer, t = (
            coordinates.log_weights(),
            self.finer(coordinates, model),
            model.temperature,
        )
        states = model.origin(coordinates, (1,))
        masses = jx.zeros((1,), model.dtype)
        paths = jx.zeros((1, levels), int)
        for level, its in list(coordinates.levels.items())[:levels]:
            room = its.atoms.count
            placed = states[:, None, :] + model.scales[level] * self.shifts(its)[None]
            mass = masses[:, None] + odds[level][None, :]
            mean, wide = finer[level]
            mark = mass - 0.5 * jnp.sum((point - placed - mean) ** 2, axis=-1) / (t + wide)
            best = jx.top_k(mark.reshape(-1), min(self.width, states.shape[0] * room))[1]
            before, taken = best // room, best % room
            states, masses = placed[before, taken], mass[before, taken]
            paths = paths[before].at[:, level].set(taken)
        return paths

    def found(self, coordinates: Coordinates, model: Model, batch: Array) -> Paths:
        """``P · Q_L`` paths for each datum of ``batch`` ``(B, d)``: its heaviest prefixes of
        the levels before the last, and every atom of the last level after each."""
        depth = coordinates.depth
        room = tuple(coordinates.levels)[-1].atoms.count

        def one(point: Array) -> Array:
            before = self.prefixes(coordinates, model, point, depth - 1)
            ends = jnp.tile(jx.arange(room), before.shape[0])[:, None]
            return jnp.concatenate([jnp.repeat(before, room, axis=0), ends], axis=1)

        return Paths(jx.vmap(one)(batch))
