"""The cascade as a density: what of it the walk does not move (``Model``: the scales and
how an endpoint is seen), and with the ``Coordinates`` of a point (``cascade.density.euclidean``),
where a path ends and what a path and a datum weigh together.

A path takes one atom of every level and moves a state from the origin, ``x_0 = 0``,
``x_{l+1} = x_l + s_l φ(x_l; θ)`` (CLAUDE.md §1); a datum is the endpoint seen through the law
of ``cascade.laws.observation`` at the temperature ``t``: ``k_t`` for the Gaussian of the page.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen
from cascade.base.index import LevelIdx, Paths, PerLevel
from cascade.base.jx import Scalar
from cascade.density.euclidean import Coordinates, Level
from cascade.laws.data import ObservedData
from cascade.laws.observation import Observation

__all__ = ["Model", "States"]


def _scales(scales: Array | PerLevel[Array]) -> PerLevel[Array]:
    if isinstance(scales, PerLevel):
        return scales
    given = jx.asarray(scales)
    return PerLevel(tuple(given[index] for index in range(given.shape[0])))


class States(Frozen):
    """The states along paths: ``x_0, …, x_L`` (CLAUDE.md §1)."""

    inputs: PerLevel[Array]
    """``x_l``, the input state of every level, each ``(…, d)``."""
    endpoint: Array
    """``x_L`` ``(…, d)``: where the paths end."""

    def into(self, level: LevelIdx) -> Array:
        """The input state of ``level``."""
        return self.inputs[level]


class Model[D: ObservedData = Any](Frozen):
    """What of a cascade the walk does not move."""

    scales: PerLevel[Array] = eqx.field(converter=_scales)
    """``s_l`` of every level; given as an array ``(L,)`` it is told apart by level."""
    law: Observation[D]
    """How an endpoint is seen in the data: the law at the temperature the data have, ``σ²``
    for the Gaussian of the page (CLAUDE.md §1)."""
    temperature: float | Scalar
    """``t``, the temperature the model is at (CLAUDE.md §2.4)."""

    @classmethod
    def geometric[E: ObservedData](
        cls, depth: int, law: Observation[E], rho: float = 0.5, dtype: jx.DTypeLike = None
    ) -> Model[E]:
        """The scales of the page, ``s_l = ρ^l`` for ``l = 1, …, L`` with ``ρ = 1/2``
        (CLAUDE.md §1), with data of the law ``law``, at their temperature."""
        scales = jx.asarray([rho ** (index + 1) for index in range(depth)], dtype)
        return Model(scales, law, law.temperature)

    @classmethod
    def unscaled[E: ObservedData](
        cls, depth: int, law: Observation[E], dtype: jx.DTypeLike = None
    ) -> Model[E]:
        """Every scale one: a level adds what its atoms are, ``x ← x + φ(x)``, and no level
        is told from another by a scale.  With data of the law ``law``, at their temperature."""
        return Model(jx.ones((depth,), dtype), law, law.temperature)

    @property
    def dtype(self) -> jx.DTypeLike:
        """The numbers the states are held in: those of the scales."""
        return self.scales.first.dtype

    @property
    def seen(self) -> Observation[D]:
        """How an endpoint is seen at the temperature ``t``: the law of the data at ``t``."""
        return self.law.at(self.temperature)

    def at(self, temperature: float | Scalar) -> Model[D]:
        """The same model at another temperature."""
        return Model(self.scales, self.law, temperature)

    def noised(self, data: D, key: PRNGKeyArray) -> Array:
        """``data``, which have the law ``law``, as data of that law at the temperature ``t``
        of this model (``Observation.noised``): for a Gaussian with noise of the variance
        ``t − σ²`` added, the same heat flow as the kernel.  One draw per datum is made from
        ``key``, the same at every ``t``, so the data move with ``t`` and do not jump.  As
        they are where ``t`` is no higher than the temperature they have.  Made of array
        operations alone, so that it may be compiled."""
        cold = self.law.temperature
        noised = self.seen.noised(data.values, self.seen.drawn(key, data.values), cold)
        return jnp.where(self.temperature <= cold, data.values, noised)

    def finer(self) -> PerLevel[Array]:
        """``Σ_{m > l} s_m²`` for every level ``l``: how far the finer levels move a state,
        in units of the variance of one coordinate of their ``φ``; 0 for the last."""
        squares = tuple(scale**2 for scale in self.scales)
        nothing = jx.zeros((), self.dtype)
        return PerLevel(tuple(sum(squares[index + 1 :], nothing) for index in range(len(squares))))

    def origin(self, coordinates: Coordinates, shape: tuple[int, ...]) -> Array:
        """``x_0 = 0``, where every path starts (CLAUDE.md §1): ``(*shape, d)`` zeros, one
        state for each of ``shape`` paths."""
        return jx.zeros((*shape, coordinates.dimension), self.dtype)

    def reached(self, coordinates: Coordinates, paths: Paths) -> States:
        """The states along every path of ``paths``: ``x_0 = 0`` and
        ``x_{l+1} = x_l + s_l φ(x_l; θ)`` with ``θ`` the atom the path takes on the level
        ``l`` (CLAUDE.md §1)."""

        def moved(state: Array, numbered: tuple[LevelIdx, Level]) -> Array:
            level, its = numbered
            return state + self.scales[level] * its.atoms.moves(paths[level], state)

        origin = self.origin(coordinates, paths.shape)
        states = tuple(accumulate(coordinates.levels.items(), moved, initial=origin))
        return States(PerLevel(states[:-1]), states[-1])

    def log_joint(self, coordinates: Coordinates, paths: Paths, batch: Array) -> Array:
        """``(B, S)``: ``log π_κ + log p_t(y_n | e_κ)`` for the ``S`` paths of each of the
        ``B`` data ``batch`` ``(B, d)``."""
        masses = sum(
            (paths[level].take(logged) for level, logged in coordinates.log_weights().items()),
            jx.zeros(paths.shape, batch.dtype),
        )
        endpoints = self.reached(coordinates, paths).endpoint
        return masses + self.seen.log_density(batch[:, None, :], endpoints)
