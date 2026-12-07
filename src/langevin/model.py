"""The cascade as a density: what of it the walk does not move (``Model``: the scales and
``t``), and with the ``Coordinates`` of a point (``langevin.euclidean``), where a path ends and
what a path and a datum weigh together.

A path takes one atom of every level and moves a state from the origin, ``x_0 = 0``,
``x_{l+1} = x_l + s_l φ(x_l; θ)`` (CLAUDE.md §1); a datum is the endpoint seen through ``k_t``.
"""

from __future__ import annotations

from itertools import accumulate

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from clear import jx
from clear.geometry import Frozen
from clear.jx import Scalar
from langevin.euclidean import Coordinates, Level
from langevin.index import LevelIdx, Paths, PerLevel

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


class Model(Frozen):
    """What of a cascade the walk does not move."""

    scales: PerLevel[Array] = eqx.field(converter=_scales)
    """``s_l`` of every level; given as an array ``(L,)`` it is told apart by level."""
    variance: float | Scalar
    """``t``: the variance of the kernel ``k_t`` (CLAUDE.md §2.4)."""

    @classmethod
    def geometric(
        cls, depth: int, variance: float | Scalar, rho: float = 0.5, dtype: jx.DTypeLike = None
    ) -> Model:
        """The scales of the page, ``s_l = ρ^l`` for ``l = 1, …, L`` with ``ρ = 1/2``
        (CLAUDE.md §1), at ``variance``."""
        return cls(jx.asarray([rho ** (index + 1) for index in range(depth)], dtype), variance)

    @property
    def dtype(self) -> jx.DTypeLike:
        """The numbers the states are held in: those of the scales."""
        return self.scales.first.dtype

    def at(self, variance: float | Scalar) -> Model:
        """The same model at another temperature."""
        return Model(self.scales, variance)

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
        """``(B, S)``: ``log π_κ + log k_t(y_n − e_κ)`` for the ``S`` paths of each of the
        ``B`` data ``batch`` ``(B, d)``."""
        masses = sum(
            (paths[level].take(logged) for level, logged in coordinates.log_weights().items()),
            jx.zeros(paths.shape, batch.dtype),
        )
        gaps = batch[:, None, :] - self.reached(coordinates, paths).endpoint
        constant = 0.5 * coordinates.dimension * jnp.log(2.0 * jnp.pi * self.variance)
        return masses - jnp.sum(gaps * gaps, axis=-1) / (2.0 * self.variance) - constant
