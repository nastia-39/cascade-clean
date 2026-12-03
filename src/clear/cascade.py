"""The model (CLAUDE.md §1): levels of atomic measures, a rule, scales, and how the endpoint
is seen.

A path draws one atom ``θ_l ~ μ_l`` per level, independently, and moves a state from the origin:

    x_0 = 0,        x_l = x_{l−1} + s_l φ(x_{l−1}; θ_l),        l = 1, …, L.

Levels are numbered from 0 in the code: level ``l`` here is level ``l + 1`` of the page, and
its input state is ``x_l``.  A path is given by its slots, ``(L,)`` integers: the slot of its
atom on every level.
"""

from __future__ import annotations

import itertools
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from . import jx
from .geometry import Point
from .jx import Scalar
from .measure import AtomicMeasure
from .observation import Observation
from .prior import GaussianAtoms
from .rule import Rule

__all__ = ["Cascade"]


class Cascade[A, Y](eqx.Module):
    """The joint law of a path and a datum, for atoms of type ``A`` and data of type ``Y``."""

    levels: tuple[AtomicMeasure[A], ...]
    """The measures ``μ_1, …, μ_L``."""
    rule: Rule[A]
    """``φ``."""
    observation: Observation[Y]
    """The law of a datum given the endpoint."""
    scales: Array
    """``(L,)``: the scales ``s_l``."""

    def __check_init__(self) -> None:
        if self.scales.shape != (self.depth,):
            raise ValueError(f"{self.depth} levels have scales ({self.depth},)")
        for level in self.levels:
            self.rule.check(level.atoms)

    @classmethod
    def geometric(
        cls,
        levels: tuple[AtomicMeasure[A], ...],
        rule: Rule[A],
        observation: Observation[Y],
        rho: float = 0.5,
    ) -> Self:
        """The scales of the page: ``s_l = ρ^l`` for ``l = 1, …, L``, with ``ρ = 1/2``."""
        scales = jx.asarray([rho ** (level + 1) for level in range(len(levels))])
        return cls(levels, rule, observation, scales)

    def with_observation[Z](self, observation: Observation[Z]) -> Cascade[A, Z]:
        """The same measures seen otherwise: at another temperature (§2.4), with
        ``Gaussian(t)``."""
        return Cascade(self.levels, self.rule, observation, self.scales)

    def with_levels(self, levels: tuple[AtomicMeasure[A], ...]) -> Self:
        """The same rule, scales and observation on other measures."""
        return type(self)(levels, self.rule, self.observation, self.scales)

    def with_level(self, level: int, measure: AtomicMeasure[A]) -> Self:
        """One level's measure replaced."""
        return self.with_levels((*self.levels[:level], measure, *self.levels[level + 1 :]))

    @property
    def atoms(self) -> tuple[A, ...]:
        """The atoms of every level."""
        return tuple(level.atoms for level in self.levels)

    def with_atoms(self, atoms: tuple[A, ...]) -> Self:
        """The same weights on other atoms, on every level."""
        pairs = zip(self.levels, atoms, strict=True)
        return self.with_levels(tuple(level.with_atoms(moved) for level, moved in pairs))

    @property
    def prior(self) -> GaussianAtoms[A]:
        """The prior of the atoms of every level: every coordinate ``N(0, 1/d)`` (§1)."""
        return GaussianAtoms(float(self.rule.dimension))

    @property
    def log_prior(self) -> Scalar:
        """The log density of the atoms of every level under the prior, up to a constant
        that depends only on their numbers."""
        return jnp.sum(jnp.stack([self.prior.log_density(level) for level in self.levels]))

    @property
    def log_prior_normaliser(self) -> Scalar:
        """What ``log_prior`` leaves out (``Prior.log_normaliser``), over the levels."""
        return jnp.sum(jnp.stack([self.prior.log_normaliser(level) for level in self.levels]))

    @property
    def depth(self) -> int:
        """``L``: the number of levels."""
        return len(self.levels)

    @property
    def origin(self) -> Point[Array]:
        """``x_0``."""
        return Point(jx.zeros((self.rule.dimension,), self.scales.dtype))

    # ---------------------------------------------------------------------------- one path
    def step(self, level: int, state: Point[Array], atom: A) -> Point[Array]:
        """``x + s_l φ(x; θ)``: the input state ``x`` of a level moved by an atom of it."""
        return Point(state.value + self.scales[level] * self.rule.increment(state, atom).value)

    def states(self, path: Array) -> tuple[Point[Array], ...]:
        """``(x_0, …, x_L)`` along a path: the input state of every level, then the endpoint."""

        def moved(state: Point[Array], level: int) -> Point[Array]:
            return self.step(level, state, self.levels[level].atom(path[level]))

        return tuple(itertools.accumulate(range(self.depth), moved, initial=self.origin))

    def endpoint(self, path: Array) -> Point[Array]:
        """``x_L = e(θ_1, …, θ_L)``."""
        return self.states(path)[-1]

    def endpoints(self, paths: Array) -> Array:
        """``(paths, d)``: the endpoint ``e_κ`` of each of the paths ``(paths, L)``."""

        def coordinates(path: Array) -> Array:
            return self.endpoint(path).value

        return jx.vmap(coordinates)(paths)

    def log_weight(self, path: Array) -> Scalar:
        """``log π_κ = Σ_l log w_{l,k_l}``; ``−inf`` for a path off the support."""
        terms = [level.log_weights[path[index]] for index, level in enumerate(self.levels)]
        return jnp.sum(jnp.stack(terms))

    def log_joint(self, datum: Y, path: Array) -> Scalar:
        """``log π_κ + log p(y | e_κ)``: the log density of a path and a datum together."""
        return self.log_weight(path) + self.observation.log_density(datum, self.endpoint(path))

    # ---------------------------------------------------------------------------- sampling
    def sample_path(self, key: PRNGKeyArray) -> Array:
        """A path: one atom per level, drawn independently from the level's measure."""
        keys = jx.split_key(key, self.depth)
        return jnp.stack([level.sample(keys[index]) for index, level in enumerate(self.levels)])

    def sample(self, key: PRNGKeyArray) -> Y:
        """A datum: a path is drawn, and its endpoint is seen."""
        path_key, datum_key = jx.split_key(key, 2)
        return self.observation.sample(datum_key, self.endpoint(self.sample_path(path_key)))
