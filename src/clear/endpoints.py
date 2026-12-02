"""The endpoints of a table of paths as a function of the atoms that move, with its derivative
in both directions.

    at:    θ ↦ (e_κ)_κ                         the endpoints
    push:  u ↦ J u,      J = ∂e / ∂θ           how a change of the atoms moves the endpoints
    pull:  ξ ↦ Jᵀ ξ                            a covector on the endpoints, on the atoms

Everything that the data say about the atoms goes through this map: the Fisher metric is the
information about the endpoints pulled back by it (``clear.information.Fisher``), and the
differential of the frozen objective is the score of the observation pulled back by it
(``clear.information.frozen_differential``).

``Endpoints`` derives ``push`` and ``pull`` from ``at`` by autodiff, for any rule.  A rule whose
derivative is known writes them out and is as fast as code written for it alone:
``TranslationEndpoints``.  The autodiff forms are what the closed forms are tested against.
"""

from __future__ import annotations

import itertools
from abc import abstractmethod
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .geometry import Cotangent, Point, Tangent
from .rule import Translation

__all__ = ["Endpoints", "JointEndpoints", "LevelEndpoints", "TranslationEndpoints"]


class Endpoints[P](eqx.Module):
    """``θ ↦ e`` ``(paths, d)`` for parameters ``θ`` of type ``P``.  Subclasses implement
    ``at``; ``push`` and ``pull`` are its derivative by autodiff unless they are written out."""

    @abstractmethod
    def at(self, parameters: P) -> Array:
        """``(paths, d)``: the endpoint of every path."""
        ...

    def push(self, x: Point[P], u: Tangent[P]) -> Tangent[Array]:
        """``J u`` ``(paths, d)``: one forward-mode pass."""
        return Tangent(jx.jvp(self.at, x.value, u.value)[1])

    def pull(self, x: Point[P], xi: Cotangent[Array]) -> Cotangent[P]:
        """``Jᵀ ξ`` for ``ξ`` ``(paths, d)``: one reverse-mode pass."""
        return Cotangent(jx.vjp(self.at, x.value)[1](xi.value))


class LevelEndpoints[A, Y](Endpoints[A]):
    """The endpoints as a function of the atoms of one level, those of the others held: for
    any rule, by autodiff."""

    cascade: Cascade[A, Y]
    """The cascade the other levels' atoms are read from."""
    level: int = eqx.field(static=True)
    """The level whose atoms move."""
    paths: Array
    """``(paths, L)``: the slot of every path on every level."""

    def at(self, parameters: A) -> Array:
        moved = self.cascade.levels[self.level].with_atoms(parameters)
        return self.cascade.with_level(self.level, moved).endpoints(self.paths)


class JointEndpoints[A, Y](Endpoints[tuple[A, ...]]):
    """The endpoints as a function of the atoms of every level: for any rule, by autodiff."""

    cascade: Cascade[A, Y]
    """The cascade the scales and the rule are read from."""
    paths: Array
    """``(paths, L)``."""

    def at(self, parameters: tuple[A, ...]) -> Array:
        return self.cascade.with_atoms(parameters).endpoints(self.paths)


class TranslationEndpoints(Endpoints[tuple[Array, ...]]):
    """The endpoints of the translation rule as a function of the atoms of every level, in
    closed form (ALGORITHM.md §3.3): they are linear in all the atoms at once,

        e_κ = c_κᵀ B,        c_κ[(l,k)] = s_l if κ ∋ (l,k), else 0,

    with ``B`` ``(atoms, d)`` the atoms of every level one after the other.  So ``J`` is the
    matrix ``c`` whatever the atoms are, and ``push`` and ``pull`` are products with it."""

    incidence: Array
    """``(paths, atoms)``: ``c_κ``."""
    slots: tuple[int, ...] = eqx.field(static=True)
    """The room for atoms on every level: where ``B`` is cut into levels."""

    @classmethod
    def along[Y](cls, cascade: Cascade[Array, Y], paths: Array) -> Self:
        """For the paths ``(paths, L)`` of a cascade of the translation rule."""
        if not isinstance(cascade.rule, Translation):
            raise TypeError("the closed form is that of the translation rule")

        def through(level: int) -> Array:
            """``(paths, slots)``: the level's scale where the path goes through the slot."""
            slots = jx.arange(cascade.levels[level].slots)
            return cascade.scales[level] * (paths[:, level, None] == slots[None, :])

        incidence = jnp.concatenate([through(level) for level in range(cascade.depth)], axis=1)
        return cls(incidence, tuple(level.slots for level in cascade.levels))

    def stacked(self, atoms: tuple[Array, ...]) -> Array:
        """``B`` ``(atoms, d)``: the atoms of every level, one after the other."""
        return jnp.concatenate(atoms, axis=0)

    def unstacked(self, stacked: Array) -> tuple[Array, ...]:
        """The inverse of ``stacked``."""
        ends = list(itertools.accumulate(self.slots))
        return tuple(jnp.split(stacked, ends[:-1], axis=0))

    def at(self, parameters: tuple[Array, ...]) -> Array:
        return self.incidence @ self.stacked(parameters)

    def push(self, x: Point[tuple[Array, ...]], u: Tangent[tuple[Array, ...]]) -> Tangent[Array]:
        return Tangent(self.incidence @ self.stacked(u.value))

    def pull(
        self, x: Point[tuple[Array, ...]], xi: Cotangent[Array]
    ) -> Cotangent[tuple[Array, ...]]:
        return Cotangent(self.unstacked(self.incidence.T @ xi.value))
