"""The rule ``φ(x; θ)`` by which an atom moves a state (CLAUDE.md §1).

    x_l = x_{l−1} + s_l φ(x_{l−1}; θ_l)

``Translation`` is ``φ(x; θ) = b`` with ``θ = b``; ``Affine`` is ``φ(x; θ) = b + A x`` with
``θ = (b, A)``.  A rule says nothing of the scales ``s_l`` or of the measures: those are the
cascade's (``clean.cascade``).
"""

from __future__ import annotations

from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from .geometry import Point, Tangent

__all__ = ["Affine", "Rule", "Translation"]


class Rule[A](eqx.Module):
    """``φ(·; θ)`` on ``R^d`` for atoms ``θ`` of type ``A``."""

    dimension: int = eqx.field(static=True)
    """``d``: the dimension of a state."""

    @abstractmethod
    def increment(self, state: Point[Array], atom: A) -> Tangent[Array]:
        """``φ(x; θ)``: the move of the state ``x`` by the atom ``θ``, before its scale."""
        ...

    @abstractmethod
    def check(self, atoms: A) -> None:
        """Raise ``ValueError`` unless ``atoms``, stacked on a leading axis, are atoms of
        this rule."""
        ...


class Translation(Rule[Array]):
    """``φ(x; θ) = b``.  An atom is ``b``, of shape ``(d,)``."""

    def increment(self, state: Point[Array], atom: Array) -> Tangent[Array]:
        return Tangent(atom)

    def check(self, atoms: Array) -> None:
        if atoms.shape[1:] != (self.dimension,):
            raise ValueError(f"an atom has shape ({self.dimension},), got {atoms.shape[1:]}")


class Affine(Rule[Array]):
    """``φ(x; θ) = b + A x``.  An atom is the matrix ``[b A]``, of shape ``(d, d + 1)``:
    ``b`` is its first column and ``A`` the other ``d``."""

    @staticmethod
    def offset(atom: Array) -> Array:
        """``b``, ``(…, d)``."""
        return atom[..., 0]

    @staticmethod
    def matrix(atom: Array) -> Array:
        """``A``, ``(…, d, d)``."""
        return atom[..., 1:]

    @staticmethod
    def atom(offset: Array, matrix: Array) -> Array:
        """``[b A]`` from ``b`` and ``A``."""
        return jnp.concatenate([offset[..., None], matrix], axis=-1)

    def increment(self, state: Point[Array], atom: Array) -> Tangent[Array]:
        return Tangent(self.offset(atom) + self.matrix(atom) @ state.value)

    def check(self, atoms: Array) -> None:
        if atoms.shape[1:] != (self.dimension, self.dimension + 1):
            shape = (self.dimension, self.dimension + 1)
            raise ValueError(f"an atom has shape {shape}, got {atoms.shape[1:]}")
