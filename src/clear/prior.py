"""The prior on the atoms of a level (CLAUDE.md §1): what an atom is drawn from before any
datum is seen.

``GaussianAtoms`` is the prior of the page: the atoms of a level are independent, every
coordinate ``N(0, 1/d)``.  Its log density enters the objective of EM (``clear.em``) as the
quadratic term ``−(d/2) Σ ‖θ‖²``, and its precision ``d`` is the ``λ`` of the position step.

Only the atoms in the support of a level are drawn from the prior: a slot that holds no atom
has no density, whatever numbers are stored there.
"""

from __future__ import annotations

import math
from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .jx import Scalar
from .measure import AtomicMeasure

__all__ = ["GaussianAtoms", "Prior", "coordinates"]


class Prior[A](eqx.Module):
    """A law of the atoms of one level, for atoms of type ``A``."""

    @abstractmethod
    def log_density(self, level: AtomicMeasure[A]) -> Scalar:
        """``Σ_k log p(θ_{l,k})`` over the atoms of the level, up to a constant that depends
        only on their number."""
        ...

    @abstractmethod
    def log_normaliser(self, level: AtomicMeasure[A]) -> Scalar:
        """What ``log_density`` leaves out, and what else of a level depends only on the
        number ``K_l`` of its atoms (the bracket of ALGORITHM.md §2): the constant of the
        density of the atoms, the density ``(K_l − 1)!`` of weights uniform on the simplex,
        and the ``K_l!`` orders in which the same atoms can be numbered."""
        ...


class GaussianAtoms[A](Prior[A]):
    """Every coordinate of every atom ``N(0, 1/λ)``, independently (§1, with ``λ = d``)."""

    precision: float
    """``λ``."""

    def log_density(self, level: AtomicMeasure[A]) -> Scalar:
        """``−(λ/2) Σ_k ‖θ_{l,k}‖²`` over the support."""
        return -0.5 * self.precision * jnp.sum(jnp.where(level.support, _squares(level.atoms), 0.0))

    def log_normaliser(self, level: AtomicMeasure[A]) -> Scalar:
        """``(d_θ K_l / 2) log(λ / 2π) + log (K_l − 1)! + log K_l!``, with ``d_θ`` the
        number of coordinates of an atom."""
        count = level.size.astype(level.weights.dtype)
        of_atoms = 0.5 * coordinates(level.atoms) * count * math.log(self.precision / (2 * math.pi))
        return of_atoms + jx.log_factorial(count - 1.0) + jx.log_factorial(count)


def coordinates(atoms: object) -> int:
    """``d_θ``: the number of coordinates of one of ``atoms``, which are stacked on a leading
    axis."""
    return sum(math.prod(leaf.shape[1:]) for leaf in jx.tree_leaves(atoms))


def _squares(atoms: object) -> Array:
    """``(slots,)``: ``‖θ‖²`` of the atom of every slot."""
    leaves = [leaf.reshape(leaf.shape[0], -1) for leaf in jx.tree_leaves(atoms)]
    return jnp.sum(jnp.concatenate([leaf * leaf for leaf in leaves], axis=1), axis=1)
