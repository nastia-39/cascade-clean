"""The evidence of a support (CLAUDE.md §2.6, ALGORITHM.md §2): the atoms and weights
integrated out, by Laplace's approximation where EM has stopped.

    log Z_t(K)  ≈  −F_t(θ̂, ŵ; K)  −  ½ log det(H / 2π)  +  Σ_l [ … ]

- ``−F_t`` is the objective of EM (``em.Objective``): the log-likelihood and the log prior of
  the atoms, on the lists.
- ``H`` is the Hessian of ``F_t`` in every coordinate of every atom and the ``K_l − 1`` free
  weights of every level (``clear.hessian``).  The determinant charges each atom for how precisely
  the data locate it.
- The bracket is ``Prior.log_normaliser``: what depends only on the numbers of atoms.

**The determinant is exact** for the lists: ``H`` is formed whole and factored.  That is for
supports of some thousands of coordinates.

**Where it holds.**  Laplace's approximation is not valid where a weight is zero or two atoms
coincide, or where ``H`` is not positive definite (EM has not stopped at a minimum):
``Evidence.valid`` is then false.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .em import Objective, Responsibilities, e_step, gain, objective
from .hessian import affine_hessian, differentiated, unseen
from .jx import Scalar
from .lists import PathLists
from .sweep import PrefixGroups

__all__ = ["Evidence", "affine_laplace", "compared", "evidence", "laplace", "log_determinant"]


# ---------------------------------------------------------------------- the determinant
def log_determinant(matrix: Array) -> tuple[Scalar, Array]:
    """``log det`` of a symmetric positive definite matrix, by the Cholesky factor of it
    scaled to a unit diagonal, and whether it exists."""
    diagonal = jx.diagonal(matrix)
    positive = diagonal > 0
    safe = jnp.where(positive, diagonal, 1.0)
    scale = 1.0 / jnp.sqrt(safe)
    factor = jx.cholesky(matrix * scale[:, None] * scale[None, :])
    value = 2.0 * jnp.sum(jnp.log(jx.diagonal(factor))) + jnp.sum(jnp.log(safe))
    return value, jnp.all(positive) & jnp.isfinite(value)


# ----------------------------------------------------------------------------- the evidence
class Evidence(eqx.Module):
    """``log Z_t`` of a support by Laplace's approximation, in its three parts."""

    objective: Objective
    """``−F_t`` where EM stopped, the part of each datum kept apart."""
    log_determinant: Scalar
    """``log det(H / 2π)`` over the coordinates in use."""
    log_normaliser: Scalar
    """The bracket: ``Prior.log_normaliser`` over the levels."""
    valid: Array
    """Whether the approximation holds: every weight positive and ``H`` positive definite."""

    @property
    def value(self) -> Scalar:
        """``log Z_t``."""
        return self.objective.value - 0.5 * self.log_determinant + self.log_normaliser


def compared(new: Evidence, old: Evidence) -> Scalar:
    """``log Z_t`` of ``new`` less that of ``old``, for two supports on the same data: what a
    birth is judged by.  The data enter datum by datum (``em.gain``)."""
    determinants = new.log_determinant - old.log_determinant
    normalisers = new.log_normaliser - old.log_normaliser
    return gain(new.objective, old.objective) - 0.5 * determinants + normalisers


def evidence[A, Y](
    cascade: Cascade[A, Y], found: Responsibilities, matrix: Array, used: Array, flat: Array
) -> Evidence:
    """The evidence of the support of ``cascade`` from the E-step ``found`` there and the
    Hessian ``matrix`` with its coordinates in use (``clear.hessian``).  ``flat``: the number
    of coordinates in use that ``matrix`` leaves out, where ``H`` is the prior's ``λ I``."""
    of_matrix, exists = log_determinant(matrix)
    value = of_matrix + flat * math.log(cascade.prior.precision)
    counted = jnp.sum(used) + flat
    positive = jnp.stack(
        [jnp.all(jnp.where(level.support, level.weights > 0, True)) for level in cascade.levels]
    )
    return Evidence(
        objective(cascade, found),
        value - counted * math.log(2.0 * math.pi),
        cascade.log_prior_normaliser,
        exists & jnp.all(positive),
    )


def laplace[A, Y](cascade: Cascade[A, Y], lists: PathLists, data: Y, batch: int) -> Evidence:
    """The evidence of the support of ``cascade``, which is where EM stopped on ``lists``,
    for any rule: the Hessian differentiated, ``batch`` data at a time
    (``hessian.differentiated``).  Slow; what ``affine_laplace`` is tested against."""
    found = e_step(cascade, lists, data)
    matrix, used = differentiated(cascade, lists, data, batch)
    return evidence(cascade, found, matrix, used, jx.zeros((), int))


def affine_laplace(
    cascade: Cascade[Array, Array], lists: PathLists, data: Array, capacities: tuple[int, ...]
) -> tuple[Evidence, Array]:
    """``laplace`` for the affine rule under Gaussian noise, the Hessian in closed form
    (``hessian.affine_hessian``).  ``capacities`` is the room for the groups of the lists
    (``em.fitted_capacities``); also whether they are within it (if not, the value is
    wrong)."""
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, capacities)
    found = e_step(cascade, lists, data)
    matrix, used = affine_hessian(cascade, lists, groups, found.shares, data)
    return evidence(cascade, found, matrix, used, unseen(cascade)), groups.fit
