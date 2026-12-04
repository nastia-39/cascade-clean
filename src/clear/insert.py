"""Insertion candidates (ALGORITHM.md §4.2), for the affine rule under Gaussian noise on lists
of paths: the check of ``g_l ≤ 1`` off the atoms (CLAUDE.md §2.2), searched from the data that
are explained worst.

A **ghost** on a level is an atom of zero weight: it changes no fit.  It is seen through the
listed paths with the level left open (``Vacancy``): for the entry ``κ′`` of a datum, with
``ũ`` its input state at the level, ``D`` what takes a change of the state after the level to
the endpoint, and ``a`` the endpoint it would have with nothing on the level,

    q_{n,κ′}(Θ) = π_κ′ k_t(y_n − a_κ′ − s D_κ′ Θ ũ_κ′) / p_t(y_n),
    g_l(Θ) = (1/N) Σ_n Σ_κ′ q_{n,κ′}(Θ).

``π_κ′`` is the weight of the other levels' atoms and ``p_t(y_n)`` the likelihood on the
datum's list.  Entries of a datum that differ on the level alone are one open path, counted
once (``lists.distinct_apart_from``).

    start     the ghost that explains one of the worst-explained data exactly on its heaviest
              path, of smallest norm
    climb     with ``q`` held, the least-squares fit of the data the ghost answers for, of
              smallest norm; repeated while ``g_l`` rises.  The EM position step of one atom.
    test      ``g_l > 1``, and not at an atom that is there
    mass      the share ``ε`` of the level's weight that maximises the likelihood on the line
              towards the ghost, which is concave in ``ε``

The system of a climb step is formed, one matrix of the size of an atom's coordinates per
ghost, and solved through its eigen-decomposition: the level may show fewer input states than
an atom has columns, and the solution wanted is the one of smallest norm.
"""

from __future__ import annotations

import math
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .em import Responsibilities
from .hessian import seen_atoms
from .jx import Scalar
from .linear import symmetric
from .lists import PathLists, distinct_apart_from, onward_maps
from .observation import Gaussian
from .sweep import extended

__all__ = ["Climb", "Ghosts", "Vacancy", "distance_form", "ghosts"]


class Climb(eqx.Module):
    """How ghosts are started and how far they climb.  Heuristics (CLAUDE.md §3.2: how many
    starts are enough is open); the values are those of the code as it was."""

    starts: int = eqx.field(static=True, default=16)
    """The ghosts of a level: one from each of its worst-explained data."""
    tolerance: float | Scalar = 1e-6
    """The climb stops when a step raises ``log g_l`` by no more than this."""
    most: int | Scalar = 200
    """The steps of a climb at most."""


class Vacancy(eqx.Module):
    """A level as a ghost would see it: every list entry with the level left open.  A ghost
    is held in the coordinates the data see, ``(d, m)`` (``hessian.seen_atoms``)."""

    inputs: Array
    """``(entries, m)``: ``ũ``."""
    onward: Array
    """``(entries, d, d)``: ``D``."""
    centred: Array
    """``(entries, d)``: ``y − a``."""
    log_base: Array
    """``(entries,)``: ``log π_κ′ − log p_t(y_n)`` with the constant of the noise, so that
    ``log q = log_base − |y − a − s D Θ ũ|² / 2t``; ``−inf`` where the entry is not the first
    of its datum with its open path."""
    scale: Array
    """``s_l``."""
    variance: float | Scalar
    size: int = eqx.field(static=True)
    """``S``: the entries of a datum."""

    @classmethod
    def of(
        cls,
        cascade: Cascade[Array, Array],
        lists: PathLists,
        found: Responsibilities,
        data: Array,
        level: int,
    ) -> Self:
        """``found`` is the E-step of the data ``(N, d)`` on ``lists``."""
        observation = cascade.observation
        if not isinstance(observation, Gaussian):
            raise TypeError("a ghost is fitted under Gaussian noise")
        dimension, depth, scale = cascade.rule.dimension, cascade.depth, cascade.scales[level]
        slots = lists.slots.reshape(-1, depth)
        own = seen_atoms(cascade)[level][slots[:, level]]
        states = jx.vmap(jx.vmap(cascade.states))(lists.slots)
        inputs = extended(states[level].value.reshape(-1, dimension))[:, : own.shape[2]]
        onward = onward_maps(cascade, lists.slots)[0][level].reshape(-1, dimension, dimension)
        image = jx.einsum("eij,ej->ei", onward, jx.einsum("ejx,ex->ej", own, inputs))
        without = states[depth].value.reshape(-1, dimension) - scale * image
        others = sum(
            measure.log_weights[slots[:, index]]
            for index, measure in enumerate(cascade.levels)
            if index != level
        ) + jx.zeros((slots.shape[0],), data.dtype)
        constant = 0.5 * dimension * math.log(2.0 * math.pi) + 0.5 * dimension * jnp.log(
            observation.variance
        )
        likelihood = jnp.repeat(found.log_likelihood, lists.size)
        once = distinct_apart_from(lists, level).reshape(-1)
        return cls(
            inputs,
            onward,
            jnp.repeat(data, lists.size, axis=0) - without,
            jnp.where(once, others - likelihood - constant, -jnp.inf),
            scale,
            observation.variance,
            lists.size,
        )

    # ----------------------------------------------------------------------- what it sees
    def gaps(self, ghost: Array) -> Array:
        """``(entries, d)``: ``y − a − s D Θ ũ``, how far the ghost leaves each entry's datum."""
        moved = jx.einsum("eij,ej->ei", self.onward, self.inputs @ ghost.T)
        return self.centred - self.scale * moved

    def log_shares(self, ghost: Array) -> Array:
        """``(entries,)``: ``log q_{n,κ′}(Θ)``."""
        gaps = self.gaps(ghost)
        return self.log_base - jnp.sum(gaps * gaps, axis=1) / (2.0 * self.variance)

    def log_use(self, ghost: Array) -> Scalar:
        """``log g_l(Θ)``."""
        count = self.log_base.shape[0] // self.size
        return jx.logsumexp(self.log_shares(ghost)) - math.log(count)

    def per_datum(self, ghost: Array) -> Array:
        """``(N,)``: ``log Σ_κ′ q_{n,κ′}(Θ)``, the likelihood of each datum with all of the
        level's weight on the ghost, over the likelihood it has."""
        return jx.logsumexp_last(self.log_shares(ghost).reshape(-1, self.size))

    # ------------------------------------------------------------------- start and climb
    def started(self, entry: Array) -> Array:
        """§4.2 step 1: the ghost of smallest norm that explains the datum of ``entry``
        exactly on its path."""
        face = self.inputs[entry]
        pull = jx.solve(self.onward[entry], self.centred[entry])
        return pull[:, None] * face[None, :] / (self.scale * jnp.sum(face * face))

    def stepped(self, ghost: Array) -> Array:
        """§4.2 step 2, once: with ``q`` held at ``ghost``, the minimiser of smallest norm of
        ``Σ q |y − a − s D Θ ũ|²``."""
        dimension, width = ghost.shape
        logs = self.log_shares(ghost)
        held = jnp.exp(logs - jx.logsumexp(logs))
        squares = jx.einsum("eki,ekj->eij", self.onward, self.onward)
        faces = held[:, None, None] * self.inputs[:, :, None] * self.inputs[:, None, :]
        sums = (faces.reshape(-1, width * width).T @ squares.reshape(-1, dimension**2)).reshape(
            width, width, dimension, dimension
        )
        system = self.scale * sums.transpose(2, 0, 3, 1).reshape(dimension * width, -1)
        pulled = jx.einsum("eij,ei->ej", self.onward, self.centred)
        right = (held[:, None] * pulled).T @ self.inputs
        return smallest_solution(system, right.reshape(-1)).reshape(dimension, width)

    def climbed(self, ghost: Array, climb: Climb) -> Array:
        """§4.2 step 2: steps for as long as one raises ``log g_l`` by more than
        ``climb.tolerance``, ``climb.most`` at most.  A step that would lower it is not taken."""

        def unfinished(state: tuple[Array, Array, Array]) -> Array:
            return (state[1] > climb.tolerance) & (state[2] < climb.most)

        def advanced(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            present, _, steps = state
            new = self.stepped(present)
            gain = self.log_use(new) - self.log_use(present)
            return jnp.where(gain > 0, new, present), gain, steps + 1

        start = (ghost, jx.zeros((), ghost.dtype) + jnp.inf, jx.zeros((), int))
        return jx.while_loop(unfinished, advanced, start)[0]


def smallest_solution(matrix: Array, right: Array) -> Array:
    """The solution of smallest norm of ``G x = b`` for a symmetric positive semi-definite
    ``G``: eigenvalues below the resolution of floating point count as zero."""
    values, vectors = jx.eigh(symmetric(matrix))
    kept = values > values[-1] * matrix.shape[0] * jx.epsilon(matrix.dtype)
    inverse = jnp.where(kept, 1.0 / jnp.where(kept, values, 1.0), 0.0)
    return vectors @ (inverse * (vectors.T @ right))


def best_mass(per_datum: Array) -> Scalar:
    """§4.2 step 4: the ``ε`` in ``[0, 1]`` that maximises ``Σ_n log(1 + ε (u_n − 1))``, the
    change of the log-likelihood when a share ``ε`` of the level's weight goes to the ghost,
    for ``log u_n = per_datum``: the zero of its derivative, by bisection."""
    excess = jnp.expm1(jnp.minimum(per_datum, 80.0))

    def halved(ends: tuple[Array, Array], _: Array) -> tuple[tuple[Array, Array], None]:
        low, high = ends
        middle = 0.5 * (low + high)
        rising = jnp.sum(excess / (1.0 + middle * excess)) > 0
        return (jnp.where(rising, middle, low), jnp.where(rising, high, middle)), None

    ends = (jx.zeros((), per_datum.dtype), jx.ones((), per_datum.dtype))
    (low, high), _ = jx.scan(halved, ends, jx.arange(60))
    return 0.5 * (low + high)


def distance_form(
    cascade: Cascade[Array, Array], lists: PathLists, shares: Array, level: int
) -> Array:
    """``(m, m, d, d)``: the form ``Q`` with ``Σ_{x y i j} Δ_{ix} Q_{xyij} Δ_{jy}`` the mean
    over the data of ``Σ_κ r_κ |s D_κ Δ ũ_κ|²``: the squared distance of the endpoints that two
    atoms of ``level`` apart by ``Δ`` ``(d, m)`` give, on the listed paths with the level left
    open, each by its share of its datum."""
    dimension = cascade.rule.dimension
    width = seen_atoms(cascade)[level].shape[2]
    onward = onward_maps(cascade, lists.slots)[0][level].reshape(-1, dimension, dimension)
    states = jx.vmap(jx.vmap(cascade.states))(lists.slots)
    inputs = extended(states[level].value.reshape(-1, dimension))[:, :width]
    squares = shares.reshape(-1)[:, None, None] * jx.einsum("eki,ekj->eij", onward, onward)
    faces = inputs[:, :, None] * inputs[:, None, :]
    sums = faces.reshape(-1, width * width).T @ squares.reshape(-1, dimension * dimension)
    scale = cascade.scales[level] ** 2 / lists.count
    return scale * sums.reshape(width, width, dimension, dimension)


# ------------------------------------------------------------------------------ the ghosts
class Ghosts(eqx.Module):
    """§4.2 for one level: its ghosts after the climb."""

    atoms: Array
    """``(starts, d, d + 1)``."""
    log_use: Array
    """``(starts,)``: ``log g_l``."""
    apart: Array
    """``(starts,)``: the separation from the closest atom of the level (``distance_form``)."""
    mass: Array
    """``(starts,)``: ``ε``."""

    def candidate(self, nearest: float | Scalar) -> Array:
        """``(starts,)`` booleans, §4.2 step 3: ``g_l > 1``, no nearer than ``nearest`` to an
        atom that is there, and some weight to gain."""
        return (self.log_use > 0) & (self.apart >= nearest) & (self.mass > 0)


def ghosts(
    cascade: Cascade[Array, Array],
    lists: PathLists,
    found: Responsibilities,
    data: Array,
    level: int,
    climb: Climb,
) -> Ghosts:
    """§4.2 steps 1, 2 and 4 on ``level``, from the E-step ``found`` of the data on ``lists``."""
    vacancy = Vacancy.of(cascade, lists, found, data, level)
    measure, seen = cascade.levels[level], seen_atoms(cascade)[level]
    dimension, width = seen.shape[1], seen.shape[2]
    starts = min(climb.starts, lists.count)
    _, worst = jx.top(-found.log_likelihood, starts)
    heaviest = jnp.argmax(found.shares[worst], axis=1)
    began = jx.vmap(vacancy.started)(worst * lists.size + heaviest)

    def risen(ghost: Array) -> Array:
        return vacancy.climbed(ghost, climb)

    def gained(ghost: Array) -> Scalar:
        return best_mass(vacancy.per_datum(ghost))

    atoms = jx.vmap(risen)(began)
    form = distance_form(cascade, lists, found.shares, level)
    gaps = atoms[:, None] - seen[None, :]
    apart = jx.einsum("gkix,xyij,gkjy->gk", gaps, form, gaps)
    unseen = jx.zeros((starts, dimension, dimension + 1 - width), data.dtype)
    return Ghosts(
        jnp.concatenate([atoms, unseen], axis=2),
        jx.vmap(vacancy.log_use)(atoms),
        jnp.min(jnp.where(measure.support[None, :], apart, jnp.inf), axis=1),
        jx.vmap(gained)(atoms),
    )
