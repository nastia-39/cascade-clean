"""EM on the lists of paths (ALGORITHM.md §3), for the affine rule.

    M-step      the weights of every level, then its atoms                  ``m_step``
    the lists   brought up to date with the atoms as they now are           ``lists.updated``
    E-step      the responsibilities of each datum for its listed paths     ``e_step``

``stepped`` is these three in turn, from the E-step of the step before (``Fit``); ``climbed``
repeats it in one compiled loop until a step gains too little (``Stop``); ``em`` is that loop
with room for the groups found for it.  All of ``climbed`` is one compiled function: every
array in it has a shape fixed by the number of data, the room of a list, the slots of the
levels and the room for groups (``capacities``), so an atom created or removed compiles
nothing again.

**What rises.**  With the responsibilities held, the weights are at their maximum and the atoms
of each level, in turn, at theirs given the other levels, so the step does not lower

    Σ_n log Σ_{κ listed} π_κ p(y_n | e_κ)  −  (λ / 2) Σ ‖Θ‖²

over the lists it was taken on; bringing the lists up to date does not lower it either
(``clear.lists``).  ``Objective`` is that function.

**Room for groups.**  The position step sums over the groups of ``clear.sweep.PrefixGroups``,
which have a fixed room.  A step whose lists have more groups than that is wrong: ``climbed``
does not take it and stops with ``Run.fits`` false, and ``em`` goes on with more room
(``fitted_capacities``, outside compiled code).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .jx import Scalar
from .lists import PathLists, listed_log_weights, updated
from .sweep import PrefixGroups, affine_sweep

__all__ = [
    "Fit",
    "Objective",
    "Responsibilities",
    "Run",
    "Solve",
    "Stop",
    "begun",
    "climbed",
    "e_step",
    "em",
    "fitted_capacities",
    "gain",
    "level_weights",
    "m_step",
    "objective",
    "stepped",
]


# ------------------------------------------------------------------------------- the E-step
class Responsibilities(eqx.Module):
    """What the E-step finds."""

    shares: Array
    """``(N, S)``: ``r_{n,κ}``, each datum's listed paths by their share of its listed mass.
    They sum to one over a list, and are zero on the entries not in use."""
    log_likelihood: Array
    """``(N,)``: ``log Σ_κ π_κ p(y_n | e_κ)`` over each datum's list."""


def e_step[A, Y](cascade: Cascade[A, Y], lists: PathLists, data: Y) -> Responsibilities:
    """§3 step 1."""
    scores = listed_log_weights(cascade, lists, data)
    total = jx.logsumexp_last(scores)
    return Responsibilities(jnp.exp(scores - total[:, None]), total)


class Objective(eqx.Module):
    """What an EM step does not lower: the listed log-likelihood with the log prior of the
    atoms, ``−F_t`` of ALGORITHM.md §2 on the lists, up to a constant.

    The part of each datum is kept apart, so that two objectives on the same data are
    compared datum by datum (``gain``) and not as two totals of order ``N d``."""

    log_likelihood: Array
    """``(N,)``: ``log Σ_κ π_κ p(y_n | e_κ)`` over each datum's list."""
    log_prior: Scalar
    """``−(λ/2) Σ ‖θ‖²`` over the atoms of every level (``Cascade.log_prior``)."""

    @property
    def value(self) -> Scalar:
        return jnp.sum(self.log_likelihood) + self.log_prior


def objective[A, Y](cascade: Cascade[A, Y], found: Responsibilities) -> Objective:
    """The objective at ``cascade``, from the E-step ``found`` there."""
    return Objective(found.log_likelihood, cascade.log_prior)


def gain(after: Objective, before: Objective) -> Scalar:
    """``after − before``, for two objectives on the same data."""
    of_data = jnp.sum(after.log_likelihood - before.log_likelihood)
    return of_data + (after.log_prior - before.log_prior)


# ------------------------------------------------------------------------------- the M-step
def level_weights[A, Y](
    cascade: Cascade[A, Y], lists: PathLists, shares: Array
) -> tuple[Array, ...]:
    """§3 step 2: for every level ``w_k ← (1/N) Σ_n Σ_{κ ∋ k} r_{n,κ}``, the share of the
    data that goes through the atom."""
    slots = lists.slots.reshape(-1, cascade.depth)
    held = shares.reshape(-1)

    def of_level(index: int) -> Array:
        level = cascade.levels[index]
        through = jx.segment_sum(held, slots[:, index], level.slots)
        return jnp.where(level.support, through / lists.count, 0.0)

    return tuple(of_level(index) for index in range(cascade.depth))


def m_step(
    cascade: Cascade[Array, Array],
    lists: PathLists,
    groups: PrefixGroups,
    shares: Array,
    data: Array,
    tolerance: float | Scalar,
    most: int | Scalar,
) -> tuple[Cascade[Array, Array], Array]:
    """§3 steps 2 and 3 with the responsibilities ``shares`` held: the weights of every level,
    and its atoms by the position step of every level in turn (``sweep.affine_sweep``, which
    ``tolerance`` and ``most`` are for).  Also the products that step took at every level."""
    weights = level_weights(cascade, lists, shares)
    atoms, products = affine_sweep(cascade, lists, groups, shares, data, tolerance, most)
    levels = tuple(
        level.with_atoms(moved).with_weights(weight)
        for level, moved, weight in zip(cascade.levels, atoms, weights, strict=True)
    )
    return cascade.with_levels(levels), products


# -------------------------------------------------------------------------------- one step
class Solve(eqx.Module):
    """Where the conjugate gradients of the position step stop (``linear.conjugate_solved``)."""

    tolerance: float | Scalar = 1e-6
    """The residual to reach, as a fraction of the right-hand side."""
    most: int | Scalar = 1000
    """The products to take at most, at a level."""


class Fit(eqx.Module):
    """Where EM is."""

    cascade: Cascade[Array, Array]
    lists: PathLists
    """The lists, up to date with the cascade."""
    found: Responsibilities
    """The E-step at this cascade on these lists."""

    @property
    def objective(self) -> Objective:
        return objective(self.cascade, self.found)


def begun(cascade: Cascade[Array, Array], lists: PathLists, data: Array) -> Fit:
    """EM at ``cascade`` on ``lists``, before any step."""
    return Fit(cascade, lists, e_step(cascade, lists, data))


def roomy(count: int, most: int) -> int:
    """Room for ``count`` things that may become half as many again: at least ``1.5 · count``,
    rounded up to one of four sizes per doubling, and no more than ``most``."""
    needed = max(1, -(-3 * count // 2))
    unit = max(1, 1 << max(0, needed.bit_length() - 3))
    return min(most, -(-needed // unit) * unit)


def fitted_capacities[A, Y](cascade: Cascade[A, Y], lists: PathLists) -> tuple[int, ...]:
    """Room for the groups of ``lists`` at every level but the last: for those there are and
    somewhat more (``roomy``).  Reads the numbers out of the arrays, so it is not for
    compiled code."""
    room = tuple(level.slots for level in cascade.levels)
    entries = lists.count * lists.size
    return tuple(roomy(int(count), entries) for count in PrefixGroups.counts(lists, room))


def stepped(
    fit: Fit, data: Array, capacities: tuple[int, ...], solve: Solve
) -> tuple[Fit, Array, Array]:
    """One EM step from ``fit``: the M-step from its responsibilities, the lists brought up
    to date, and the E-step there.  Also whether the groups of the lists of ``fit`` were
    within ``capacities`` (if not, the step is wrong), and the products the position step
    took, over all levels."""
    room = tuple(level.slots for level in fit.cascade.levels)
    groups = PrefixGroups.of(fit.lists, room, capacities)
    moved, products = m_step(
        fit.cascade, fit.lists, groups, fit.found.shares, data, solve.tolerance, solve.most
    )
    lists = updated(moved, fit.lists, data)
    return Fit(moved, lists, e_step(moved, lists, data)), groups.fit, jnp.sum(products)


# -------------------------------------------------------------------------------- the loop
class Stop(eqx.Module):
    """When EM stops (§3 step 4)."""

    gain: float | Scalar = 1e-3
    """A step that adds no more than this to the objective is the last."""
    most: int | Scalar = 1000
    """The steps to take at most."""


class Run(eqx.Module):
    """EM as far as it has gone."""

    fit: Fit
    steps: Array
    """The steps taken."""
    gain: Array
    """What the last step added to the objective (infinite before the first)."""
    products: Array
    """The products the position steps took, in all."""
    fits: Array
    """False where the run stopped because the groups of its lists were beyond the room for
    them: it is to go on with more room."""

    @classmethod
    def at(cls, fit: Fit) -> Self:
        """No step taken."""
        gain = jx.zeros((), fit.found.log_likelihood.dtype) + jnp.inf
        return cls(fit, jx.zeros((), int), gain, jx.zeros((), int), jx.ones((), bool))

    def with_room(self) -> Self:
        """The same run, to go on with more room for the groups."""
        return type(self)(self.fit, self.steps, self.gain, self.products, jx.ones((), bool))

    def unfinished(self, stop: Stop) -> Array:
        """Whether a further step is to be taken."""
        return self.fits & (self.gain > stop.gain) & (self.steps < stop.most)


def climbed(run: Run, data: Array, capacities: tuple[int, ...], solve: Solve, stop: Stop) -> Run:
    """``run`` taken on, step by step, until a step adds no more than ``stop.gain``, or
    ``stop.most`` steps are taken, or the groups do not fit ``capacities``; a step whose
    groups did not fit is not taken.  One compiled loop."""

    def advanced(present: Run) -> Run:
        new, fits, products = stepped(present.fit, data, capacities, solve)
        taken = Run(
            new,
            present.steps + 1,
            gain(new.objective, present.fit.objective),
            present.products + products,
            fits,
        )
        kept = jx.tree_where(fits, taken, present)
        return Run(kept.fit, kept.steps, kept.gain, kept.products, fits)

    return jx.while_loop(lambda present: present.unfinished(stop), advanced, run)


@functools.cache
def _climb(
    capacities: tuple[int, ...],
) -> Callable[[Run, Array, Solve, Stop], Run]:
    """``climbed`` compiled for ``capacities``, once."""

    def climb(run: Run, data: Array, solve: Solve, stop: Stop) -> Run:
        return climbed(run, data, capacities, solve, stop)

    return jx.compiled(climb)


def em(
    cascade: Cascade[Array, Array],
    lists: PathLists,
    data: Array,
    solve: Solve,
    stop: Stop,
) -> Run:
    """EM from ``cascade`` on ``lists`` until it stops.  The steps are taken in compiled
    code; this function leaves it only to give the groups more room when they have outgrown
    theirs, which compiles the loop again for the new room."""
    run = Run.at(_begin(cascade, lists, data))
    while bool(run.unfinished(stop)):
        capacities = fitted_capacities(run.fit.cascade, run.fit.lists)
        run = _climb(capacities)(run, data, solve, stop).with_room()
    return run


_begin = jx.compiled(begun)
