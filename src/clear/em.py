"""One EM step on the lists of paths (ALGORITHM.md §3), for the affine rule.

    E-step      the responsibilities of each datum for its listed paths     ``e_step``
    M-step      the weights of every level, then its atoms                  ``m_step``
    the lists   brought up to date with the atoms as they now are           ``lists.updated``

``em_step`` is these three in turn, and is all one compiled function: every array in it has a
shape fixed by the number of data, the room of a list, the slots of the levels and the room
for groups (``capacities``), so an atom created or removed compiles nothing again.

**What rises.**  With the responsibilities held, the weights are at their maximum and the atoms
of each level, in turn, at theirs given the other levels, so the step does not lower

    Σ_n log Σ_{κ listed} π_κ p(y_n | e_κ)  −  (λ / 2) Σ ‖Θ‖²

over the lists it was taken on; bringing the lists up to date does not lower it either
(``clear.lists``).  ``objective`` is that function.

**Room for groups.**  The position step sums over the groups of ``clear.sweep.PrefixGroups``,
which have a fixed room.  ``Step.fits`` says whether the groups of the step's lists were within
it; a step where they were not is wrong, and is to be taken again with more room
(``fitted_capacities``, outside compiled code).
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .jx import Scalar
from .lists import PathLists, listed_log_weights, updated
from .sweep import PrefixGroups, affine_sweep

__all__ = [
    "Responsibilities",
    "Step",
    "e_step",
    "em_step",
    "fitted_capacities",
    "level_weights",
    "m_step",
    "objective",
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


def objective[Y](cascade: Cascade[Array, Y], found: Responsibilities) -> Scalar:
    """The listed log-likelihood with the log prior of the atoms, up to a constant: what an
    EM step does not lower.  ``found`` is the E-step at ``cascade``."""
    squares = sum(jnp.sum(atoms * atoms) for atoms in cascade.atoms)
    return jnp.sum(found.log_likelihood) - 0.5 * cascade.prior_precision * squares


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
    tolerance: float,
    most: int,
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


# -------------------------------------------------------------------------------- the step
class Step(eqx.Module):
    """An EM step taken."""

    cascade: Cascade[Array, Array]
    """The cascade after the step."""
    lists: PathLists
    """The lists, brought up to date with it."""
    found: Responsibilities
    """The E-step the step was taken from: that of the cascade and the lists before it."""
    products: Array
    """``(L − 1,)``: the products the position step took at every level but the last."""
    fits: Array
    """Whether the groups of the lists before the step were within ``capacities``.  If not,
    the step is wrong."""


def fitted_capacities[A, Y](cascade: Cascade[A, Y], lists: PathLists) -> tuple[int, ...]:
    """Room for the groups of ``lists`` at every level but the last: the power of two at or
    above twice their number, and no more than the entries there are.  Reads the numbers out
    of the arrays, so it is not for compiled code."""
    room = tuple(level.slots for level in cascade.levels)
    entries = lists.count * lists.size
    return tuple(
        min(entries, 1 << (2 * int(count) - 1).bit_length())
        for count in PrefixGroups.counts(lists, room)
    )


def em_step(
    cascade: Cascade[Array, Array],
    lists: PathLists,
    data: Array,
    capacities: tuple[int, ...],
    tolerance: float,
    most: int,
) -> Step:
    """E-step, M-step, and the lists brought up to date."""
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, capacities)
    found = e_step(cascade, lists, data)
    moved, products = m_step(cascade, lists, groups, found.shares, data, tolerance, most)
    return Step(moved, updated(moved, lists, data), found, products, groups.fit)
