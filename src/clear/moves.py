"""Moves on the support (ALGORITHM.md §4.3): a proposal is descended and then judged by the
evidence.

    a proposal      a cascade with its support changed, and the lists that go with it
    the descent     EM on it (``em.em``)
    the verdict     rejected if an atom lost its weight or the new atom merged with another;
                    else accepted only if the evidence is higher than before (``Trial``)

**The lists of a proposal.**  A new atom is on no datum's list.  For a split, every listed
path through the atom that is split is listed through its twin as well (``lists.twinned``), so
the trial runs on lists of twice the room.  For an insertion every listed path is listed
through the new atom as well (``lists.twinned_everywhere``).  A state is judged on the lists
it would keep: after the descent the lists are cut to each datum's heaviest paths, as many as
a list holds (``lists.cut``), and the descent is taken up again there.

**Lost and merged** (§4.3 step 2) are thresholds the page leaves open (CLAUDE.md §3.5):
``Criteria``.  Here the separation of two atoms of a level is the mean squared distance of the
endpoints they give, over the listed paths with the level left open, each by its share of its
datum (``separations``).

Everything here but ``tried`` and ``evaluated`` is for compiled code; those two leave it, as
``em.em`` does, to choose the room for the groups.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .em import Fit, Solve, Stop, em, fitted_capacities
from .evidence import Evidence, affine_laplace, compared
from .hessian import seen_atoms
from .insert import distance_form
from .jx import Scalar
from .lists import PathLists, cut, twinned, twinned_everywhere
from .observation import Gaussian
from .support import free_slot, split, with_atom

__all__ = [
    "Criteria",
    "Proposal",
    "Trial",
    "evaluated",
    "inserted",
    "separations",
    "split_proposed",
    "tried",
]


class Criteria(eqx.Module):
    """When a proposal is rejected before it is judged (§4.3 step 2).  Heuristics: open in
    CLAUDE.md §3.5, the values those of the code as it was."""

    lost: float = 1.0
    """An atom that holds fewer data than this has lost its weight."""
    merged: float = 1e-2
    """Two atoms whose separation is below this times ``t`` have merged: a tenth of the
    width of the noise."""


class Proposal(eqx.Module):
    """A changed support, before any descent."""

    cascade: Cascade[Array, Array]
    lists: PathLists
    """The lists that go with it; they may have more room than a list is to keep."""
    level: int = eqx.field(static=True)
    """The level whose support is changed."""
    slot: Array
    """The slot of the new atom."""


class Trial(eqx.Module):
    """A proposal after its descent, judged."""

    fit: Fit
    """Where EM stopped, on lists of the room a list keeps."""
    evidence: Evidence
    gain: Scalar
    """``log Z_t`` of the trial less that before the proposal; no number unless ``judged``."""
    judged: Array
    """Whether the two can be compared: the evidence holds both before the proposal and
    after its descent (``Evidence.valid``)."""
    steps: Array
    """The EM steps of the trial: of its descent on the lists of the proposal and of the one
    on the lists it keeps."""
    lost: Array
    """Whether an atom of any level lost its weight."""
    merged: Array
    """Whether the new atom merged with another of its level."""

    @property
    def accepted(self) -> Array:
        """§4.3: not lost, not merged, and the evidence higher than before."""
        return ~self.lost & ~self.merged & self.judged & (self.gain > 0)


# ------------------------------------------------------------------------------- proposals
def split_proposed(fit: Fit, level: int, source: int | Array, change: Array) -> Proposal:
    """§4.1: the atom ``source`` of ``level`` split by ``change`` (``Splits.change``), the new
    half in the first free slot, and every listed path through it twinned."""
    measure = fit.cascade.levels[level]
    slot = free_slot(measure)
    cascade = fit.cascade.with_level(level, split(measure, source, slot, change))
    return Proposal(cascade, twinned(fit.lists, level, source, slot), level, slot)


def inserted(fit: Fit, level: int, atom: Array, mass: float | Array) -> Proposal:
    """§4.2 step 4: ``atom`` (a ghost of ``insert.ghosts``) in the first free slot of
    ``level`` with the share ``mass`` of the level's weight, the other atoms of the level
    keeping their proportions; and every listed path listed through it as well."""
    measure = fit.cascade.levels[level]
    slot = free_slot(measure)
    rest = measure.with_weights((1.0 - mass) * measure.weights)
    cascade = fit.cascade.with_level(level, with_atom(rest, slot, atom, mass))
    return Proposal(cascade, twinned_everywhere(fit.lists, level, slot), level, slot)


# ------------------------------------------------------------------------- lost and merged
def separations(
    cascade: Cascade[Array, Array], lists: PathLists, shares: Array, level: int
) -> Array:
    """``(slots, slots)``: for two atoms of ``level``, the mean over the data of
    ``Σ_κ r_κ |s D_κ (Θ − Θ′) ũ_κ|²``, the squared distance of the endpoints they give on the
    listed paths with the level left open; infinite off the support and on the diagonal."""
    measure, seen = cascade.levels[level], seen_atoms(cascade)[level]
    gaps = seen[:, None] - seen[None, :]
    apart = jx.einsum(
        "abix,xyij,abjy->ab", gaps, distance_form(cascade, lists, shares, level), gaps
    )
    both = measure.support[:, None] & measure.support[None, :]
    return jnp.where(both & ~jx.eye(measure.slots, bool), apart, jnp.inf)


def lost(fit: Fit, criteria: Criteria) -> Array:
    """Whether an atom of any level holds fewer than ``criteria.lost`` data.  The threshold
    allows for rounding, so that an atom of exactly that many data is not lost by the last
    digit of its weight."""
    cascade, count = fit.cascade, fit.lists.count
    dtype = cascade.levels[0].weights.dtype
    least = jnp.stack(
        [jnp.min(jnp.where(level.support, level.weights, jnp.inf)) for level in cascade.levels]
    )
    return jnp.min(least) * count < criteria.lost * (1.0 - count * jx.epsilon(dtype))


def merged(fit: Fit, level: int, slot: Array, criteria: Criteria) -> Array:
    """Whether the atom of ``slot`` on ``level`` is within ``criteria.merged · t`` of another."""
    observation = fit.cascade.observation
    if not isinstance(observation, Gaussian):
        raise TypeError("the separation is measured against the variance of Gaussian noise")
    apart = separations(fit.cascade, fit.lists, fit.found.shares, level)
    return jnp.min(apart[slot]) < criteria.merged * observation.variance


# ------------------------------------------------------------------------------ the verdict
@functools.cache
def _laplace(
    capacities: tuple[int, ...],
) -> Callable[[Cascade[Array, Array], PathLists, Array], tuple[Evidence, Array]]:
    """``evidence.affine_laplace`` compiled for ``capacities``, once."""

    def laplace(
        cascade: Cascade[Array, Array], lists: PathLists, data: Array
    ) -> tuple[Evidence, Array]:
        return affine_laplace(cascade, lists, data, capacities)

    return jx.compiled(laplace)


def evaluated(fit: Fit, data: Array) -> Evidence:
    """The evidence of the support of ``fit``, which is where EM stopped."""
    found, _ = _laplace(fitted_capacities(fit.cascade, fit.lists))(fit.cascade, fit.lists, data)
    return found


@functools.cache
def _cut(room: int) -> Callable[[Cascade[Array, Array], PathLists, Array], PathLists]:
    """``lists.cut`` to ``room`` paths a datum, compiled once."""

    def kept(cascade: Cascade[Array, Array], lists: PathLists, data: Array) -> PathLists:
        return cut(cascade, lists, data, room)

    return jx.compiled(kept)


@functools.cache
def _merged(level: int) -> Callable[[Fit, Array, Criteria], Array]:
    """``merged`` on ``level``, compiled once."""

    def near(fit: Fit, slot: Array, criteria: Criteria) -> Array:
        return merged(fit, level, slot, criteria)

    return jx.compiled(near)


_lost = jx.compiled(lost)


def tried(
    proposal: Proposal,
    base: Evidence,
    data: Array,
    room: int,
    solve: Solve,
    stop: Stop,
    criteria: Criteria,
) -> Trial:
    """§4.3 for one proposal: descended, its lists cut to ``room`` paths a datum, descended
    again there, and judged against ``base``, the evidence before the proposal."""
    wide = em(proposal.cascade, proposal.lists, data, solve, stop)
    kept = _cut(room)(wide.fit.cascade, wide.fit.lists, data)
    narrow = em(wide.fit.cascade, kept, data, solve, stop)
    fit = narrow.fit
    found = evaluated(fit, data)
    return Trial(
        fit,
        found,
        compared(found, base),
        found.valid & base.valid,
        wide.steps + narrow.steps,
        _lost(fit, criteria),
        _merged(proposal.level)(fit, proposal.slot, criteria),
    )
