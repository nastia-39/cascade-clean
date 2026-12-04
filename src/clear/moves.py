"""Moves on the support (ALGORITHM.md §4.3, §5): a proposal is descended and then judged by
the evidence.

    a proposal      a cascade with its support changed, and the lists that go with it
    the descent     EM on it (``em.em``)
    the verdict     rejected if an atom lost its weight or the new atom merged with another;
                    else accepted only if the evidence is higher than before (``Trial``)

**The lists of a proposal.**  A new atom is on no datum's list.  For a split, every listed
path through the atom that is split is listed through its twin as well (``lists.twinned``), so
the trial runs on lists of twice the room.  For an insertion every listed path is listed
through the new atom as well (``lists.twinned_everywhere``).  A state is judged on the lists
it would keep: after the descent the lists are cut to each datum's heaviest paths, as many as
a list holds (``lists.cut``), and the descent is taken up again there.  When an atom is taken
out, the lists are made anew on its level from the atoms that remain (``lists.heaviest``), so
no list holds a path through an atom that is not there.

**Removal and merge** (§5).  The descent drives a weight toward zero, or two atoms together,
but never takes an atom out, and the evidence does not hold at such a state.  So an atom is
taken out in two ways.  As a proposal like any other, judged by the evidence: the lightest
atom of a level removed (``removal_proposed``), or its closest pair made one
(``merge_proposed``, ``closest``).  And without a test when an atom has lost its weight or a
pair has merged (``mending``), since there is then no evidence to compare with.  A proposal
of either kind after which the evidence holds, where it did not before, is taken as well
(``Trial.restores``).

**Lost and merged** (§4.3 step 2) are thresholds the page leaves open (CLAUDE.md §3.5):
``Criteria``.  Here the separation of two atoms of a level is the mean squared distance of the
endpoints they give, over the listed paths with the level left open, each by its share of its
datum (``separations``).

``tried``, ``evaluated``, ``removal_proposed``, ``merge_proposed`` and ``mending`` are not
for compiled code: they leave it, as ``em.em`` does, to choose the room for the groups or to
read which atom is meant.  Everything else here is.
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
from .lists import PathLists, cut, heaviest, twinned, twinned_everywhere
from .observation import Gaussian
from .support import free_slot, lightest, split, with_atom, without_atom
from .support import merged as made_one

__all__ = [
    "Criteria",
    "Proposal",
    "Trial",
    "closest",
    "evaluated",
    "inserted",
    "least_data",
    "mending",
    "merge_proposed",
    "removal_proposed",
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
    slot: Array | None
    """The slot of the new atom; none if the proposal takes an atom out."""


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
    """Whether the new atom merged with another of its level; never, if there is none."""
    restores: Array
    """Whether the proposal takes an atom out (a removal or a merge) and the evidence holds
    after its descent where it did not before (§5, reason): there is nothing to compare, and
    it is taken."""

    @property
    def accepted(self) -> Array:
        """§4.3, §5: not lost, not merged, and the evidence higher than before, or there
        where it was not."""
        return ~self.lost & ~self.merged & ((self.judged & (self.gain > 0)) | self.restores)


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


def removal_proposed(fit: Fit, data: Array, level: int, slot: int | Array) -> Proposal:
    """§5: the atom of ``slot`` on ``level`` taken out, the others of the level keeping
    their proportions.  Each datum's list is made anew on the level: the heaviest of its
    listed paths with every atom that remains in place of their own."""
    rest = without_atom(fit.cascade.levels[level], slot)
    cascade = fit.cascade.with_level(level, rest.with_weights(rest.weights / jnp.sum(rest.weights)))
    return Proposal(cascade, _heaviest(level)(cascade, fit.lists, data), level, None)


def merge_proposed(
    fit: Fit, data: Array, level: int, kept: int | Array, gone: int | Array
) -> Proposal:
    """§5: the atoms of ``kept`` and ``gone`` on ``level`` made one, in ``kept``
    (``support.merged``).  Each datum's list is made anew on the level, as for a removal."""
    cascade = fit.cascade.with_level(level, made_one(fit.cascade.levels[level], kept, gone))
    return Proposal(cascade, _heaviest(level)(cascade, fit.lists, data), level, None)


def closest(fit: Fit, level: int) -> tuple[Array, Array]:
    """§5: the two atoms of ``level`` that are least apart (``separations``), as their slots
    ``(2,)``, the lower first, and their separation; infinite if the level has one atom."""
    apart = separations(fit.cascade, fit.lists, fit.found.shares, level)
    place = jnp.argmin(apart)
    slots = apart.shape[1]
    return jnp.stack([place // slots, place % slots]), jnp.min(apart)


def mending(fit: Fit, data: Array, criteria: Criteria) -> Proposal | None:
    """§5, reason: where EM stopped with an atom that has lost its weight, or two that have
    merged, the evidence does not hold and nothing can be compared with what is there.  For
    the first level that has such atoms: the proposal that takes out its lightest atom if
    that one is lost, else the one that makes its closest pair one if that pair has merged.
    None if there is no such level.  Taken without a test, one at a time, each followed by a
    descent."""
    observation = fit.cascade.observation
    if not isinstance(observation, Gaussian):
        raise TypeError("the separation is measured against the variance of Gaussian noise")
    held = _least_data(fit)
    for level, measure in enumerate(fit.cascade.levels):
        if int(measure.size) < 2:
            continue
        if bool(held[level] < _threshold(fit, criteria)):
            return removal_proposed(fit, data, level, lightest(measure))
        pair, apart = _closest(level)(fit)
        if bool(apart < criteria.merged * observation.variance):
            return merge_proposed(fit, data, level, pair[0], pair[1])
    return None


# ------------------------------------------------------------------------- lost and merged
def least_data(fit: Fit) -> Array:
    """``(L,)``: the data that the lightest atom of every level holds, ``N w``."""
    least = [
        jnp.min(jnp.where(level.support, level.weights, jnp.inf)) for level in fit.cascade.levels
    ]
    return jnp.stack(least) * fit.lists.count


def _threshold(fit: Fit, criteria: Criteria) -> float:
    """The data below which an atom is lost.  It allows for rounding, so that an atom of
    exactly ``criteria.lost`` data is not lost by the last digit of its weight."""
    dtype = fit.cascade.levels[0].weights.dtype
    return criteria.lost * (1.0 - fit.lists.count * jx.epsilon(dtype))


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
    """Whether an atom of any level holds fewer than ``criteria.lost`` data."""
    return jnp.min(least_data(fit)) < _threshold(fit, criteria)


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


@functools.cache
def _heaviest(level: int) -> Callable[[Cascade[Array, Array], PathLists, Array], PathLists]:
    """``lists.heaviest`` on ``level``, compiled once."""

    def remade(cascade: Cascade[Array, Array], lists: PathLists, data: Array) -> PathLists:
        return heaviest(cascade, lists, data, level)

    return jx.compiled(remade)


@functools.cache
def _closest(level: int) -> Callable[[Fit], tuple[Array, Array]]:
    """``closest`` on ``level``, compiled once."""

    def pair(fit: Fit) -> tuple[Array, Array]:
        return closest(fit, level)

    return jx.compiled(pair)


_lost = jx.compiled(lost)
_least_data = jx.compiled(least_data)


def tried(
    proposal: Proposal,
    base: Evidence,
    data: Array,
    room: int,
    solve: Solve,
    stop: Stop,
    criteria: Criteria,
) -> Trial:
    """§4.3, §5 for one proposal: descended, its lists cut to ``room`` paths a datum,
    descended again there, and judged against ``base``, the evidence before the proposal."""
    wide = em(proposal.cascade, proposal.lists, data, solve, stop)
    kept = _cut(room)(wide.fit.cascade, wide.fit.lists, data)
    narrow = em(wide.fit.cascade, kept, data, solve, stop)
    fit = narrow.fit
    found = evaluated(fit, data)
    slot = proposal.slot
    never = jx.zeros((), bool)
    return Trial(
        fit,
        found,
        compared(found, base),
        found.valid & base.valid,
        wide.steps + narrow.steps,
        _lost(fit, criteria),
        never if slot is None else _merged(proposal.level)(fit, slot, criteria),
        found.valid & ~base.valid if slot is None else never,
    )
