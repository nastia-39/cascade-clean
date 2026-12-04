"""Each datum's list of paths (ALGORITHM.md §9), kept as its heaviest.

A datum sums over at most ``S`` paths, each with its exact weight ``π_κ p(y_n | e_κ)``, so
``p(y_n)`` is bounded from below by the sum over its list and nothing is an average over
draws.  The lists are all there is: there is no table of the distinct paths among them, and
every quantity of a path is computed for the entry of the datum that lists it.  Every array has
the shape ``(N, S, …)`` whatever the atoms are, so nothing here is compiled again when an atom
is created or removed, and nothing leaves compiled code.

**The heaviest paths.**  The paths are too many to look at them all.  A list is improved one
level at a time (§9): the candidates are its paths with every atom of the level in place of
their own, and the ``S`` heaviest of them are the new list.  The listed paths are among the
candidates, so the mass of a list, ``Σ_κ π_κ p(y_n | e_κ)``, does not fall when it is updated.
This is a search from the list a datum has, not over all paths.

**No path twice.**  Two entries of one datum that hold the same path would count it twice.
Entries that agree on every level but the one being changed give the same candidates, so only
the first of them gives any (``distinct_apart_from``); a list of distinct paths then stays one.
The same path on the lists of two data is no concern.

**Entries not in use.**  A list may hold fewer than ``S`` paths.  An entry that is not
``listed`` repeats a path of its datum and has no weight.

**Proposals drawn level by level.**  A second way to find heavy paths: paths are drawn for a
datum from the first level to the last, each atom by how well the datum can still be reached
from the state it leads to (``proposed``).  That needs no later level of any path, so it is
cheap, and the drawn paths may differ from the listed ones on every level.  What can still be
reached is only estimated, from the mean of the later levels and their spread, so the draws
are proposals and nothing more: ``resampled`` pools them with the list a datum has and keeps
the ``S`` heaviest distinct paths of the pool by their exact weights.  The listed paths are in
the pool, so here too the mass of a list does not fall.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Sequence
from typing import Any, Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from . import jx
from .cascade import Cascade
from .geometry import Point
from .measure import AtomicMeasure
from .observation import Gaussian
from .rule import Affine, Translation

__all__ = [
    "PathLists",
    "distinct_apart_from",
    "heaviest",
    "heaviest_distinct",
    "Kept",
    "candidate_log_weights",
    "cut",
    "listed_log_weights",
    "listed_log_likelihood",
    "log_weights",
    "log_weights_apart_from",
    "onward_maps",
    "proposed",
    "resampled",
    "substituted_endpoints",
    "substituted_endpoints_by_steps",
    "substituted_log_weights",
    "twinned",
    "twinned_everywhere",
    "updated",
    "updated_affine",
    "updated_by_levels",
]


class PathLists(eqx.Module):
    """For each of ``N`` data, up to ``S`` paths."""

    slots: Array
    """``(N, S, L)``: the slot of the atom of every entry on every level."""
    listed: Array
    """``(N, S)`` booleans: the entry holds a path of the list."""

    @classmethod
    def single(cls, levels: Sequence[AtomicMeasure[Any]], count: int, size: int) -> Self:
        """Every one of ``count`` data lists one path, through the first atom of every level:
        the lists of a cascade with one atom per level (§7.1)."""
        path = jnp.stack([jnp.argmax(level.support) for level in levels])
        slots = jnp.broadcast_to(path, (count, size, len(levels)))
        return cls(slots, jx.arange(size)[None, :] < jx.ones((count, 1), int))

    @property
    def count(self) -> int:
        """``N``."""
        return self.slots.shape[0]

    @property
    def size(self) -> int:
        """``S``: the room of a list."""
        return self.slots.shape[1]


def twinned(lists: PathLists, level: int, source: int | Array, slot: int | Array) -> PathLists:
    """§9, "when an atom is split, every listed path through it becomes two": lists of twice
    the room, each datum's own and then, for every listed path through the atom ``source`` of
    ``level``, the same path through the atom of ``slot``.  The other new entries hold none."""
    return _with_twins(lists, level, lists.listed & (lists.slots[:, :, level] == source), slot)


def twinned_everywhere(lists: PathLists, level: int, slot: int | Array) -> PathLists:
    """Lists of twice the room for an atom that no path uses yet (an insertion, §4.2): each
    datum's own and then every one of its listed paths through the atom of ``slot`` on
    ``level``; paths that differ on ``level`` alone give the same twin, which is listed
    once."""
    return _with_twins(lists, level, distinct_apart_from(lists, level), slot)


def _with_twins(lists: PathLists, level: int, through: Array, slot: int | Array) -> PathLists:
    """The lists and then, for every entry of ``through`` ``(N, S)``, its path with the atom
    of ``slot`` on ``level``; the other new entries hold none."""
    marks = (jx.arange(lists.slots.shape[-1]) == level) & through[:, :, None]
    twins = jnp.where(marks, slot, lists.slots)
    return PathLists(
        jnp.concatenate([lists.slots, twins], axis=1),
        jnp.concatenate([lists.listed, through], axis=1),
    )


def cut[A, Y](cascade: Cascade[A, Y], lists: PathLists, data: Y, size: int) -> PathLists:
    """Lists of room ``size``: of each datum's listed paths, its ``size`` heaviest."""
    kept, _ = heaviest_distinct(cascade, lists, data, size)
    return kept


# ------------------------------------------------------------------------ what a list holds
def log_weights[A, Y](cascade: Cascade[A, Y], lists: PathLists) -> Array:
    """``(N, S)``: ``log π_κ`` of every entry, and ``−inf`` where the entry is not listed."""
    terms = [
        level.log_weights[lists.slots[..., index]] for index, level in enumerate(cascade.levels)
    ]
    return jnp.where(lists.listed, jnp.sum(jnp.stack(terms), axis=0), -jnp.inf)


def log_weights_apart_from[A, Y](cascade: Cascade[A, Y], lists: PathLists, level: int) -> Array:
    """``(N, S)``: ``log π_κ`` of every entry less the term of ``level``, which is left open;
    zero where the entry is not listed.  The entry's own atom of ``level`` is not looked at:
    it may be one that is no longer there."""
    terms = [
        other.log_weights[lists.slots[..., index]]
        for index, other in enumerate(cascade.levels)
        if index != level
    ]
    total = sum(terms, jx.zeros(lists.listed.shape, cascade.levels[level].weights.dtype))
    return jnp.where(lists.listed, total, 0.0)


def listed_log_weights[A, Y](cascade: Cascade[A, Y], lists: PathLists, data: Y) -> Array:
    """``(N, S)``: ``log π_κ + log p(y_n | e_κ)`` of every entry, its exact weight, and
    ``−inf`` where the entry is not listed."""

    def of_datum(datum: Y, paths: Array) -> Array:
        def seen(path: Array) -> Array:
            return cascade.observation.log_density(datum, cascade.endpoint(path))

        return jx.vmap(seen)(paths)

    return log_weights(cascade, lists) + jx.vmap(of_datum)(data, lists.slots)


def listed_log_likelihood[A, Y](cascade: Cascade[A, Y], lists: PathLists, data: Y) -> Array:
    """``(N,)``: ``log Σ_κ π_κ p(y_n | e_κ)`` over each datum's list, a lower bound of
    ``log p(y_n)``."""
    return jx.logsumexp_last(listed_log_weights(cascade, lists, data))


def distinct_apart_from(lists: PathLists, level: int) -> Array:
    """``(N, S)`` booleans: the listed entries that are the first of their datum to hold their
    path with ``level`` left open.  The entries that agree on every other level give the same
    candidates when the atom of ``level`` is changed, and one of them is enough."""
    slots = lists.slots
    others = jnp.concatenate([slots[..., :level], slots[..., level + 1 :]], axis=-1)
    alike = jnp.all(others[:, :, None, :] == others[:, None, :, :], axis=-1)
    before = jx.lower_triangle(lists.size)[None, :, :] & lists.listed[:, None, :]
    return lists.listed & ~jnp.any(alike & before, axis=2)


# --------------------------------------------------------------------------- the candidates
def substituted_endpoints_by_steps[A, Y](cascade: Cascade[A, Y], slots: Array, level: int) -> Array:
    """``(N, S, K, d)``: the endpoint of every entry with each of the ``K`` slots of ``level``
    in place of its own, for any rule, one whole path at a time.  What the closed forms of
    ``substituted_endpoints`` are tested against."""
    marks = jx.arange(slots.shape[-1]) == level

    def of_entry(path: Array) -> Array:
        def with_slot(slot: Array) -> Array:
            return cascade.endpoint(jnp.where(marks, slot, path)).value

        return jx.vmap(with_slot)(jx.arange(cascade.levels[level].slots))

    return jx.vmap(jx.vmap(of_entry))(slots)


def substituted_translation[Y](cascade: Cascade[Array, Y], slots: Array, level: int) -> Array:
    """``substituted_endpoints`` for the translation rule: the endpoint is a sum over levels,
    so the level's own term is taken out and each atom's put in."""
    scales = cascade.scales
    own = [
        scales[index] * measure.atoms[slots[..., index]]
        for index, measure in enumerate(cascade.levels)
    ]
    rest = jnp.sum(jnp.stack(own), axis=0) - own[level]
    return rest[:, :, None, :] + scales[level] * cascade.levels[level].atoms[None, None, :, :]


def substituted_affine[Y](cascade: Cascade[Array, Y], slots: Array, level: int) -> Array:
    """``substituted_endpoints`` for the affine rule: from the input state of the level on
    each entry's path, one step by each atom of the level, then the steps of the entry's own
    atoms on the later levels."""
    scales = cascade.scales
    inputs = jx.vmap(jx.vmap(cascade.states))(slots)[level].value
    atoms = cascade.levels[level].atoms
    turned = jx.einsum("kij,nsj->nski", Affine.matrix(atoms), inputs)
    first = inputs[:, :, None, :] + scales[level] * (
        Affine.offset(atoms)[None, None, :, :] + turned
    )

    def stepped(states: Array, later: int) -> Array:
        own = cascade.levels[later].atoms[slots[..., later]]
        turned = jx.einsum("nsij,nskj->nski", Affine.matrix(own), states)
        return states + scales[later] * (Affine.offset(own)[:, :, None, :] + turned)

    return functools.reduce(stepped, range(level + 1, cascade.depth), first)


def substituted_endpoints[Y](cascade: Cascade[Array, Y], slots: Array, level: int) -> Array:
    """``(N, S, K, d)``: the endpoint of every entry with each of the ``K`` slots of ``level``
    in place of its own, by the closed form of the cascade's rule."""
    if isinstance(cascade.rule, Translation):
        return substituted_translation(cascade, slots, level)
    if isinstance(cascade.rule, Affine):
        return substituted_affine(cascade, slots, level)
    return substituted_endpoints_by_steps(cascade, slots, level)


def candidate_log_weights[Y](
    cascade: Cascade[Array, Y], lists: PathLists, data: Y, level: int, endpoints: Array
) -> Array:
    """``(N, S, K)``: ``log π_κ + log p(y_n | e_κ)`` of every candidate, the path of an entry
    with a slot of ``level`` in place of its own, from the candidates' ``endpoints``
    ``(N, S, K, d)``.  ``−inf`` where the slot holds no atom, and for the entries that give no
    candidate (``distinct_apart_from``)."""

    def seen(datum: Y, candidates: Array) -> Array:
        def of_endpoint(endpoint: Array) -> Array:
            return cascade.observation.log_density(datum, Point(endpoint))

        return jx.vmap(jx.vmap(of_endpoint))(candidates)

    measure = cascade.levels[level]
    weights = log_weights_apart_from(cascade, lists, level)[:, :, None] + measure.log_weights
    scores = weights + jx.vmap(seen)(data, endpoints)
    return jnp.where(distinct_apart_from(lists, level)[:, :, None], scores, -jnp.inf)


def substituted_log_weights[Y](
    cascade: Cascade[Array, Y], lists: PathLists, data: Y, level: int
) -> Array:
    """``candidate_log_weights`` with the endpoints of ``substituted_endpoints``."""
    endpoints = substituted_endpoints(cascade, lists.slots, level)
    return candidate_log_weights(cascade, lists, data, level, endpoints)


# ------------------------------------------------------------------------------ the update
class Kept(eqx.Module):
    """The ``S`` candidates of each datum that are kept, heaviest first."""

    entry: Array
    """``(N, S)``: the entry whose path the candidate changes."""
    slot: Array
    """``(N, S)``: the slot it puts on the level."""
    listed: Array
    """``(N, S)`` booleans: there is such a candidate.  Where there is none, ``entry`` and
    ``slot`` are those of the datum's heaviest."""

    @classmethod
    def of(cls, scores: Array, size: int) -> Self:
        """The ``size`` heaviest by ``scores`` ``(N, S, K)``."""
        room = scores.shape[2]
        best, places = jx.top(scores.reshape(scores.shape[0], -1), size)
        listed = jnp.isfinite(best)
        held = jnp.where(listed, places, places[:, :1])
        return cls(held // room, held % room, listed)

    def paths(self, lists: PathLists, level: int) -> PathLists:
        """The lists of the kept candidates."""
        own = jnp.take_along_axis(lists.slots, self.entry[:, :, None], axis=1)
        marks = jx.arange(lists.slots.shape[-1]) == level
        return PathLists(jnp.where(marks, self.slot[:, :, None], own), self.listed)


def heaviest[Y](cascade: Cascade[Array, Y], lists: PathLists, data: Y, level: int) -> PathLists:
    """The lists with ``level`` changed: for each datum the ``S`` heaviest of its candidates."""
    scores = substituted_log_weights(cascade, lists, data, level)
    return Kept.of(scores, lists.size).paths(lists, level)


def updated_by_levels[Y](cascade: Cascade[Array, Y], lists: PathLists, data: Y) -> PathLists:
    """The lists improved on every level in turn, each level from whole paths: the cost of a
    level is that of every level after it.  What ``updated`` is tested against."""

    def changed(present: PathLists, level: int) -> PathLists:
        return heaviest(cascade, present, data, level)

    return functools.reduce(changed, range(cascade.depth), lists)


def onward_maps[Y](
    cascade: Cascade[Array, Y], slots: Array
) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
    """For the affine rule, where the later levels of every entry take a state.  For each
    level ``l``, ``P`` ``(N, S, d, d)`` and ``q`` ``(N, S, d)`` with

        e = P x_l + q

    the endpoint of the path that is at ``x_l`` after level ``l`` and then follows the entry's
    own atoms.  From the last level, where ``P = I`` and ``q = 0``, to the first: a step
    ``x ↦ x + s (b + A x)`` before a map gives ``P ← P + s P A``, ``q ← q + s P b``."""
    count, size, _ = slots.shape
    dimension = cascade.rule.dimension
    dtype = cascade.levels[0].atoms.dtype

    def before(maps: tuple[Array, Array], later: int) -> tuple[Array, Array]:
        turn, shift = maps
        own = cascade.levels[later].atoms[slots[..., later]]
        scale = cascade.scales[later]
        return (
            turn + scale * (turn @ Affine.matrix(own)),
            shift + scale * jx.einsum("nsij,nsj->nsi", turn, Affine.offset(own)),
        )

    last = (
        jnp.broadcast_to(jx.eye(dimension, dtype), (count, size, dimension, dimension)),
        jx.zeros((count, size, dimension), dtype),
    )
    maps = list(itertools.accumulate(range(cascade.depth - 1, 0, -1), before, initial=last))
    return tuple(turn for turn, _ in reversed(maps)), tuple(shift for _, shift in reversed(maps))


def updated_affine[Y](cascade: Cascade[Array, Y], lists: PathLists, data: Y) -> PathLists:
    """``updated`` for the affine rule, each level at the cost of one step.

    A candidate of level ``l`` is an entry's input state ``x_{l-1}``, a step by an atom of the
    level, and the entry's own later atoms.  The later atoms are those the entry had before
    the update began, since a level's update changes no later level; so the maps of
    ``onward_maps`` are made once, and each entry carries its input state and which entry of
    the lists as they were (``origin``) its later atoms are those of."""
    turns, shifts = onward_maps(cascade, lists.slots)
    count, size, _ = lists.slots.shape

    def changed(
        carried: tuple[PathLists, Array, Array], level: int
    ) -> tuple[PathLists, Array, Array]:
        present, inputs, origin = carried
        atoms = cascade.levels[level].atoms
        turned = jx.einsum("kij,nsj->nski", Affine.matrix(atoms), inputs)
        after = inputs[:, :, None, :] + cascade.scales[level] * (
            Affine.offset(atoms)[None, None, :, :] + turned
        )
        turn = jnp.take_along_axis(turns[level], origin[:, :, None, None], axis=1)
        shift = jnp.take_along_axis(shifts[level], origin[:, :, None], axis=1)
        endpoints = jx.einsum("nsij,nskj->nski", turn, after) + shift[:, :, None, :]
        kept = Kept.of(candidate_log_weights(cascade, present, data, level, endpoints), size)
        places = kept.entry * after.shape[2] + kept.slot
        states = jnp.take_along_axis(
            after.reshape(count, -1, after.shape[3]), places[:, :, None], 1
        )
        return kept.paths(present, level), states, jnp.take_along_axis(origin, kept.entry, 1)

    start = (
        lists,
        jx.zeros((count, size, cascade.rule.dimension), turns[0].dtype),
        jnp.broadcast_to(jx.arange(size), (count, size)),
    )
    return functools.reduce(changed, range(cascade.depth), start)[0]


def updated[Y](cascade: Cascade[Array, Y], lists: PathLists, data: Y) -> PathLists:
    """The lists improved on every level in turn, from the first to the last."""
    if isinstance(cascade.rule, Affine):
        return updated_affine(cascade, lists, data)
    return updated_by_levels(cascade, lists, data)


# -------------------------------------------------------------- proposals drawn level by level
def heaviest_distinct[A, Y](
    cascade: Cascade[A, Y], candidates: PathLists, data: Y, size: int
) -> tuple[PathLists, Array]:
    """Of each datum's candidate paths, the ``size`` heaviest by their exact weights, a path
    that is there more than once counted once; and the log weights of the paths kept,
    ``(N, size)``, ``−inf`` where an entry holds none."""
    slots = candidates.slots
    alike = jnp.all(slots[:, :, None, :] == slots[:, None, :, :], axis=-1)
    before = jx.lower_triangle(candidates.size)[None, :, :] & candidates.listed[:, None, :]
    first = candidates.listed & ~jnp.any(alike & before, axis=2)
    scores = jnp.where(first, listed_log_weights(cascade, candidates, data), -jnp.inf)
    best, places = jx.top(scores, size)
    paths = jnp.take_along_axis(slots, places[:, :, None], axis=1)
    listed = jnp.isfinite(best)
    return PathLists(jnp.where(listed[:, :, None], paths, paths[:, :1, :]), listed), best


def proposed[Y](cascade: Cascade[Array, Y], data: Array, key: PRNGKeyArray, count: int) -> Array:
    """``(N, count, L)``: for each datum, ``count`` paths drawn from the first level to the
    last.  At a level a path is at a state ``x``; the atom ``k`` would take it to ``x_k``,
    and is drawn with probability in proportion to

        w_k · exp(−|y − ē(x_k)|² / 2(t + v)),

    with ``ē(x_k)`` where the later levels take ``x_k`` on average and ``v`` their spread
    about that, both from the weighted means of their increments along the mean path.  For
    the translation rule these moments are those of the later levels; for the affine rule the
    mean of what follows is exact and its spread is that at the mean path.  Under Gaussian
    noise of variance ``t``."""
    observation, rule, scales = cascade.observation, cascade.rule, cascade.scales
    if not isinstance(observation, Gaussian):
        raise TypeError("paths are proposed under Gaussian noise")
    depth, dimension = cascade.depth, rule.dimension
    shares = [
        jnp.exp(level.log_weights - jx.logsumexp(level.log_weights)) for level in cascade.levels
    ]

    def increments(level: int, state: Array) -> Array:
        """``(slots, d)``: ``φ(x; θ_k)`` for every slot of ``level``."""

        def of_atom(atom: Array) -> Array:
            return rule.increment(Point(state), atom).value

        return jx.vmap(of_atom)(cascade.levels[level].atoms)

    def mean_step(level: int, state: Array) -> Array:
        """The state after ``level`` with the weighted mean of its increments."""
        return state + scales[level] * (shares[level] @ increments(level, state))

    middle = list(
        itertools.accumulate(
            range(depth), lambda state, level: mean_step(level, state), initial=cascade.origin.value
        )
    )  # the mean path: the state before every level, then the endpoint

    def spread(level: int) -> Array:
        """The variance per coordinate that ``level`` adds, at the mean path."""
        steps = increments(level, middle[level])
        apart = steps - shares[level] @ steps
        return (
            scales[level] ** 2 * jnp.sum(shares[level] * jnp.sum(apart * apart, axis=1)) / dimension
        )

    spreads = [spread(level) for level in range(depth)]

    def onwards(level: int, state: Array) -> Array:
        """Where the levels after ``level`` take a state on average."""
        return functools.reduce(
            lambda x, later: mean_step(later, x), range(level + 1, depth), state
        )

    keys = jx.split_key(key, depth)

    def drawn(
        carried: tuple[Array, tuple[Array, ...]], level: int
    ) -> tuple[Array, tuple[Array, ...]]:
        states, chosen = carried  # (N, count, d)

        def of_state(state: Array) -> Array:
            return increments(level, state)

        steps = jx.vmap(jx.vmap(of_state))(states)
        after = states[:, :, None, :] + scales[level] * steps  # (N, count, slots, d)
        turn = jx.jacobian(lambda state: onwards(level, state), middle[level + 1])
        reached = middle[depth] + (after - middle[level + 1]) @ turn.T
        wide = observation.variance + sum(spreads[level + 1 :], jx.zeros((), data.dtype))
        gaps = data[:, None, None, :] - reached
        logits = cascade.levels[level].log_weights - jnp.sum(gaps * gaps, axis=-1) / (2.0 * wide)
        slot = jx.categorical_logits(keys[level], logits)  # (N, count)
        taken = jnp.take_along_axis(after, slot[:, :, None, None], axis=2)[:, :, 0, :]
        return taken, (*chosen, slot)

    start = (jx.zeros((data.shape[0], count, dimension), data.dtype), ())
    return jnp.stack(functools.reduce(drawn, range(depth), start)[1], axis=-1)


def resampled(
    cascade: Cascade[Array, Array], lists: PathLists, data: Array, key: PRNGKeyArray, count: int
) -> tuple[PathLists, Array]:
    """The lists with ``count`` proposed paths per datum taken in where they are heavier: the
    ``S`` heaviest distinct paths among each datum's list and its proposals.  Also the log
    weights of the paths kept, ``(N, S)``: the responsibilities are their ``softmax``."""
    drawn = proposed(cascade, data, key, count)
    slots = jnp.concatenate([lists.slots, drawn], axis=1)
    listed = jnp.concatenate([lists.listed, jx.ones(drawn.shape[:2], bool)], axis=1)
    return heaviest_distinct(cascade, PathLists(slots, listed), data, lists.size)
