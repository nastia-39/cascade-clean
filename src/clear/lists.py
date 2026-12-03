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
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any, Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .geometry import Point
from .measure import AtomicMeasure
from .rule import Affine, Translation

__all__ = [
    "PathLists",
    "distinct_apart_from",
    "heaviest",
    "listed_log_likelihood",
    "log_weights",
    "substituted_endpoints",
    "substituted_endpoints_by_steps",
    "substituted_log_weights",
    "updated",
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


# ------------------------------------------------------------------------ what a list holds
def log_weights[A, Y](cascade: Cascade[A, Y], lists: PathLists) -> Array:
    """``(N, S)``: ``log π_κ`` of every entry, and ``−inf`` where the entry is not listed."""
    terms = [
        level.log_weights[lists.slots[..., index]] for index, level in enumerate(cascade.levels)
    ]
    return jnp.where(lists.listed, jnp.sum(jnp.stack(terms), axis=0), -jnp.inf)


def listed_log_likelihood[A, Y](cascade: Cascade[A, Y], lists: PathLists, data: Y) -> Array:
    """``(N,)``: ``log Σ_κ π_κ p(y_n | e_κ)`` over each datum's list, a lower bound of
    ``log p(y_n)``."""

    def of_datum(datum: Y, paths: Array) -> Array:
        def seen(path: Array) -> Array:
            return cascade.observation.log_density(datum, cascade.endpoint(path))

        return jx.vmap(seen)(paths)

    densities = jx.vmap(of_datum)(data, lists.slots)
    return jx.logsumexp_last(log_weights(cascade, lists) + densities)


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


def substituted_log_weights[Y](
    cascade: Cascade[Array, Y], lists: PathLists, data: Y, level: int
) -> Array:
    """``(N, S, K)``: ``log π_κ + log p(y_n | e_κ)`` of every candidate, the path of an entry
    with a slot of ``level`` in place of its own.  ``−inf`` where the slot holds no atom, and
    for the entries that give no candidate (``distinct_apart_from``)."""
    endpoints = substituted_endpoints(cascade, lists.slots, level)

    def seen(datum: Y, candidates: Array) -> Array:
        def of_endpoint(endpoint: Array) -> Array:
            return cascade.observation.log_density(datum, Point(endpoint))

        return jx.vmap(jx.vmap(of_endpoint))(candidates)

    measure = cascade.levels[level]
    own = measure.log_weights[lists.slots[..., level]]
    others = jnp.where(lists.listed, log_weights(cascade, lists) - own, 0.0)
    weights = others[:, :, None] + measure.log_weights[None, None, :]
    scores = weights + jx.vmap(seen)(data, endpoints)
    return jnp.where(distinct_apart_from(lists, level)[:, :, None], scores, -jnp.inf)


# ------------------------------------------------------------------------------ the update
def heaviest[Y](cascade: Cascade[Array, Y], lists: PathLists, data: Y, level: int) -> PathLists:
    """The lists with ``level`` changed: for each datum the ``S`` heaviest of its candidates."""
    scores = substituted_log_weights(cascade, lists, data, level)
    room = scores.shape[2]
    best, places = jx.top(scores.reshape(lists.count, -1), lists.size)
    kept = jnp.take_along_axis(lists.slots, (places // room)[:, :, None], axis=1)
    marks = jx.arange(lists.slots.shape[-1]) == level
    paths = jnp.where(marks, (places % room)[:, :, None], kept)
    listed = jnp.isfinite(best)
    return PathLists(jnp.where(listed[:, :, None], paths, paths[:, :1, :]), listed)


def updated[Y](cascade: Cascade[Array, Y], lists: PathLists, data: Y) -> PathLists:
    """The lists improved on every level in turn."""

    def changed(present: PathLists, level: int) -> PathLists:
        return heaviest(cascade, present, data, level)

    return functools.reduce(changed, range(cascade.depth), lists)
