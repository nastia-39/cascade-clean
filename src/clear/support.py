"""Changes of the support of a level (ALGORITHM.md §4, §5): an atom put in a slot or taken
out of one.  The arrays keep their shapes, so nothing compiled for a cascade is compiled again
for the cascade with one atom more or less.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from . import jx
from .measure import AtomicMeasure

__all__ = [
    "free_slot",
    "has_room",
    "lightest",
    "merged",
    "split",
    "with_atom",
    "without_atom",
]


def has_room[A](level: AtomicMeasure[A]) -> Array:
    """Whether a slot of the level holds no atom."""
    return ~jnp.all(level.support)


def free_slot[A](level: AtomicMeasure[A]) -> Array:
    """The first slot that holds no atom (the first slot, if all do: see ``has_room``)."""
    return jnp.argmin(level.support)


def lightest[A](level: AtomicMeasure[A]) -> Array:
    """The slot of the atom of least weight."""
    return jnp.argmin(jnp.where(level.support, level.weights, jnp.inf))


def with_atom[A](
    level: AtomicMeasure[A], slot: int | Array, atom: A, weight: float | Array
) -> AtomicMeasure[A]:
    """``atom`` with ``weight`` in ``slot``, whatever was there; the other weights as they
    are."""
    return AtomicMeasure(
        jx.tree_put(level.atoms, slot, atom),
        level.weights.at[slot].set(weight),
        level.support.at[slot].set(True),
    )


def without_atom[A](level: AtomicMeasure[A], slot: int | Array) -> AtomicMeasure[A]:
    """The atom of ``slot`` taken out: the slot holds none, with zeros in its place, and the
    other weights are as they were (they no longer sum to one)."""
    nothing = jx.tree_zeros_like(level.atom(slot))
    return AtomicMeasure(
        jx.tree_put(level.atoms, slot, nothing),
        level.weights.at[slot].set(0.0),
        level.support.at[slot].set(False),
    )


def split[A](
    level: AtomicMeasure[A], source: int | Array, slot: int | Array, change: A
) -> AtomicMeasure[A]:
    """§4.1: the atom ``(w, Θ)`` of ``source`` becomes ``(w/2, Θ + δ)`` there and
    ``(w/2, Θ − δ)`` in ``slot``, for ``δ = change``.  The pair keeps the weight and the mean
    of the atom."""
    atom, half = level.atom(source), 0.5 * level.weights[source]
    there = with_atom(level, slot, jx.tree_add(atom, jx.tree_scale(-1.0, change)), half)
    return with_atom(there, source, jx.tree_add(atom, change), half)


def merged[A](level: AtomicMeasure[A], kept: int | Array, gone: int | Array) -> AtomicMeasure[A]:
    """§5: the atoms of ``kept`` and ``gone`` made one, in ``kept``: at their mean by weight
    (halfway, if neither has any), with the sum of their weights.  The level keeps its
    weight and its mean."""
    first, second = level.weights[kept], level.weights[gone]
    total = first + second
    share = jnp.where(total > 0, first / jnp.where(total > 0, total, 1.0), 0.5)
    mean = jx.tree_add(
        jx.tree_scale(share, level.atom(kept)), jx.tree_scale(1.0 - share, level.atom(gone))
    )
    return with_atom(without_atom(level, gone), kept, mean, total)
