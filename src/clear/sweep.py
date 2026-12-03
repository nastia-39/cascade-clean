"""The affine rule's position step on lists of paths: every level in turn, each solved given the
others (ALGORITHM.md §3, last paragraph), in compiled code at fixed shapes.

For the atom ``k`` of level ``l``, with the atoms of the other levels held, the step solves

    G_k δ = ξ_k,    G_k V = (s² / t) Σ_e r_e D_eᵀ D_e V ũ_e ũ_eᵀ + λ V,

the sum over the list entries ``e`` through ``k``: ``ũ_e = (1, x_e)`` with ``x_e`` the input
state of the level on the entry's path, and ``D_e`` what the later levels do to a move of the
state after the level.  Three facts keep this cheap.

**Entries that share their atoms up to a level share its states.**  ``x_e`` depends only on the
atoms before the level, so ``ũ`` is one vector per group of entries with the same atoms up to
and including the level (``PrefixGroups``), and the entries enter ``G`` only through one small
matrix per group, ``M_g = Σ_{e ∈ g} r_e D_eᵀ D_e``:

    G_k V = (s² / t) Σ_{g ∋ k} M_g V ũ_g ũ_gᵀ + λ V.

The groups are found from the lists alone, by sorting, with a number of groups bounded by a
capacity chosen beforehand; they change when the lists do, not at every step.

**``G`` is applied, not formed.**  The system is solved by conjugate gradients on the product
above (``linear.conjugate_solved``), which costs a pass over the groups, not over the entries.
On the last level ``D = I`` and ``G_k`` is one small matrix, the same for every row of the atom,
which is solved directly.

**The later levels are looked at once.**  Going through the levels in their order, ``D`` of a
level depends on levels that have not moved yet, so every ``D`` is computed once at the start;
the states and the endpoints are carried forward as each level moves.

As in ``clear.affine``, each level works in coordinates ``Φ = Θ Q``, ``f = Qᵀ ũ`` rotated to
the directions its input states span, with exact zeros where they span nothing.
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .linear import conjugate_solved, solved_by_eigenvalues
from .lists import PathLists
from .observation import Gaussian
from .rule import Affine

__all__ = ["PrefixGroups", "affine_sweep", "dense_rank"]


def dense_rank(keys: Array) -> tuple[Array, Array]:
    """For integers ``(n,)``: the rank of every entry among the distinct values, from zero, and
    the number of distinct values.  One sort; every shape is that of ``keys``."""
    order = jx.sorted_places(keys)
    ordered = keys[order]
    starts = jnp.concatenate([jx.zeros((1,), int), (ordered[1:] != ordered[:-1]).astype(int)])
    ranks = jnp.cumsum(starts)
    return jx.zeros(keys.shape, int).at[order].set(ranks), ranks[-1] + 1


class PrefixGroups(eqx.Module):
    """The entries of lists of paths grouped, for every level but the last, by their atoms up
    to and including the level.  Made from the lists alone; all shapes are fixed by the number
    of entries and by ``capacities``, the room for groups at each level."""

    group: tuple[Array, ...]
    """Per level but the last ``(entries,)``: the group of every entry."""
    atom: tuple[Array, ...]
    """Per level but the last ``(capacity,)``: the slot, on the level, of the atom of every
    group."""
    before: tuple[Array, ...]
    """Per level but the last ``(capacity,)``: the group, at the level before, that every
    group lies in (zero on the first level, where there is nothing before)."""
    count: Array
    """``(L − 1,)``: the number of groups at every level."""
    capacities: tuple[int, ...] = eqx.field(static=True)
    """The room for groups at every level but the last."""

    @staticmethod
    def ranked(lists: PathLists, room: tuple[int, ...]) -> list[tuple[Array, Array]]:
        """Per level but the last: the group of every entry and the number of groups."""
        slots = lists.slots.reshape(-1, lists.slots.shape[-1])
        nowhere = jx.zeros((slots.shape[0],), int)

        def finer(coarser: tuple[Array, Array], level: int) -> tuple[Array, Array]:
            return dense_rank(coarser[0] * room[level] + slots[:, level])

        levels = range(len(room) - 1)
        return list(itertools.accumulate(levels, finer, initial=(nowhere, nowhere)))[1:]

    @classmethod
    def counts(cls, lists: PathLists, room: tuple[int, ...]) -> Array:
        """``(L − 1,)``: the number of groups at every level, to choose the capacities by."""
        ranked = cls.ranked(lists, room)
        return jnp.stack([count for _, count in ranked]) if ranked else jx.zeros((0,), int)

    @classmethod
    def of(cls, lists: PathLists, room: tuple[int, ...], capacities: tuple[int, ...]) -> Self:
        """For lists of paths through levels of ``room`` slots each, with ``capacities`` for
        the groups of every level but the last."""
        slots = lists.slots.reshape(-1, lists.slots.shape[-1])
        ranked = cls.ranked(lists, room)
        groups = tuple(group for group, _ in ranked)
        nowhere = jx.zeros((slots.shape[0],), int)

        def of_groups(values: Array, level: int) -> Array:
            """One value of the entries of each group (they agree on it)."""
            return jx.zeros((capacities[level],), int).at[groups[level]].set(values)

        levels = range(len(room) - 1)
        atoms = tuple(of_groups(slots[:, level], level) for level in levels)
        before = tuple(
            of_groups(groups[level - 1] if level else nowhere, level) for level in levels
        )
        return cls(groups, atoms, before, cls.counts(lists, room), capacities)

    @property
    def fit(self) -> Array:
        """Whether the groups of every level are within its capacity.  If they are not, the
        sums over groups are wrong and the capacity is to be raised."""
        return jnp.all(self.count <= jx.asarray(self.capacities, int))

    def before_capacity(self, level: int) -> int:
        """The room for the groups before ``level``: one group before the first level."""
        return self.capacities[level - 1] if level else 1


def extended(states: Array) -> Array:
    """``ũ = (1, x)``, ``(…, d + 1)``."""
    return jnp.concatenate([jx.ones((*states.shape[:-1], 1), states.dtype), states], axis=-1)


def affine_sweep[Y](
    cascade: Cascade[Array, Y],
    lists: PathLists,
    groups: PrefixGroups,
    shares: Array,
    data: Array,
    tolerance: float,
    most: int,
) -> tuple[tuple[Array, ...], Array]:
    """The atoms of every level after one position step of each, in the order of the levels,
    with the responsibilities ``shares`` ``(N, S)`` of the data ``(N, d)`` for their listed
    paths held.  Also the products ``G v`` taken at every level (none on the last).

    ``tolerance`` and ``most``: where the conjugate gradients of a level stop
    (``linear.conjugate_solved``)."""
    observation, rule = cascade.observation, cascade.rule
    if not isinstance(rule, Affine) or not isinstance(observation, Gaussian):
        raise TypeError("the sweep is that of the affine rule under Gaussian noise")
    depth, dimension = cascade.depth, rule.dimension
    variance, precision, scales = observation.variance, cascade.prior_precision, cascade.scales
    shift = variance * precision
    slots = lists.slots.reshape(-1, depth)
    weights = shares.reshape(-1)
    seen = jnp.repeat(data, lists.size, axis=0)
    room = [level.slots for level in cascade.levels]
    identity = jx.eye(dimension, data.dtype)
    nothing = jx.zeros((1, dimension), data.dtype)  # the state before the first level

    # ---- what the later levels do to a move, once: D of every level but the last
    def turned(level: int) -> Array:
        """``(entries, d, d)``: ``I + s_l A_l`` of the atom of each entry."""
        matrices = Affine.matrix(cascade.levels[level].atoms)[slots[:, level]]
        return identity + scales[level] * matrices

    def further(downstream: Array, level: int) -> Array:
        return downstream @ turned(level)

    if depth > 1:
        backwards = itertools.accumulate(
            range(depth - 2, 0, -1), further, initial=turned(depth - 1)
        )
        downstreams = list(backwards)[::-1]
    else:
        downstreams = []

    # ---- the states after every level but the last, per group, and the endpoints, as they are
    def moved_by(level: int, atoms: Array, inputs: Array) -> Array:
        """``(capacity, d)``: the state after ``level`` of every group, from the input state
        of its group at the level before."""
        own = atoms[groups.atom[level]]
        step = Affine.offset(own) + jx.einsum("gij,gj->gi", Affine.matrix(own), inputs)
        return inputs + scales[level] * step

    def inputs_of(level: int, after: Array) -> Array:
        """``(capacity, d)``: the input state of ``level`` of every group of that level."""
        return after[groups.before[level]]

    def forward(after: Array, level: int) -> Array:
        return moved_by(level, cascade.levels[level].atoms, inputs_of(level, after))

    present = list(itertools.accumulate(range(depth - 1), forward, initial=nothing))
    last = depth - 1
    entering = present[last][groups.group[last - 1]] if last else jx.zeros(seen.shape, seen.dtype)
    own = cascade.levels[last].atoms[slots[:, last]]
    final = Affine.offset(own) + jx.einsum("eij,ej->ei", Affine.matrix(own), entering)
    endpoints = entering + scales[last] * final

    # ---- one level
    def coordinates(level: int, inputs: Array) -> tuple[Array, Array]:
        """``Q`` ``(d + 1, m)`` and ``f = Qᵀ ũ`` ``(capacity, m)`` for the input states of the
        groups before ``level``: the ``m`` directions they can span at most."""
        if level == 0:
            return jx.eye(dimension + 1, data.dtype)[:, :1], jx.ones((1, 1), data.dtype)
        capacity = groups.before_capacity(level)
        used = (jx.arange(capacity) < groups.count[level - 1]).astype(data.dtype)
        vectors = extended(inputs)
        values, basis = jx.eigh((vectors * used[:, None]).T @ vectors)
        kept = min(math.prod(room[:level]), dimension + 1)
        resolution = values[-1] * (dimension + 1) * 8 * jx.epsilon(data.dtype)
        return basis[:, -kept:], (vectors @ basis[:, -kept:]) * (values[-kept:] > resolution)

    def stepped(
        state: tuple[tuple[Array, ...], Array, Array, tuple[Array, ...]], level: int
    ) -> tuple[tuple[Array, ...], Array, Array, tuple[Array, ...]]:
        atoms, after, ends, products = state
        scale, count = scales[level], room[level]
        basis, states = coordinates(level, after)
        held = cascade.levels[level].atoms @ basis  # Φ (slots, d, m)
        residuals = weights[:, None] * (seen - ends)

        if level == last:  # D = I: per atom one (m x m) system, the same for every row
            before = groups.group[level - 1] if level else jx.zeros(weights.shape, int)
            capacity = groups.before_capacity(level)
            pair = before * count + slots[:, level]
            masses = jx.segment_sum(weights, pair, capacity * count).reshape(capacity, count)
            sums = jx.segment_sum(residuals, pair, capacity * count)
            squares = (states[:, :, None] * states[:, None, :]).reshape(capacity, -1)
            width = states.shape[1]
            gram = scale**2 * (masses.T @ squares).reshape(count, width, width)
            fit = scale * jx.einsum("gkd,gm->kdm", sums.reshape(capacity, count, -1), states)
            right = fit - shift * held
            rows = solved_by_eigenvalues(gram, shift, jnp.swapaxes(right, 1, 2))
            changed = held + jnp.swapaxes(rows, 1, 2)
            return (*atoms, changed @ basis.T), after, ends, products

        group, atom = groups.group[level], groups.atom[level]
        downstream, inputs = downstreams[level], inputs_of(level, after)
        own = states[groups.before[level]]  # f of every group (capacity, m)
        capacity = groups.capacities[level]
        pulled = jx.einsum("eij,ei->ej", downstream, residuals)
        fit = scale * jx.segment_sum(
            jx.segment_sum(pulled, group, capacity)[:, :, None] * own[:, None, :], atom, count
        )
        squared = weights[:, None, None] * jx.einsum("eij,eik->ejk", downstream, downstream)
        inside = jx.segment_sum(squared, group, capacity)  # M_g (capacity, d, d)

        def applied(change: Array) -> Array:
            """``t G V``: through the groups."""
            images = jx.einsum("gdm,gm->gd", change[atom], own)
            weighed = jx.einsum("gde,ge->gd", inside, images)
            back = jx.segment_sum(weighed[:, :, None] * own[:, None, :], atom, count)
            return scale**2 * back + shift * change

        change, taken, _ = conjugate_solved(applied, fit - shift * held, tolerance, most)
        changed = held + change
        shifted = scale * jx.einsum("gdm,gm->gd", change[atom], own)  # of the state after
        following = inputs + scale * jx.einsum("gdm,gm->gd", changed[atom], own)
        ends_now = ends + jx.einsum("eij,ej->ei", downstream, shifted[group])
        return (*atoms, changed @ basis.T), following, ends_now, (*products, taken)

    start: tuple[tuple[Array, ...], Array, Array, tuple[Array, ...]] = ((), nothing, endpoints, ())
    atoms, _, _, products = functools.reduce(stepped, range(depth), start)
    return atoms, jnp.stack(products) if products else jx.zeros((0,), int)
