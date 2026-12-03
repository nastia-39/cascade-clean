"""The affine rule's position step on lists of paths: every level in turn, each solved given the
others (ALGORITHM.md §3, last paragraph), in compiled code at fixed shapes.

**The lists as a tree.**  Entries that share their atoms up to and including a level form a
group (``PrefixGroups``); the groups of a level lie inside those of the level before, so they
are the nodes of a tree, with the list entries as its leaves.  The state after a level is the
same for all entries of a group: one vector ``x_g`` per node.

**What lies below a node, as a quadratic.**  With the responsibilities held, the fit of the
entries of a group depends on the state at the node through their endpoints, which are affine
in it: ``e = D_e x_g + c_e``.  A move ``δ`` of that state therefore changes the fit by

    (U_gᵀ δ − ½ δᵀ M_g δ) / t,
    M_g = Σ_{e ∈ g} r_e D_eᵀ D_e,        U_g = Σ_{e ∈ g} r_e D_eᵀ (y_e − e_e).

``M_g`` (``d × d``) and ``U_g`` (``d``) are all that the data below a node say about it.  They
come from those of its children: a child ``g'`` through the atom ``k'`` of the next level has
``x_{g'} = T_{k'} x_g + s b_{k'}`` with ``T = I + s A``, so

    M_g = Σ_{g' in g} T_{k'}ᵀ M_{g'} T_{k'},        U_g = Σ_{g' in g} T_{k'}ᵀ U_{g'},

from the leaves up, once per sweep.  No matrix is ever made per list entry.

**One level.**  For the atom ``k`` of a level, with ``ũ_g = (1, x)`` of the input state of the
node's parent, the step solves ``G_k δ = ξ_k`` with

    G_k V = (s² / t) Σ_{g ∋ k} M_g V ũ_g ũ_gᵀ + λ V,      ξ_k = (s / t) Σ_{g ∋ k} U_g ũ_gᵀ − λ Θ_k.

``G`` is applied, not formed: the system is solved by conjugate gradients on that product
(``linear.conjugate_solved``), a pass over the nodes of the level.  On the last level every
``D`` is the identity and ``G_k`` is one small matrix, the same for every row of the atom,
which is solved directly.

**Going forward.**  The levels are taken in their order, so ``M`` of a level, which depends on
the later ones, is still right when the level is reached.  ``U`` is brought up to date there:
the earlier levels have moved the node's state by ``Δ_g``, and ``U_g`` becomes ``U_g − M_g Δ_g``.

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
    last = depth - 1

    def turned(level: int, atoms: Array) -> Array:
        """``T = I + s_l A_l`` of the given atoms of ``level``, ``(…, d, d)``."""
        return identity + scales[level] * Affine.matrix(atoms)

    # ---- the states after every level but the last, per node, and the endpoints, as they are
    def moved_by(level: int, atoms: Array, inputs: Array) -> Array:
        """``(capacity, d)``: the state after ``level`` at every node of it, from the input
        states ``(capacity, d)`` there."""
        own = atoms[groups.atom[level]]
        step = Affine.offset(own) + jx.einsum("gij,gj->gi", Affine.matrix(own), inputs)
        return inputs + scales[level] * step

    def inputs_of(level: int, after: Array) -> Array:
        """``(capacity, d)``: the input state of ``level`` at every node of it, from the
        states after the level before."""
        return after[groups.before[level]]

    def forward(after: Array, level: int) -> Array:
        return moved_by(level, cascade.levels[level].atoms, inputs_of(level, after))

    present = list(itertools.accumulate(range(last), forward, initial=nothing))

    def leaves(after: Array) -> tuple[Array, Array, Array]:
        """For the last level, from the states ``after`` the level before: the node before
        and atom of every entry as one number, and per such pair the mass ``Σ r`` and the
        residuals ``Σ r (y − e)``; ``(capacity · slots,)``, ``(capacity, slots)`` and
        ``(capacity, slots, d)``."""
        capacity, count = groups.before_capacity(last), room[last]
        before = groups.group[last - 1] if last else jx.zeros(weights.shape, int)
        entering = after[before]
        own = cascade.levels[last].atoms[slots[:, last]]
        step = Affine.offset(own) + jx.einsum("eij,ej->ei", Affine.matrix(own), entering)
        residuals = weights[:, None] * (seen - entering - scales[last] * step)
        pair = before * count + slots[:, last]
        masses = jx.segment_sum(weights, pair, capacity * count).reshape(capacity, count)
        sums = jx.segment_sum(residuals, pair, capacity * count).reshape(capacity, count, -1)
        return pair, masses, sums

    # ---- what lies below every node, from the leaves up: M and U of every level but the last
    def below_last() -> tuple[Array, Array]:
        _, masses, sums = leaves(present[last])
        turns = turned(last, cascade.levels[last].atoms)  # (slots, d, d)
        squares = jx.einsum("kji,kjl->kil", turns, turns).reshape(room[last], -1)
        curvature = (masses @ squares).reshape(-1, dimension, dimension)
        return curvature, jx.einsum("kji,gkj->gi", turns, sums)

    def above(lower: tuple[Array, Array], level: int) -> tuple[Array, Array]:
        """``M`` and ``U`` of ``level`` from those of the next."""
        curvature, pull = lower
        turns = turned(level + 1, cascade.levels[level + 1].atoms[groups.atom[level + 1]])
        parent, capacity = groups.before[level + 1], groups.capacities[level]
        lifted = jx.einsum("gji,gjk,gkl->gil", turns, curvature, turns)
        return (
            jx.segment_sum(lifted, parent, capacity),
            jx.segment_sum(jx.einsum("gji,gj->gi", turns, pull), parent, capacity),
        )

    if last:
        upwards = itertools.accumulate(range(last - 2, -1, -1), above, initial=below_last())
        below = list(upwards)[::-1]  # of the levels 0, …, L − 2
    else:
        below = []

    # ---- one level
    def coordinates(level: int, inputs: Array) -> tuple[Array, Array]:
        """``Q`` ``(d + 1, m)`` and ``f = Qᵀ ũ`` ``(capacity, m)`` for the input states of the
        nodes before ``level``: the ``m`` directions they can span at most."""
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
        state: tuple[tuple[Array, ...], Array, tuple[Array, ...]], level: int
    ) -> tuple[tuple[Array, ...], Array, tuple[Array, ...]]:
        atoms, after, products = state
        scale, count = scales[level], room[level]
        basis, states = coordinates(level, after)
        held = cascade.levels[level].atoms @ basis  # Φ (slots, d, m)

        if level == last:  # D = I: per atom one (m x m) system, the same for every row
            _, masses, sums = leaves(after)
            capacity, width = states.shape
            squares = (states[:, :, None] * states[:, None, :]).reshape(capacity, -1)
            gram = scale**2 * (masses.T @ squares).reshape(count, width, width)
            fit = scale * jx.einsum("gkd,gm->kdm", sums, states)
            right = fit - shift * held
            rows = solved_by_eigenvalues(gram, shift, jnp.swapaxes(right, 1, 2))
            changed = held + jnp.swapaxes(rows, 1, 2)
            return (*atoms, changed @ basis.T), after, products

        atom, inputs = groups.atom[level], inputs_of(level, after)
        own = states[groups.before[level]]  # f at every node of the level (capacity, m)
        curvature, pull = below[level]
        # the earlier levels have moved the nodes' states since U was made
        drift = moved_by(level, cascade.levels[level].atoms, inputs) - present[level + 1]
        pulled = pull - jx.einsum("gij,gj->gi", curvature, drift)
        fit = scale * jx.segment_sum(pulled[:, :, None] * own[:, None, :], atom, count)

        def applied(change: Array) -> Array:
            """``t G V``: a pass over the nodes of the level."""
            images = jx.einsum("gdm,gm->gd", change[atom], own)
            weighed = jx.einsum("gde,ge->gd", curvature, images)
            back = jx.segment_sum(weighed[:, :, None] * own[:, None, :], atom, count)
            return scale**2 * back + shift * change

        change, taken, _ = conjugate_solved(applied, fit - shift * held, tolerance, most)
        changed = held + change
        following = inputs + scale * jx.einsum("gdm,gm->gd", changed[atom], own)
        return (*atoms, changed @ basis.T), following, (*products, taken)

    start: tuple[tuple[Array, ...], Array, tuple[Array, ...]] = ((), nothing, ())
    atoms, _, products = functools.reduce(stepped, range(depth), start)
    return atoms, jnp.stack(products) if products else jx.zeros((0,), int)
