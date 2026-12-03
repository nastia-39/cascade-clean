"""The Hessian of ``F_t`` (ALGORITHM.md §2) on lists of paths: the curvature the evidence
takes the determinant of (``clear.evidence``).

**Coordinates.**  ``H`` is taken in every coordinate of every atom and the ``K_l − 1`` free
weights of every level: the weights of a level sum to one, so the last atom of its support
takes what the others leave (``Displacement``).  As one vector they are the atoms of every
level in turn, then the weights of every level.  The arrays have room for more atoms than
there are; the coordinates of a slot that holds no atom are rows of the identity in ``H``.

**Two forms.**  ``differentiated`` differentiates the listed objective twice: any rule, and
slow.  ``affine_hessian`` is the same matrix for the affine rule under Gaussian noise, in
closed form.

**The closed form.**  With ``j_κ = π_κ p(y_n | e_κ)`` the weight of a listed path of a datum,
``r_κ`` its share and ``z_κ = ∇ log j_κ``,

    −∇² log p(y_n) = Σ_κ r_κ (−∇² log j_κ) − Σ_κ r_κ z_κ z_κᵀ + g_n g_nᵀ,      g_n = Σ_κ r_κ z_κ,

which is exact.  The last term is a sum over the data of one row each (``gradients``).  The
others are sums over list entries of terms that hold an entry's residual ``ε = y − e`` only
through ``W = (t I − ε εᵀ) / t²`` and ``ε`` itself; so, as in ``clear.sweep``, the entries
are summed where they part, at the nodes of the tree of the lists (``Tree``), and no matrix
is made per entry.  For a node ``g`` of level ``k``, over the entries ``e`` through it, with
``D_e`` taking a change of the state after level ``k`` to the endpoint:

    n_g = Σ r_e,        c_g = Σ r_e D_eᵀ ε_e,        Y_g = Σ r_e D_eᵀ W_e D_e          (``Below``)

from the leaves up: a node ``g'`` in ``g`` through the atom ``k'`` has ``D = D' T_{k'}``,
``T = I + s A``.  A change ``δΘ`` of the atom of level ``i ≤ k`` on the node's path moves the
state after level ``k`` by ``s_i C δΘ ũ``, with ``ũ = (1, x)`` of the input state of level
``i`` and ``C = T_k ⋯ T_{i+1}`` (``Lineage``).  Then, summed over the nodes of level ``k``:

    atoms of levels i ≤ k          s_i s_k (ũ_i ũ_kᵀ) ⊗ (Cᵀ Y_g)
    and, for i < k                 −(s_i s_k / t) ũ_i ⊗ c_g ⊗ (T_{k−1} ⋯ T_{i+1}): the input state
                                   of level k moves with the atom of level i
    an atom and a weight           −(s_i / t) (Cᵀ c_g) ũ_iᵀ / w
    weights of two levels          −n_g / (w w′)

each placed at the atoms the node goes through.  The prior adds ``λ`` on the diagonal of the
atoms.  The weights enter as if free of one another and are then tied (``tied``).
"""

from __future__ import annotations

import itertools
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .jx import Scalar
from .lists import PathLists, listed_log_likelihood
from .measure import AtomicMeasure
from .observation import Gaussian
from .rule import Affine
from .sweep import PrefixGroups, extended

__all__ = [
    "Below",
    "Displacement",
    "Lineage",
    "Tree",
    "affine_hessian",
    "differentiated",
    "displaced",
    "fitting_batch",
    "free_weights",
    "in_use",
    "last_atom",
    "tied",
    "unchanged",
]


# ------------------------------------------------------------- the coordinates of a support
class Displacement[A](eqx.Module):
    """A change of the atoms and weights of a cascade: the coordinates ``H`` is taken in."""

    atoms: tuple[A, ...]
    """For every level, what is added to its atoms."""
    weights: tuple[Array, ...]
    """For every level ``(slots,)``: what is added to its free weights.  The last atom of the
    support loses their sum; the numbers at slots that are not free change nothing."""


def unchanged[A, Y](cascade: Cascade[A, Y]) -> Displacement[A]:
    """No change."""
    return Displacement(
        jx.tree_zeros_like(cascade.atoms),
        tuple(jx.tree_zeros_like(level.weights) for level in cascade.levels),
    )


def in_use[A, Y](cascade: Cascade[A, Y]) -> Displacement[A]:
    """Booleans in place of the numbers: the coordinates that change the cascade."""

    def of_atoms(level: AtomicMeasure[A]) -> A:
        def spread(leaf: Array) -> Array:
            held = level.support.reshape((-1,) + (1,) * (leaf.ndim - 1))
            return jnp.broadcast_to(held, leaf.shape)

        return jx.tree_map(spread, level.atoms)

    return Displacement(
        tuple(of_atoms(level) for level in cascade.levels),
        tuple(free_weights(level) for level in cascade.levels),
    )


def last_atom[A](level: AtomicMeasure[A]) -> Array:
    """The slot of the last atom of the support."""
    return jnp.max(jnp.where(level.support, jx.arange(level.slots), -1))


def free_weights[A](level: AtomicMeasure[A]) -> Array:
    """``(slots,)`` booleans: the ``K_l − 1`` atoms whose weights are coordinates, all of the
    support but its last."""
    return level.support & (jx.arange(level.slots) != last_atom(level))


def displaced[A, Y](cascade: Cascade[A, Y], change: Displacement[A]) -> Cascade[A, Y]:
    """The cascade with ``change`` made."""

    def of_level(level: AtomicMeasure[A], atoms: A, weights: Array) -> AtomicMeasure[A]:
        added = jnp.where(free_weights(level), weights, 0.0)
        taken = jnp.where(jx.arange(level.slots) == last_atom(level), jnp.sum(added), 0.0)
        moved = level.with_atoms(jx.tree_add(level.atoms, atoms))
        return moved.with_weights(level.weights + added - taken)

    triples = zip(cascade.levels, change.atoms, change.weights, strict=True)
    return cascade.with_levels(tuple(of_level(*triple) for triple in triples))


# ------------------------------------------------------------ the Hessian, differentiated
def fitting_batch[A, Y](cascade: Cascade[A, Y], lists: PathLists, room: int = 1 << 26) -> int:
    """The data to differentiate at once in ``differentiated``, so that what it holds at a time
    (every listed state of those data, moved along every coordinate) is about ``room``
    numbers."""
    flat, _ = jx.ravel(unchanged(cascade))
    held = lists.size * cascade.depth * cascade.rule.dimension * flat.shape[0]
    return max(1, min(lists.count, room // held))


def differentiated[A, Y](
    cascade: Cascade[A, Y], lists: PathLists, data: Y, batch: int
) -> tuple[Array, Array]:
    """``H`` ``(n, n)`` by differentiating ``F_t`` on the lists twice, and ``(n,)`` booleans,
    the coordinates in use; the others are rows of the identity.  The data are differentiated
    ``batch`` at a time.  For any rule: the form the closed ones are tested against."""
    still, shaped = jx.ravel(unchanged(cascade))
    count = lists.count

    def at(change: Array) -> Cascade[A, Y]:
        return displaced(cascade, shaped(change))

    def of_prior(change: Array) -> Scalar:
        return -at(change).log_prior

    def of_data(change: Array, first: Array) -> Scalar:
        """``−Σ log p`` over the ``batch`` data from ``first`` on, those there are."""
        places = first + jx.arange(batch)
        chosen = jnp.minimum(places, count - 1)
        some = PathLists(lists.slots[chosen], lists.listed[chosen])
        values = listed_log_likelihood(at(change), some, jx.tree_index(data, chosen))
        return -jnp.sum(jnp.where(places < count, values, 0.0))

    def added(total: Array, first: Array) -> tuple[Array, None]:
        return total + jx.hessian(lambda change: of_data(change, first), still), None

    firsts = batch * jx.arange(-(-count // batch))
    total, _ = jx.scan(added, jx.hessian(of_prior, still), firsts)
    used, _ = jx.ravel(in_use(cascade))
    both = used[:, None] & used[None, :]
    return jnp.where(both, 0.5 * (total + total.T), jx.eye(used.shape[0], total.dtype)), used


# ------------------------------------------------------------ the Hessian, in closed form
class Tree(eqx.Module):
    """The entries of lists of paths as the leaves of a tree: the nodes of a level are the
    distinct runs of atoms up to and including it (``sweep.PrefixGroups``), here with the
    last level too, where a node is a node of the level before and an atom."""

    node: tuple[Array, ...]
    """Per level ``(entries,)``: the node of every entry."""
    atom: tuple[Array, ...]
    """Per level ``(nodes,)``: the slot, on the level, of the atom of every node."""
    before: tuple[Array, ...]
    """Per level ``(nodes,)``: the node, at the level before, that every node lies in."""
    sizes: tuple[int, ...] = eqx.field(static=True)
    """The room for nodes at every level."""

    @classmethod
    def of(cls, lists: PathLists, groups: PrefixGroups, room: tuple[int, ...]) -> Self:
        last = len(room) - 1
        slots = lists.slots.reshape(-1, len(room))
        above = groups.group[last - 1] if last else jx.zeros((slots.shape[0],), int)
        leaves = jx.arange(groups.before_capacity(last) * room[last])
        return cls(
            (*groups.group, above * room[last] + slots[:, last]),
            (*groups.atom, leaves % room[last]),
            (*groups.before, leaves // room[last]),
            (*groups.capacities, leaves.shape[0]),
        )

    def held(self, level: int, values: Array) -> Array:
        """``(nodes, …)``: one value of the entries of each node of ``level``, which agree on
        it, from ``values`` ``(entries, …)``."""
        room = jx.zeros((self.sizes[level], *values.shape[1:]), values.dtype)
        return room.at[self.node[level]].set(values)


class Below(eqx.Module):
    """What the entries below every node of a level say of the state after it."""

    mass: Array
    """``(nodes,)``: ``n_g``."""
    pull: Array
    """``(nodes, d)``: ``c_g``."""
    curvature: Array
    """``(nodes, d, d)``: ``Y_g``."""

    @classmethod
    def leaves(cls, tree: Tree, shares: Array, residuals: Array, variance: float | Scalar) -> Self:
        """Of the last level, where ``D = I``: from the share ``(entries,)`` and the residual
        ``(entries, d)`` of every entry."""
        node, size = tree.node[-1], tree.sizes[-1]
        mass = jx.segment_sum(shares, node, size)
        squares = shares[:, None, None] * residuals[:, :, None] * residuals[:, None, :]
        spread = jx.segment_sum(squares, node, size)
        flat = mass[:, None, None] * jx.eye(residuals.shape[1], residuals.dtype)
        return cls(
            mass,
            jx.segment_sum(shares[:, None] * residuals, node, size),
            flat / variance - spread / variance**2,
        )

    def above(self, turns: Array, before: Array, size: int) -> Self:
        """Of the level before, of ``size`` nodes, from this level's: every node here lies in
        the node ``before`` ``(nodes,)`` and takes its state by ``turns`` ``(nodes, d, d)``."""
        lifted = jx.einsum("gji,gjk,gkl->gil", turns, self.curvature, turns)
        return type(self)(
            jx.segment_sum(self.mass, before, size),
            jx.segment_sum(jx.einsum("gji,gj->gi", turns, self.pull), before, size),
            jx.segment_sum(lifted, before, size),
        )


class Lineage(eqx.Module):
    """For every node of a level ``k``, its path at an earlier level ``i``."""

    node: Array
    """``(nodes,)``: the node of level ``i`` that the node lies in."""
    between: Array
    """``(nodes, d, d)``: ``T_{k−1} ⋯ T_{i+1}``, which takes a change of the state after
    level ``i`` to the input state of level ``k``; the identity for ``i ≥ k − 1``."""


def tied[A, Y](matrix: Array, cascade: Cascade[A, Y]) -> tuple[Array, Array]:
    """``H`` in the coordinates of ``Displacement`` from ``matrix``, the Hessian with the
    weights free of one another: the free weights of a level each take from its last atom.
    Also the coordinates in use; the others are made rows of the identity."""
    used, _ = jx.ravel(in_use(cascade))
    still = unchanged(cascade)

    def marks(level: int, flags: Array) -> Array:
        """A vector over the coordinates: one at the weights of ``level`` where ``flags``."""
        weights = tuple(
            zeros + flags if index == level else zeros for index, zeros in enumerate(still.weights)
        )
        return jx.ravel(Displacement(still.atoms, weights))[0]

    def one(matrix: Array, level: int) -> Array:
        measure = cascade.levels[level]
        free = marks(level, free_weights(measure))
        last = marks(level, jx.arange(measure.slots) == last_atom(measure))
        rows = matrix - free[:, None] * (last @ matrix)[None, :]
        return rows - (rows @ last)[:, None] * free[None, :]

    reduced = itertools.accumulate(range(cascade.depth), one, initial=matrix)
    final = list(reduced)[-1]
    both = used[:, None] & used[None, :]
    return jnp.where(both, 0.5 * (final + final.T), jx.eye(used.shape[0], final.dtype)), used


def affine_hessian[Y](
    cascade: Cascade[Array, Y],
    lists: PathLists,
    groups: PrefixGroups,
    shares: Array,
    data: Array,
) -> tuple[Array, Array]:
    """``H`` ``(n, n)`` for the affine rule under Gaussian noise, in closed form, and the
    coordinates in use: what ``differentiated`` gives.  ``shares`` ``(N, S)`` are the
    responsibilities of the data ``(N, d)`` for their listed paths (``em.e_step``) and
    ``groups`` those of the lists, within their capacities."""
    observation, rule = cascade.observation, cascade.rule
    if not isinstance(rule, Affine) or not isinstance(observation, Gaussian):
        raise TypeError("the closed form is that of the affine rule under Gaussian noise")
    depth, dimension, variance = cascade.depth, rule.dimension, observation.variance
    scales, levels = cascade.scales, cascade.levels
    room = tuple(level.slots for level in levels)
    width = dimension + 1
    dtype = data.dtype
    identity = jx.eye(dimension, dtype)
    tree = Tree.of(lists, groups, room)
    slots = lists.slots.reshape(-1, depth)
    held = shares.reshape(-1)
    datum = jnp.repeat(jx.arange(lists.count), lists.size)

    # ---- every entry: the input state of every level, and the residual
    states = jx.vmap(jx.vmap(cascade.states))(lists.slots)
    inputs = [extended(states[level].value.reshape(-1, dimension)) for level in range(depth)]
    residuals = jnp.repeat(data, lists.size, axis=0) - states[depth].value.reshape(-1, dimension)

    # ---- every node: its input state, how its atom takes a state on, and what lies below it
    faces = [tree.held(level, inputs[level]) for level in range(depth)]
    turns = [
        identity + scales[level] * Affine.matrix(levels[level].atoms[tree.atom[level]])
        for level in range(depth)
    ]

    def above(lower: Below, level: int) -> Below:
        return lower.above(turns[level + 1], tree.before[level + 1], tree.sizes[level])

    leaves = Below.leaves(tree, held, residuals, variance)
    below = list(itertools.accumulate(range(depth - 2, -1, -1), above, initial=leaves))[::-1]

    def lineages(level: int) -> list[Lineage]:
        """Of the nodes of ``level``, at every level up to and including it."""

        def earlier(later: Lineage, at: int) -> Lineage:
            """At level ``at`` from that at ``at + 1``."""
            near = at + 1 == level
            between = later.between if near else later.between @ turns[at + 1][later.node]
            return Lineage(tree.before[at + 1][later.node], between)

        nodes = tree.sizes[level]
        own = Lineage(jx.arange(nodes), jnp.broadcast_to(identity, (nodes, dimension, dimension)))
        return list(itertools.accumulate(range(level - 1, -1, -1), earlier, initial=own))[::-1]

    def chain(level: int, lineage: Lineage, at: int) -> Array:
        """``C = T_k ⋯ T_{i+1}`` ``(nodes, d, d)`` for the nodes of ``level`` ``k`` and the
        earlier level ``at`` ``i``."""
        return lineage.between if at == level else turns[level] @ lineage.between

    def through(at: int, nodes: Array) -> Array:
        """``(nodes, slots)``: one at the atom of level ``at`` of each of its ``nodes``."""
        return (tree.atom[at][nodes][:, None] == jx.arange(room[at])[None, :]).astype(dtype)

    def moving(at: int, nodes: Array) -> Array:
        """``(nodes, slots, d + 1)``: ``ũ`` of each of the ``nodes`` of level ``at``, at its
        atom: a change ``δΘ`` of the atoms of the level adds ``δΘ`` applied to this."""
        return through(at, nodes)[:, :, None] * faces[at][nodes][:, None, :]

    inverse = [
        jnp.where(level.support & (level.weights > 0), 1.0 / level.weights, 0.0) for level in levels
    ]

    # ---- the blocks
    def atoms_block(first: int, second: int) -> Array:
        """The atoms of level ``first`` against those of ``second``, not before it."""
        lineage = lineages(second)[first]
        nodes = tree.sizes[second]
        ours, theirs = moving(first, lineage.node), moving(second, jx.arange(nodes))
        scale = scales[first] * scales[second]
        carried = jx.einsum("gkj,gkl->gjl", chain(second, lineage, first), below[second].curvature)
        pairs = (ours[:, :, :, None, None] * theirs[:, None, None, :, :]).reshape(nodes, -1)
        main = (pairs.T @ carried.reshape(nodes, -1)).reshape(
            room[first], width, room[second], width, dimension, dimension
        )
        block = scale * main.transpose(0, 4, 1, 2, 5, 3)
        if first < second:  # the input state of the later level moves with the earlier atom
            padded = jnp.concatenate(
                [jx.zeros((nodes, 1, dimension), dtype), lineage.between], axis=1
            )
            left = ours[:, :, :, None] * through(second, jx.arange(nodes))[:, None, None, :]
            right = below[second].pull[:, :, None, None] * padded[:, None, :, :]
            bilinear = (left.reshape(nodes, -1).T @ right.reshape(nodes, -1)).reshape(
                room[first], width, room[second], dimension, width, dimension
            )
            block = block - (scale / variance) * bilinear.transpose(0, 5, 1, 2, 3, 4)
        size = dimension * width
        flat = block.reshape(room[first] * size, room[second] * size)
        if first == second:
            return flat + cascade.prior.precision * jx.eye(flat.shape[0], dtype)
        return flat

    def weights_block(first: int, second: int) -> Array:
        """The atoms of level ``first`` against the weights of ``second``."""
        level = max(first, second)
        lineage = lineages(level)
        pulled = jx.einsum("gkj,gk->gj", chain(level, lineage[first], first), below[level].pull)
        block = jx.einsum(
            "gax,gj,gb->ajxb",
            moving(first, lineage[first].node),
            pulled,
            through(second, lineage[second].node),
        )
        flat = block.reshape(room[first] * dimension * width, room[second])
        return -(scales[first] / variance) * flat * inverse[second][None, :]

    def pairs_block(first: int, second: int) -> Array:
        """The weights of level ``first`` against those of the later level ``second``."""
        lineage = lineages(second)
        counts = jx.einsum(
            "ga,gb,g->ab",
            through(first, lineage[first].node),
            through(second, lineage[second].node),
            below[second].mass,
        )
        return -counts * inverse[first][:, None] * inverse[second][None, :]

    def between_atoms(first: int, second: int) -> Array:
        if first <= second:
            return atoms_block(first, second)
        return atoms_block(second, first).T

    def between_weights(first: int, second: int) -> Array:
        if first == second:
            return jx.zeros((room[first], room[first]), dtype)
        if first < second:
            return pairs_block(first, second)
        return pairs_block(second, first).T

    every = range(depth)
    crossed = [[weights_block(first, second) for second in every] for first in every]
    blocks = jnp.block(
        [[between_atoms(first, second) for second in every] + crossed[first] for first in every]
        + [
            [crossed[second][first].T for second in every]
            + [between_weights(first, second) for second in every]
            for first in every
        ]
    )

    # ---- g_n g_nᵀ: the gradient of log p(y_n) of every datum, one row each
    def pulled_back(later: Array, level: int) -> Array:
        """``D_iᵀ ε`` of every entry at ``level`` from that at the next."""
        own = Affine.matrix(levels[level + 1].atoms[slots[:, level + 1]])
        return later + scales[level + 1] * jx.einsum("eji,ej->ei", own, later)

    pulls = list(itertools.accumulate(range(depth - 2, -1, -1), pulled_back, initial=residuals))[
        ::-1
    ]

    def of_atoms(level: int) -> Array:
        terms = held[:, None, None] * pulls[level][:, :, None] * inputs[level][:, None, :]
        place = datum * room[level] + slots[:, level]
        summed = jx.segment_sum(terms, place, lists.count * room[level])
        return (scales[level] / variance) * summed.reshape(lists.count, -1)

    def of_weights(level: int) -> Array:
        place = datum * room[level] + slots[:, level]
        summed = jx.segment_sum(held, place, lists.count * room[level])
        return summed.reshape(lists.count, room[level]) * inverse[level][None, :]

    gradients = jnp.concatenate(
        [of_atoms(level) for level in every] + [of_weights(level) for level in every], axis=1
    )
    return tied(blocks + gradients.T @ gradients, cascade)
