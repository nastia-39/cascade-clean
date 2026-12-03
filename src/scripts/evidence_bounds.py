"""The log-determinant of the affine rule's evidence: the exact one of the code as it was
(``clean.evidence``, the whole Hessian formed and factored) against upper bounds of it that
form no matrix larger than one atom's.

With ``H`` the Hessian of ``F_t`` where EM has stopped (positive definite there):

    exact            log det H
    blocks of H      Σ_atoms log det H_kk + Σ_levels log det H_ww        (Fischer's inequality)
    blocks of G      the same with G_k = (s²/t) Σ_{g∋k} (f fᵀ) ⊗ M_g + d I in place of H_kk:
                     H_kk with the spread of the data over their paths not taken off
    diagonal         Σ log diag G_k in the eigenbasis of the atom's Kronecker factors (Hadamard)
    trace            n log d + tr(G − d I) / d
    Kronecker        log det of ((Σ_g M_g) ⊗ (Σ_g n_g f fᵀ) / n_k) s²/t + d I: not a bound

Each bound is at least the one above it.  The evidence holds ``½ log det``, so what is printed
is half the excess over the exact value: the nats by which the evidence is understated.

Float32, on the device at hand, 64 listed paths per datum.

    python scripts/evidence_bounds.py            (from cascade-clean/src)
"""

import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from clean import evidence, model
from clean import lists as old
from list_update_comparison import ROOM, scene

from clear import jx
from clear.em import Solve, Stop, em, fitted_capacities
from clear.lists import PathLists, onward_maps, updated
from clear.sweep import PrefixGroups, extended


def seconds(function, repeats=3):
    jax.block_until_ready(function())
    laps = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function())
        laps.append(time.perf_counter() - start)
    return sorted(laps)[len(laps) // 2]


# ------------------------------------------------------------------ the pieces of every level
def pieces(cascade, lists, shares, capacities):
    """Per level but the last: of every group ``M_g = Σ r PᵀP`` ``(g, d, d)``, ``f_g``
    ``(g, m)`` and its mass ``(g,)``.  For the last level, where ``P = I``:
    ``A_k = Σ r ũ ũᵀ`` ``(slots, m, m)``."""
    depth, dimension = cascade.depth, cascade.rule.dimension
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, capacities)
    turns, _ = onward_maps(cascade, lists.slots)
    states = jx.vmap(jx.vmap(cascade.states))(lists.slots)
    held = shares.reshape(-1)
    slots = lists.slots.reshape(-1, depth)

    def inputs(level):
        if level == 0:
            return jx.ones((held.shape[0], 1), held.dtype)
        return extended(states[level].value.reshape(-1, dimension))

    def of_level(level):
        turn = turns[level].reshape(-1, dimension, dimension)
        squares = held[:, None, None] * jx.einsum("eki,ekj->eij", turn, turn)
        group, capacity = groups.group[level], capacities[level]
        curvature = jx.segment_sum(squares, group, capacity)
        vectors = inputs(level)
        own = jx.zeros((capacity, vectors.shape[1]), held.dtype).at[group].set(vectors)
        return curvature, own, jx.segment_sum(held, group, capacity)

    last = depth - 1
    vectors = inputs(last)
    outer = held[:, None, None] * vectors[:, :, None] * vectors[:, None, :]
    return (
        groups,
        [of_level(level) for level in range(last)],
        jx.segment_sum(outer, slots[:, last], room[last]),
    )


def log_det(matrices):
    return jnp.linalg.slogdet(matrices)[1]


def bounds(cascade, lists, shares, capacities):
    """For every level ``(slots,)`` per atom: log det of the blocks ``G_k``, the diagonal
    bound, the trace bound and the Kronecker value."""
    groups, below, last = pieces(cascade, lists, shares, capacities)
    dimension, variance = cascade.rule.dimension, cascade.observation.variance
    prior = cascade.prior.precision
    out = []
    for level, (curvature, own, mass) in enumerate(below):
        factor = cascade.scales[level] ** 2 / variance
        count, width = cascade.levels[level].slots, own.shape[1]
        members, here, owner = groups.members[level], groups.held[level], groups.owner[level]
        atom = groups.atom[level]
        size = dimension * width
        # the blocks, formed: Σ_g M_g[i, j] F_g[a, b] as products of whole blocks of groups
        flat = curvature.reshape(-1, dimension * dimension)[members] * here[:, :, None]
        faces = (own[:, :, None] * own[:, None, :]).reshape(-1, width * width)[members]
        sums = jx.segment_sum(jx.einsum("cwp,cwq->cpq", flat, faces), owner, count)
        sums = sums.reshape(count, dimension, dimension, width, width).transpose(0, 1, 3, 2, 4)
        block = factor * sums.reshape(count, size, size) + prior * jx.eye(size, own.dtype)
        # the Kronecker factors of every atom, and the diagonal in their eigenbasis
        real = (jx.arange(mass.shape[0]) < groups.count[level]).astype(own.dtype)
        total = jx.segment_sum(curvature * real[:, None, None], atom, count)
        faced = jx.segment_sum(
            (mass * real)[:, None, None] * own[:, :, None] * own[:, None, :], atom, count
        )
        through = jnp.maximum(jx.segment_sum(mass * real, atom, count), jx.tiny(own.dtype))
        high, turned = jx.eigh(total)
        wide, basis = jx.eigh(faced / through[:, None, None])
        along = jx.einsum("gij,gix,gjx->gx", curvature, turned[atom], turned[atom])
        across = jx.einsum("gm,gmx->gx", own, basis[atom]) ** 2
        outer = (along * real[:, None])[:, :, None] * across[:, None, :]
        diagonal = factor * jx.segment_sum(outer, atom, count) + prior
        kronecker = factor * high[:, :, None] * wide[:, None, :] + prior
        trace = size * jnp.log(prior) + jnp.sum(diagonal - prior, axis=(1, 2)) / prior
        out.append(
            (
                log_det(block),
                jnp.sum(jnp.log(diagonal), axis=(1, 2)),
                trace,
                jnp.sum(jnp.log(jnp.maximum(kronecker, prior)), axis=(1, 2)),
            )
        )
    # the last level: G_k = I ⊗ ((s²/t) A_k + d I), which every way but the trace has exactly
    factor = cascade.scales[-1] ** 2 / variance
    width = last.shape[1]
    small = factor * last + prior * jx.eye(width, last.dtype)
    whole = dimension * log_det(small)
    trace = dimension * (
        width * jnp.log(prior) + factor * jnp.trace(last, axis1=1, axis2=2) / prior
    )
    out.append((whole, whole, trace, whole))
    return out


def totals(cascade, per_level):
    """The four values summed over the atoms of the supports."""
    return [
        float(sum(jnp.sum(jnp.where(level.support, values[index], 0.0))
                  for level, values in zip(cascade.levels, per_level, strict=True)))
        for index in range(4)
    ]  # fmt: skip


# ----------------------------------------------------------------------- the exact Hessian
def exact(cascade, lists, data):
    """The Hessian of the code as it was, the time to form and to factor it, its log det,
    whether the factor exists, and the log det of its blocks: atoms, and weights."""
    count, dimension, depth = cascade.levels[0].slots, cascade.rule.dimension, cascade.depth
    chains = np.where(np.asarray(lists.listed)[:, :, None], np.asarray(lists.slots), -1)
    state = model.State(
        tuple(level.atoms for level in cascade.levels),
        tuple(level.weights for level in cascade.levels),
        tuple(level.support for level in cascade.levels),
        None,
    )
    held = model.packed(old.with_chains(state, chains), room=count)
    temperature = jnp.asarray(cascade.observation.variance, jnp.float32)
    form = lambda: evidence._reduced(held, data, cascade.scales, temperature)[1]  # noqa: E731
    forming = seconds(form)
    hessian = form()
    factoring = seconds(lambda: evidence._factor(hessian)[0])
    value, valid = evidence._factor(hessian)
    atoms_at, weights_at, _ = evidence.layout((count,) * depth, dimension)
    ranks = model.ranks(depth, dimension)
    of_atoms = of_weights = 0.0
    for level in range(depth):
        size = dimension * ranks[level]
        start = atoms_at[level]
        part = hessian[start : start + count * size, start : start + count * size]
        blocks = part.reshape(count, size, count, size)[jnp.arange(count), :, jnp.arange(count), :]
        of_atoms += float(jnp.sum(log_det(blocks)))
        start = weights_at[level]
        of_weights += float(log_det(hessian[start : start + count, start : start + count]))
    return hessian.shape[0], forming, factoring, float(value), bool(valid), of_atoms, of_weights


# ------------------------------------------------------------------------------ one scene
def compare(truth_atoms, fitted_atoms, depth, dimension, count, variance):
    _, _, data = scene(
        "affine", (truth_atoms,) * depth, dimension, count, variance, slots=truth_atoms
    )
    print(
        f"\ndata from {truth_atoms} atoms on each of {depth} levels, d = {dimension}, N = {count},"
        f" t = {variance:g}"
    )
    print(
        f"  {'atoms':>5} {'coords':>7} {'EM steps':>8} {'log det H':>11} {'exists':>6} |"
        f" {'H blocks':>9} {'G blocks':>9} {'diagonal':>9} {'trace':>10} {'Kronecker':>10} |"
        f" {'exact s':>8} {'G blocks s':>10} {'diag+trace s':>12}"
    )
    for atoms in fitted_atoms:
        start, _, _ = scene("affine", (atoms,) * depth, dimension, count, variance, slots=atoms)
        lists = PathLists.single(start.levels, count, ROOM)
        for _ in range(3):
            lists = jax.jit(updated)(start, lists, data)
        run = em(start, lists, data, Solve(), Stop(gain=1e-3, most=400))
        fit = run.fit
        size, forming, factoring, value, valid, of_atoms, of_weights = exact(
            fit.cascade, fit.lists, data
        )
        capacities = fitted_capacities(fit.cascade, fit.lists)
        every = jax.jit(lambda c, held, r: bounds(c, held, r, capacities))
        cheap = jax.jit(lambda c, held, r: [v[1:3] for v in bounds(c, held, r, capacities)])
        args = (fit.cascade, fit.lists, fit.found.shares)
        blocks, diagonal, trace, kronecker = totals(fit.cascade, every(*args))
        excess = [
            0.5 * (v + of_weights - value) for v in (of_atoms, blocks, diagonal, trace, kronecker)
        ]
        print(
            f"  {atoms:5d} {size:7d} {int(run.steps):8d} {value:11.1f} {valid!s:>6} |"
            f" {excess[0]:9.2f} {excess[1]:9.2f} {excess[2]:9.2f} {excess[3]:10.1f} {excess[4]:10.2f} |"
            f" {forming + factoring:8.3f} {seconds(lambda: every(*args)):10.4f}"
            f" {seconds(lambda: cheap(*args)):12.4f}",
            flush=True,
        )


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    print(
        "columns between the bars: nats by which the evidence is understated (½ excess of log det)"
    )
    jax.config.update("jax_default_matmul_precision", "highest")
    compare(4, (2, 3, 4, 5, 6), 3, 10, 2000, 1e-3)
    compare(4, (2, 3, 4, 5, 6), 3, 10, 2000, 1e-2)
    compare(6, (4, 6, 8), 4, 10, 2000, 1e-3)
    compare(4, (3, 4, 5), 3, 20, 2000, 1e-3)
    compare(6, (4, 6, 8), 3, 30, 2000, 1e-3)
