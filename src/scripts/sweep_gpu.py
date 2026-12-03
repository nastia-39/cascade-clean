"""The affine rule's position step as a sweep over the levels (Gauss-Seidel: each level solved
exactly given the others, in turn), in float32 on the GPU, four ways:

    clean          clean.descent.positions on its table of distinct paths (made on the host)
    table          clear.affine on a table of distinct paths (made on the host), full blocks
    entries        this file: the list entries as they are, fixed shapes, nothing on the host

``entries`` uses three facts.  (1) Entries that share their atoms up to the level share the
input state, so the small matrices ``r DᵀD`` are added per such group first; the group of an
entry is read from its slots (a number in mixed radix), with no search and a number of groups
known in advance.  (2) The data see only as many directions of an atom as there are distinct
input states, at most ``m = min(Π slots before the level, d + 1)``; the system is solved in
those ``d m`` coordinates and the rest is the prior's.  (3) On the last level ``D = I`` and the
system is ``m × m``.

Accuracy: the gain of the frozen objective the step reaches, against that of the same sweep in
double precision.

    python scripts/sweep_gpu.py            (from cascade-clean/src)
"""

import functools
import math
import sys

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from clean import descent, model
from clean import lists as old_lists
from mstep_comparison import (
    cast,
    direct_step,
    milliseconds,
    objective,
    problem,
    responsibilities,
)

from clear import jx
from clear.affine import AffineGeometry, summed_by_group
from clear.linear import solved_by_factor
from clear.paths import PathTable
from clear.rule import Affine
from clear.sweep import PrefixGroups, affine_sweep


def entries_step(cascade, data, lists, shares):
    """Every level in turn, on the list entries, with fixed shapes."""
    depth, dimension = cascade.depth, cascade.rule.dimension
    slots = lists.slots.reshape(-1, depth)
    weights, seen = shares.reshape(-1), jnp.repeat(data, lists.size, axis=0)
    room = [level.slots for level in cascade.levels]
    entries = PathTable(slots, (), ())
    variance, precision = cascade.observation.variance, cascade.prior.precision

    def stepped(current, level):
        geometry = AffineGeometry.along(current, entries)
        downstream, scale = geometry.downstream[level], current.scales[level]
        atoms, atom = current.levels[level].atoms, slots[:, level]
        extended = jnp.concatenate([jnp.ones_like(seen[:, :1]), geometry.inputs[level]], axis=1)
        # the directions the input states span: at most as many as there are distinct ones
        kept = min(math.prod(room[:level]), dimension + 1)
        if level == 0:
            basis = jx.eye(dimension + 1, seen.dtype)[:, :1]
            states = jnp.ones_like(seen[:, :1])
        else:
            values, vectors = jx.eigh(extended.T @ extended)
            basis = vectors[:, -kept:]
            resolution = values[-1] * (dimension + 1) * 8 * jx.epsilon(seen.dtype)
            states = (extended @ basis) * (values[-kept:] > resolution)[None, :]
        present = atoms @ basis  # (slots, d, kept)
        pulled = jx.einsum("pij,pi->pj", downstream, weights[:, None] * (seen - geometry.endpoints))
        fit = scale * jx.segment_sum(pulled[:, :, None] * states[:, None, :], atom, room[level])
        covector = fit / variance - precision * present
        shift = variance * precision
        if level == depth - 1:  # D = I: one (kept x kept) system per atom
            moments = (weights[:, None] * states)[:, :, None] * states[:, None, :]
            gram = scale**2 * jx.segment_sum(moments, atom, room[level])
            rows = solved_by_factor(gram, shift, variance * jnp.swapaxes(covector, 1, 2))
            change = jnp.swapaxes(rows, 1, 2)
        else:
            # the group of an entry: its slots up to the level, as one number
            group = functools.reduce(
                lambda code, j: code * room[j] + slots[:, j], range(level + 1), 0
            )
            groups = math.prod(room[: level + 1])
            squares = jx.einsum("pij,pik->pjk", downstream, downstream)
            inside = jx.segment_sum(weights[:, None, None] * squares, group, groups)
            count = jx.segment_sum(jnp.ones_like(weights), group, groups)
            shared = jx.segment_sum(states, group, groups) / jnp.maximum(count, 1.0)[:, None]
            blocks = summed_by_group(
                jx.arange(groups) % room[level],
                room[level],
                lambda square, state: jx.einsum("pjJ,pb,pc->pjbJc", square, state, state),
                (inside, shared),
            )
            size = dimension * kept
            system = scale**2 * blocks.reshape(room[level], size, size)
            column = variance * covector.reshape(room[level], size, 1)
            change = solved_by_factor(system, shift, column).reshape(covector.shape)
        moved = (present + change) @ basis.T  # outside the kept directions the prior gives zero
        return current.with_level(level, current.levels[level].with_atoms(moved))

    return functools.reduce(stepped, range(depth), cascade).atoms


def capacity_for(lists, room):
    """Per level but the last, a power of two with room for its groups."""
    counts = jax.jit(PrefixGroups.counts, static_argnums=1)(lists, room)
    return tuple(1 << max(0, (int(count) - 1).bit_length()) for count in counts)


def grouped_rows(single, seen, lists, shares, short=None):
    """Time (and accuracy, if it can be had) of ``clear.sweep.affine_sweep``."""
    room = tuple(level.slots for level in single.levels)
    capacity = capacity_for(lists, room)
    make = jax.jit(PrefixGroups.of, static_argnums=(1, 2))
    groups = make(lists, room, capacity)
    assert bool(groups.fit)
    print(
        f"  {'groups from the lists (once per list update)':46s} {milliseconds(make, lists, room, capacity):8.2f} ms"
        f"   capacity {capacity}, groups per level {[int(v) for v in groups.count]}"
    )
    sweep = jax.jit(affine_sweep, static_argnums=(5, 6))
    for tolerance in (1e-6, 1e-4, 1e-2):
        atoms, products = sweep(single, lists, groups, shares, seen, tolerance, 1000)
        assert atoms[0].dtype == jnp.float32
        took = milliseconds(sweep, single, lists, groups, shares, seen, tolerance, 1000)
        gap = f"{short(atoms):30.3e}" if short else " " * 30
        name = f"clear.sweep on groups, residual below {tolerance:g}"
        print(f"  {name:46s} {took:8.2f} ms   {gap}   products {[int(v) for v in products]}")


def clean_state(cascade, lists):
    """The cascade and its lists as a state of the code as it was."""
    chains = np.where(np.asarray(lists.listed)[:, :, None], np.asarray(lists.slots), -1)
    state = model.State(
        tuple(level.atoms for level in cascade.levels),
        tuple(level.weights for level in cascade.levels),
        tuple(level.support for level in cascade.levels),
        None,
    )
    return old_lists.with_chains(state, chains)


def report(sizes, dimension, count, variance):
    fit, data, lists = problem(sizes, dimension, count, variance)
    held = jx.flatnonzero(lists.listed.reshape(-1))
    first, kind = jx.unique_rows(lists.slots.reshape(-1, len(sizes))[held])
    table = PathTable.of(lists.slots.reshape(-1, len(sizes))[held][first])
    exact_shares = responsibilities(fit, data, lists)
    before = float(objective(fit, data, lists, exact_shares))
    exact = jax.jit(direct_step, static_argnums=7)(
        fit, data, lists, exact_shares, table, held, kind, False
    )
    whole = float(objective(fit.with_atoms(exact), data, lists, exact_shares)) - before

    def short(atoms):
        reached = float(
            objective(fit.with_atoms(cast(atoms, jnp.float64)), data, lists, exact_shares)
        )
        return whole - (reached - before)

    single, seen = cast(fit, jnp.float32), data.astype(jnp.float32)
    shares = jax.jit(responsibilities)(single, seen, lists)
    print(
        f"\nK={sizes} d={dimension} N={count} S={lists.size} t={variance:g}: {count * lists.size} entries,"
        f" {table.rows} distinct paths, {dimension * (dimension + 1)} unknowns per atom; the exact sweep gains {whole:.4g} nats"
    )
    print(f"  {'':46s} {'time':>10s}   {'nats short of the exact sweep':>30s}")

    state = clean_state(single, lists)
    scales, temperature = single.scales, jnp.asarray(variance, jnp.float32)
    moments = descent.moments(state, seen, scales, temperature)
    for name, fast in (
        ("clean (table on host), by eigenvalues", False),
        ("clean (table on host), by Cholesky factor", True),
    ):
        positions = jax.jit(
            lambda s, m, fast=fast: descent.positions(s, m, scales, temperature, fast)[0].theta
        )
        took = milliseconds(positions, state, moments)
        print(f"  {name:46s} {took:8.2f} ms   {short(positions(state, moments)):30.3e}")
    direct = jax.jit(direct_step, static_argnums=7)
    took = milliseconds(direct, single, seen, lists, shares, table, held, kind, True)
    atoms = direct(single, seen, lists, shares, table, held, kind, True)
    print(f"  {'table (on host), full blocks, Cholesky':46s} {took:8.2f} ms   {short(atoms):30.3e}")
    grouped_rows(single, seen, lists, shares, short)
    on_entries = jax.jit(entries_step)
    atoms = on_entries(single, seen, lists, shares)
    assert atoms[0].dtype == jnp.float32
    took = milliseconds(on_entries, single, seen, lists, shares)
    print(
        f"  {'entries, fixed shapes, nothing on the host':46s} {took:8.2f} ms   {short(atoms):30.3e}"
    )


def large(sizes, dimension, count, variance):
    """A size at which only the sweep on groups is run."""
    fit, data, lists = problem(sizes, dimension, count, variance)
    single, seen = cast(fit, jnp.float32), data.astype(jnp.float32)
    shares = jax.jit(responsibilities)(single, seen, lists)
    print(
        f"\nK={sizes[0]} on each of {len(sizes)} levels, d={dimension} N={count} S={lists.size} t={variance:g}:"
        f" {count * lists.size} entries, {dimension * (dimension + 1)} unknowns per atom"
    )
    grouped_rows(single, seen, lists, shares)


if __name__ == "__main__":
    assert isinstance(Affine(1), Affine)
    print("device:", jax.devices()[0], " float32 (the reference sweep in float64)")
    jax.config.update("jax_default_matmul_precision", "highest")
    for dimension in (10, 40):
        for variance in (5e-2, 1e-5):
            report((6, 6, 6), dimension, 2000, variance)
    report((20, 20, 20), 40, 2000, 1e-3)
    report((6, 6, 6, 6), 40, 2000, 1e-3)
    large((30,) * 10, 50, 2000, 1e-3)
