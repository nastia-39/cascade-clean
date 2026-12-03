"""The error of keeping the lists by proposals (``clear.lists.resampled``) and not by
substitution (``clear.lists.updated``), where it matters: inside EM, with lists that are
already good and atoms that have just moved by one EM step.

Part 1, one step.  From lists settled by substitution, one EM step is taken (weights, then the
position sweep), and the lists are then brought up to date each way.  The error of a way is,
per datum, the log of the listed sum that substitution reaches minus the one it reaches, in
nats: what that datum's list fails to hold.

Part 2, ten steps.  EM is run ten steps with each way of keeping the lists after every step.
The fits are then judged alike: each one's lists are settled by substitution at its own atoms,
and the listed log-likelihood compared (and the likelihood over every path, where they can be
enumerated).

Float32, affine rule.

    python scripts/proposal_error.py            (from cascade-clean/src)
"""

import sys

sys.path[:0] = [".", "..", "scripts"]

import clean  # noqa: F401  (full float32 products on the GPU)
import jax
import jax.numpy as jnp
from list_update_comparison import every_path
from mstep_comparison import cast, problem

from clear import jx
from clear.lists import listed_log_likelihood, listed_log_weights, resampled, updated
from clear.sweep import PrefixGroups, affine_sweep

like = jax.jit(listed_log_likelihood)
weigh = jax.jit(listed_log_weights)
substitute = jax.jit(updated)
propose = {
    count: jax.jit(lambda c, held, y, k, count=count: resampled(c, held, y, k, count)[0])
    for count in (16, 64, 256)
}
counts_of = jax.jit(PrefixGroups.counts, static_argnums=1)
grouped = jax.jit(PrefixGroups.of, static_argnums=(1, 2))
sweep = jax.jit(affine_sweep, static_argnums=(5, 6))


def em_step(cascade, lists, data):
    """One EM step on the lists as they are: the weights, then the positions."""
    shares = jax.nn.softmax(weigh(cascade, lists, data), axis=1)
    room = tuple(level.slots for level in cascade.levels)
    capacities = tuple(1 << max(0, (int(c) - 1).bit_length()) for c in counts_of(lists, room))
    groups = grouped(lists, room, capacities)
    atoms, _ = sweep(cascade, lists, groups, shares, data, 1e-6, 1000)
    slots, flat = lists.slots.reshape(-1, cascade.depth), shares.reshape(-1)
    levels = tuple(
        level.with_atoms(atoms[index]).with_weights(
            jx.segment_sum(flat, slots[:, index], level.slots) / data.shape[0]
        )
        for index, level in enumerate(cascade.levels)
    )
    return cascade.with_levels(levels)


def settled(cascade, lists, data, rounds=3):
    for _ in range(rounds):
        lists = substitute(cascade, lists, data)
    return lists


WAYS = {
    "substitution": lambda c, held, y, step: substitute(c, held, y),
    "proposals, 16 per datum": lambda c, held, y, step: propose[16](
        c, held, y, jax.random.key(100 + step)
    ),
    "proposals, 64 per datum": lambda c, held, y, step: propose[64](
        c, held, y, jax.random.key(100 + step)
    ),
    "proposals, 256 per datum": lambda c, held, y, step: propose[256](
        c, held, y, jax.random.key(100 + step)
    ),
    "lists left as they were": lambda c, held, y, step: held,
}


def report(sizes, dimension, count, variance, enumerate_all):
    fit, data, lists = problem(sizes, dimension, count, variance)
    cascade, data = cast(fit, jnp.float32), data.astype(jnp.float32)
    lists = settled(cascade, lists, data)
    label = f"{sizes[0]} atoms on each of {len(sizes)} levels" if len(sizes) > 4 else f"K={sizes}"
    print(f"\n=== affine, {label}, d={dimension}, N={count}, S={lists.size}, t={variance:g} ===")

    moved = em_step(cascade, lists, data)
    reference = like(moved, WAYS["substitution"](moved, lists, data, 0), data)
    print(
        "\nPart 1: after one EM step, the lists brought up to date once.  Error per datum against substitution, nats:"
    )
    print(
        f"  {'':26s} {'total':>11s} {'mean':>10s} {'median':>10s} {'95% of data below':>18s} {'largest':>10s} {'data off by > 0.001':>20s}"
    )
    for name, way in WAYS.items():
        if name == "substitution":
            continue
        error = reference - like(moved, way(moved, lists, data, 0), data)
        ordered = jnp.sort(error)
        print(
            f"  {name:26s} {float(error.sum()):11.4f} {float(error.mean()):10.2e} {float(ordered[count // 2]):10.2e}"
            f" {float(ordered[int(0.95 * count)]):18.2e} {float(ordered[-1]):10.3f} {int((error > 1e-3).sum()):14d} of {count}"
        )
    gain = float(jnp.sum(reference - like(cascade, lists, data)))
    print(
        f"  (for scale: that EM step with substitution raised the listed log-likelihood by {gain:.1f} nats)"
    )

    print(
        "\nPart 2: ten EM steps, the lists kept each way after every step; then every fit judged on lists settled by substitution:"
    )
    whole = "   log-lik over every path" if enumerate_all else ""
    print(f"  {'':26s} {'listed log-lik':>15s} {'short of substitution':>22s}{whole}")
    results = {}
    for name, way in WAYS.items():
        current, held = cascade, lists
        for step in range(10):
            current = em_step(current, held, data)
            held = way(current, held, data, step)
        judged = float(jnp.sum(like(current, settled(current, held, data), data)))
        exact = float(jnp.sum(every_path(current, data))) if enumerate_all else None
        results[name] = (judged, exact)
    best = results["substitution"][0]
    for name, (judged, exact) in results.items():
        tail = f"   {exact:22.2f}" if enumerate_all else ""
        print(f"  {name:26s} {judged:15.2f} {best - judged:22.4f}{tail}")
    start = float(jnp.sum(like(cascade, lists, data)))
    print(
        f"  (for scale: the ten steps with substitution raised the listed log-likelihood by {best - start:.1f} nats, from {start:.2f})"
    )


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    report((8, 8, 8, 8), 10, 2000, 1e-3, enumerate_all=True)
    report((6, 6, 6), 50, 2000, 1e-3, enumerate_all=True)
    report((30,) * 10, 50, 2000, 1e-3, enumerate_all=False)
