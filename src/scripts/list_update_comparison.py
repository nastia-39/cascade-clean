"""Finding each datum's heaviest paths: the code as it was against the two ways of ``clear.lists``.

    clean         clean.lists.resample(heaviest): every listed path with each atom of a level in
                  place of its own, one level at a time; table rebuilt on the host
    substitution  clear.lists.updated: the same search, in compiled code, no table
    proposals     clear.lists.resampled: paths drawn level by level, pooled with the list,
                  the S heaviest distinct kept

Correctness is how much of the likelihood the lists hold: ``Σ_n [log p(y_n) − log Σ_listed]``,
the nats missing from the lists, with ``p(y_n)`` summed over every path where they can all be
enumerated.  Zero is every path's mass on the lists.  Float32, on the device at hand.

    python scripts/list_update_comparison.py            (from cascade-clean/src)
"""

import math
import sys
import time

sys.path[:0] = [".", ".."]

import jax
import jax.numpy as jnp
import numpy as np
from clean import lists as old
from clean import model, shift

from clear import jx
from clear.cascade import Cascade
from clear.lists import PathLists, listed_log_likelihood, resampled, updated
from clear.measure import AtomicMeasure
from clear.observation import Gaussian
from clear.paths import PathTable
from clear.rule import Affine, Translation

ROOM = 64
KEY = jax.random.key(0)


def milliseconds(function, repeats=5):
    jax.block_until_ready(function())
    laps = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function())
        laps.append(time.perf_counter() - start)
    return sorted(laps)[len(laps) // 2] * 1e3


def scene(rule, sizes, dimension, count, variance, slots=None):
    """A cascade, the state of the code as it was for it, and data drawn from it."""
    rng = np.random.default_rng(0)
    slots = slots or max(8, max(sizes))
    affine = rule == "affine"
    shape = (dimension, dimension + 1) if affine else (dimension, 1)

    def atoms_of(index, size):
        atoms = np.zeros((slots, *shape), np.float32)
        atoms[:size] = rng.normal(size=(size, *shape)) / math.sqrt(dimension)
        if affine and index == 0:
            atoms[:, :, 1:] = 0.0
        return jnp.asarray(atoms)

    theta = tuple(atoms_of(index, size) for index, size in enumerate(sizes))
    on = tuple(jnp.arange(slots) < size for size in sizes)
    weights = tuple(
        jnp.where(held, 1.0 / size, 0.0).astype(jnp.float32)
        for held, size in zip(on, sizes, strict=True)
    )
    scales = jnp.asarray([0.5 ** (index + 1) for index in range(len(sizes))], jnp.float32)
    state = model.State(theta, weights, on, None)
    levels = tuple(
        AtomicMeasure(a if affine else a[:, :, 0], w, o)
        for a, w, o in zip(theta, weights, on, strict=True)
    )
    cascade = Cascade(
        levels, Affine(dimension) if affine else Translation(dimension), Gaussian(variance), scales
    )
    data = jx.vmap(cascade.sample)(jx.split_key(jax.random.key(1), count))
    return cascade, state, data


def every_path(cascade, data):
    """``(N,)``: ``log p(y_n)`` summed over every path through the atoms."""
    paths = PathTable.through(cascade.levels).slots
    endpoints = jax.jit(lambda c, p: c.endpoints(p))(cascade, paths)
    weights = jx.vmap(cascade.log_weight)(paths)
    variance = cascade.observation.variance
    constant = 0.5 * data.shape[1] * math.log(2.0 * math.pi * variance)

    def of_datum(datum):
        return (
            jax.nn.logsumexp(weights - jnp.sum((datum - endpoints) ** 2, -1) / (2.0 * variance))
            - constant
        )

    return jax.lax.map(of_datum, data, batch_size=64)


def as_lists(chains):
    chains = jnp.asarray(chains)
    listed = jnp.all(chains >= 0, axis=-1)
    return PathLists(jnp.where(listed[:, :, None], chains, chains[:, :1, :]), listed)


def as_chains(lists):
    return np.where(np.asarray(lists.listed)[:, :, None], np.asarray(lists.slots), -1)


def compare(rule, sizes, dimension, count, variance, enumerate_all=True, with_clean=True):
    cascade, state, data = scene(rule, sizes, dimension, count, variance)
    extra = {"alternatives": shift._conditional} if rule == "translation" else {}
    temperature = jnp.asarray(variance, jnp.float32)
    like = jax.jit(listed_log_likelihood)
    whole = float(jnp.sum(every_path(cascade, data))) if enumerate_all else None
    paths = math.prod(sizes)
    print(
        f"\n{rule}, K={sizes if len(set(sizes)) > 1 or len(sizes) < 5 else f'{sizes[0]} x {len(sizes)} levels'},"
        f" d={dimension}, N={count}, S={ROOM}, t={variance:g}: {paths:.3g} paths"
    )

    def missing(lists):
        held = float(jnp.sum(like(cascade, lists, data)))
        return f"{whole - held:12.4f}" if enumerate_all else f"{held:14.2f}"

    column = "nats missing" if enumerate_all else "listed log-lik"
    substitution = jax.jit(updated)
    proposals = {
        count_: jax.jit(lambda c, held, y, k, count_=count_: resampled(c, held, y, k, count_)[0])
        for count_ in (16, 64)
    }

    def clean_once(lists):
        on_lists = old.with_chains(state, as_chains(lists))
        return as_lists(
            old.resample(
                on_lists, data, cascade.scales, temperature, KEY, ROOM, heaviest=True, **extra
            ).paths.chains
        )

    single = PathLists.single(cascade.levels, count, ROOM)
    print(
        f"  from one path per datum                    {column:>14s} after round 1, 2, 3, 4              time per round"
    )
    rows = [
        ("substitution (clear.lists.updated)", lambda lists, r: substitution(cascade, lists, data))
    ]
    rows += [
        (
            f"proposals, {c} per datum (resampled)",
            lambda lists, r, c=c: proposals[c](cascade, lists, data, jax.random.key(10 + r)),
        )
        for c in (16, 64)
    ]
    if with_clean:
        rows = [("clean (lists.resample, heaviest)", lambda lists, r: clean_once(lists))] + rows
    for name, step in rows:
        lists, reached = single, []
        try:
            for round_ in range(4):
                lists = step(lists, round_)
                reached.append(missing(lists))
            took = milliseconds(lambda step=step: step(single, 0).slots, repeats=3)
            print(f"  {name:40s} {' '.join(reached)}   {took:9.2f} ms")
        except Exception as error:  # the code as it was can run out of memory at the largest size
            print(f"  {name:40s} failed: {str(error).splitlines()[0][:90]}")
    print(f"  {'(start)':40s} {missing(single)}")


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    jax.config.update("jax_default_matmul_precision", "highest")
    compare("translation", (6, 6, 6), 50, 2000, 5e-2)
    compare("translation", (6, 6, 6), 50, 2000, 1e-3)
    compare("translation", (8, 8, 8, 8), 50, 2000, 1e-3)
    compare("affine", (6, 6, 6), 10, 2000, 1e-3)
    compare("affine", (6, 6, 6), 50, 2000, 1e-3)
    compare("affine", (8, 8, 8, 8), 10, 2000, 1e-3)
    compare("affine", (30,) * 10, 50, 2000, 1e-3, enumerate_all=False, with_clean=False)
