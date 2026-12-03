"""The affine rule's position step (every level in turn, ALGORITHM.md §3) two ways, in float32:

    direct      the matrix G of each atom formed (over a table of the distinct listed paths,
                its rows grouped by the atoms they share) and solved, by eigenvalues or by a
                Cholesky factor: the approach of the code as it was
    iterative   G⁻¹ξ by conjugate gradients on products G v alone, on the list entries as they
                are: no table, no grouping, no preconditioner, G never formed

Time is that of the whole step for all levels, compiled, on the device at hand.  Accuracy is
the gain of the frozen objective Q that the step reaches, against the gain of the direct step
taken in double precision; that one reference is the only thing here not in float32.

    python scripts/mstep_comparison.py            (from cascade-clean/src)
"""

import functools
import math
import sys
import time

sys.path[:0] = ["."]

import jax

jax.config.update("jax_enable_x64", True)  # for the reference only; what is timed is float32

import jax.numpy as jnp  # noqa: E402

from clear import jx  # noqa: E402
from clear.affine import (  # noqa: E402
    AffineEndpoints,
    AffineGeometry,
    WorkingCoordinates,
    affine_information,
)
from clear.cascade import Cascade  # noqa: E402
from clear.geometry import Cotangent, Point  # noqa: E402
from clear.information import ConjugateFisher, frozen_differential  # noqa: E402
from clear.lists import PathLists, log_weights, updated  # noqa: E402
from clear.measure import AtomicMeasure  # noqa: E402
from clear.metric import conjugate_sharp, moved  # noqa: E402
from clear.observation import Gaussian  # noqa: E402
from clear.paths import PathTable  # noqa: E402
from clear.rule import Affine  # noqa: E402

ROOM = 64


def cast(tree, dtype):
    def one(leaf):
        floating = isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
        return leaf.astype(dtype) if floating else leaf

    return jax.tree.map(one, tree)


def milliseconds(function, *arguments, repeats=5):
    jax.block_until_ready(function(*arguments))
    laps = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function(*arguments))
        laps.append(time.perf_counter() - start)
    return sorted(laps)[len(laps) // 2] * 1e3


def problem(sizes, dimension, count, variance):
    """A cascade away from the one its data were drawn from, the data and the lists of their
    heaviest paths (double precision)."""
    slots = max(8, max(sizes))
    keys = jx.split_key(jx.key(0), 2 * len(sizes) + 2)

    def level(index, size, away):
        atoms = jx.normal(keys[index], (slots, dimension, dimension + 1)) / math.sqrt(dimension)
        shift = jx.normal(keys[len(sizes) + index], atoms.shape) / math.sqrt(dimension)
        atoms = atoms + 0.1 * away * shift
        atoms = atoms.at[:, :, 1:].set(0.0) if index == 0 else atoms
        held = jx.arange(slots) < size
        return AtomicMeasure(atoms * held[:, None, None], held / size, held)

    scales = jx.asarray([0.5 ** (index + 1) for index in range(len(sizes))])
    rule, seen = Affine(dimension), Gaussian(variance)
    truth = Cascade(tuple(level(i, k, 0.0) for i, k in enumerate(sizes)), rule, seen, scales)
    fit = Cascade(tuple(level(i, k, 1.0) for i, k in enumerate(sizes)), rule, seen, scales)
    data = jx.vmap(truth.sample)(jx.split_key(keys[-1], count))
    lists = PathLists.single(fit.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(fit, lists, data)
    return fit, data, lists


def entry_endpoints(cascade, lists):
    return jx.vmap(jx.vmap(lambda path: cascade.endpoint(path).value))(lists.slots)


def responsibilities(cascade, data, lists):
    """``(N, S)``: the E-step on the lists."""
    residuals = data[:, None, :] - entry_endpoints(cascade, lists)
    scores = log_weights(cascade, lists) - jnp.sum(residuals**2, -1) / (
        2.0 * cascade.observation.variance
    )
    return jax.nn.softmax(scores, axis=1)


def objective(cascade, data, lists, shares):
    """``Q``: the frozen objective of §3 step 3, up to a constant."""
    residuals = data[:, None, :] - entry_endpoints(cascade, lists)
    fit = -jnp.sum(shares * jnp.sum(residuals**2, -1)) / (2.0 * cascade.observation.variance)
    return fit - 0.5 * cascade.prior.precision * jx.tree_vdot(cascade.atoms, cascade.atoms)


def direct_step(cascade, data, lists, shares, table, held, kind, factored):
    """Every level in turn with G formed over the table and solved."""
    weights = shares.reshape(-1)[held]
    masses = jx.segment_sum(weights, kind, table.rows)
    seen = jnp.repeat(data, lists.size, axis=0)[held]
    sums = jx.segment_sum(weights[:, None] * seen, kind, table.rows)

    def stepped(current, level):
        geometry = AffineGeometry.along(current, table)
        coordinates = WorkingCoordinates.of_level(geometry, level)
        metric = affine_information(current, table, level, masses, geometry, coordinates, factored)
        x = Point(coordinates.of(current.levels[level].atoms))
        residuals = sums - masses[:, None] * geometry.endpoints
        xi = frozen_differential(metric, x, Cotangent(residuals / current.observation.variance))
        atoms = coordinates.atoms(moved(x, metric.sharp(x, xi)).value)
        return current.with_level(level, current.levels[level].with_atoms(atoms))

    return functools.reduce(stepped, range(cascade.depth), cascade).atoms


def iterative_step(cascade, data, lists, shares, most):
    """Every level in turn by conjugate gradients on the list entries: G is only applied."""
    entries = PathTable(lists.slots.reshape(-1, cascade.depth), (), ())  # no grouping
    weights, seen = shares.reshape(-1), jnp.repeat(data, lists.size, axis=0)
    floor = 4.0 * jx.epsilon(data.dtype)

    def stepped(state, level):
        current, products = state
        geometry = AffineGeometry.along(current, entries)
        coordinates = WorkingCoordinates.of_level(geometry, level)
        endpoints = AffineEndpoints.along(current, entries, level, geometry, coordinates)
        variance = current.observation.variance
        metric = ConjugateFisher(
            endpoints,
            weights,
            current.observation.information(),
            current.prior.precision,
            floor,
            most,
        )
        x = Point(coordinates.of(current.levels[level].atoms))
        score = weights[:, None] * (seen - geometry.endpoints) / variance
        xi = frozen_differential(metric, x, Cotangent(score))
        step, taken, _ = conjugate_sharp(metric, x, xi, floor, most)
        atoms = coordinates.atoms(moved(x, step).value)
        after = current.with_level(level, current.levels[level].with_atoms(atoms))
        return after, (*products, taken)

    final, products = functools.reduce(stepped, range(cascade.depth), (cascade, ()))
    return final.atoms, jnp.stack(products)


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
        """Nats of the exact step's gain that a float32 step does not reach."""
        reached = float(
            objective(fit.with_atoms(cast(atoms, jnp.float64)), data, lists, exact_shares)
        )
        return whole - (reached - before)

    single, seen = cast(fit, jnp.float32), data.astype(jnp.float32)
    shares = jax.jit(responsibilities)(single, seen, lists)
    assert shares.dtype == jnp.float32
    blocks = dimension * (dimension + 1)
    print(
        f"\nK={sizes} d={dimension} N={count} S={ROOM} t={variance:g}: {count * ROOM} entries,"
        f" {table.rows} distinct paths, {blocks} unknowns per atom; the exact step gains {whole:.4g} nats"
    )
    print(f"  {'':44s} {'time':>10s}   {'nats short of':>14s}   products per level")
    print(f"  {'':44s} {'':>10s}   {'the exact step':>14s}")
    direct = jax.jit(direct_step, static_argnums=7)
    for name, factored in (
        ("direct, G formed, by eigenvalues", False),
        ("direct, G formed, by Cholesky factor", True),
    ):
        atoms = direct(single, seen, lists, shares, table, held, kind, factored)
        assert atoms[0].dtype == jnp.float32
        took = milliseconds(direct, single, seen, lists, shares, table, held, kind, factored)
        print(f"  {name:44s} {took:8.2f} ms   {short(atoms):14.3e}")
    iterative = jax.jit(iterative_step, static_argnums=4)
    for most in (2000, 100, 30):
        atoms, products = iterative(single, seen, lists, shares, most)
        assert atoms[0].dtype == jnp.float32
        took = milliseconds(iterative, single, seen, lists, shares, most)
        name = (
            "iterative, to float32's limit"
            if most == 2000
            else f"iterative, at most {most} products"
        )
        print(f"  {name:44s} {took:8.2f} ms   {short(atoms):14.3e}   {[int(v) for v in products]}")


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32 (reference in float64)")
    for dimension in (10, 40):
        for variance in (5e-2, 1e-3, 1e-5):
            report((6, 6, 6), dimension, 2000, variance)
    report((20, 20, 20), 40, 2000, 1e-3)
