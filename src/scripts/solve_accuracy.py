"""How much of a position step is lost when its system is solved without forming the matrix.

For the affine rule, one level at a time, the step of ALGORITHM.md §3 is ``δ = G⁻¹ ξ``.  This
script takes that step three ways and compares each with the direct solve in double precision:

    direct, float32      the matrix formed and solved by eigenvalues (as the code as it was)
    iterative, float64   conjugate gradients on products ``G v`` alone (``conjugate_sharp``)
    iterative, float32   the same in single precision

What is lost is given in nats: ``Q(δ*) − Q(δ) = ½ |δ − δ*|²_G``, the part of the gain of the
exact step ``½ ξᵀδ*`` that the approximate step does not reach.  The descent stops when a whole
step gains less than 1e-3 nats, so a loss far below that changes nothing.

    python scripts/solve_accuracy.py            (from cascade-clean/src; uses the GPU if free)
"""

import math
import sys

sys.path[:0] = ["."]

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clear import jx  # noqa: E402
from clear.affine import AffineGeometry, WorkingCoordinates, affine_information  # noqa: E402
from clear.cascade import Cascade  # noqa: E402
from clear.geometry import Cotangent, Point, Tangent  # noqa: E402
from clear.information import frozen_differential  # noqa: E402
from clear.lists import PathLists, log_weights, updated  # noqa: E402
from clear.measure import AtomicMeasure  # noqa: E402
from clear.metric import conjugate_sharp  # noqa: E402
from clear.observation import Gaussian  # noqa: E402
from clear.paths import PathTable  # noqa: E402
from clear.rule import Affine  # noqa: E402

ROOM, SLOTS, CAPS = 64, 8, (30, 100, 300, 1000)


def cast(tree, dtype):
    """Every floating-point array of a pytree in ``dtype``."""

    def one(leaf):
        floating = isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
        return leaf.astype(dtype) if floating else leaf

    return jax.tree.map(one, tree)


def problem(sizes, dimension, count, variance):
    """A cascade away from the one its data were drawn from, the data, the lists of their
    heaviest paths and the table of the distinct listed paths.  Double precision."""
    keys = jx.split_key(jx.key(0), 2 * len(sizes) + 2)

    def level(index, size, moved):
        atoms = jx.normal(keys[index], (SLOTS, dimension, dimension + 1)) / math.sqrt(dimension)
        shift = jx.normal(keys[len(sizes) + index], atoms.shape) / math.sqrt(dimension)
        atoms = atoms + 0.1 * moved * shift
        atoms = atoms.at[:, :, 1:].set(0.0) if index == 0 else atoms
        held = jx.arange(SLOTS) < size
        return AtomicMeasure(atoms * held[:, None, None], held / size, held)

    scales = jx.asarray([0.5 ** (index + 1) for index in range(len(sizes))])
    rule, seen = Affine(dimension), Gaussian(variance)
    truth = Cascade(tuple(level(i, k, 0.0) for i, k in enumerate(sizes)), rule, seen, scales)
    fit = Cascade(tuple(level(i, k, 1.0) for i, k in enumerate(sizes)), rule, seen, scales)
    data = jx.vmap(truth.sample)(jx.split_key(keys[-1], count))
    lists = PathLists.single(fit.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(fit, lists, data)
    held = jx.flatnonzero(lists.listed.reshape(-1))  # the entries that hold a path
    entries = lists.slots.reshape(-1, len(sizes))[held]
    first, kind = jx.unique_rows(entries)
    return fit, data, lists, PathTable.of(entries[first]), (held, kind)


def frozen(cascade, data, lists, table, kind):
    """``N_κ`` and ``Σ_n r (y_n − e_κ)`` per row of the table, from the responsibilities on
    the lists, in the precision of the cascade."""
    endpoints = jx.vmap(jx.vmap(lambda path: cascade.endpoint(path).value))(lists.slots)
    residuals = data[:, None, :] - endpoints
    variance = cascade.observation.variance
    scores = log_weights(cascade, lists) - jnp.sum(residuals**2, -1) / (2.0 * variance)
    held, kind = kind
    shares = jax.nn.softmax(scores, axis=1).reshape(-1)[held]
    masses = jx.segment_sum(shares, kind, table.rows)
    sums = jx.segment_sum(
        shares[:, None] * residuals.reshape(-1, data.shape[1])[held], kind, table.rows
    )
    return masses, sums


def steps(cascade, data, lists, table, kind, level):
    """The step of one level in atom coordinates, directly and by conjugate gradients stopped
    after each of ``CAPS`` products; with the metric, its point and the differential."""
    masses, sums = frozen(cascade, data, lists, table, kind)
    geometry = AffineGeometry.along(cascade, table)
    coordinates = WorkingCoordinates.of_level(geometry, level)
    metric = affine_information(cascade, table, level, masses, geometry, coordinates)
    x = Point(coordinates.of(cascade.levels[level].atoms))
    xi = frozen_differential(metric, x, Cotangent(sums / cascade.observation.variance))
    direct = coordinates.atoms(metric.sharp(x, xi).value)
    floor = 4.0 * jx.epsilon(data.dtype)
    stopped = [conjugate_sharp(metric, x, xi, floor, cap) for cap in CAPS]
    iterated = [coordinates.atoms(step.value) for step, _, _ in stopped]
    return direct, iterated, [taken for _, taken, _ in stopped], (metric, coordinates, x, xi)


def report(sizes, dimension, count, variance):
    fit, data, lists, table, kind = problem(sizes, dimension, count, variance)
    print(f"\nK={sizes} d={dimension} N={count} S={ROOM} t={variance:g}: {table.rows} distinct listed paths,"
          f" {dimension * (dimension + 1)} unknowns per atom")  # fmt: skip
    print(
        "  level  gain of the  |  nats lost by           |  nats lost by the iterative solve after 30 / 100 / 300 / 1000"
    )
    print(
        "         exact step   |  direct solve, float32  |  products (and the products it took to converge)"
    )
    for level in range(len(sizes)):
        run = jax.jit(lambda c, y, level=level: steps(c, y, lists, table, kind, level)[:3])
        exact, _, _, (metric, coordinates, x, xi) = steps(fit, data, lists, table, kind, level)
        gain = 0.5 * float(jx.tree_vdot(xi.value, coordinates.of(exact)))

        def lost(step, exact=exact, metric=metric, coordinates=coordinates, x=x):
            error = Tangent(coordinates.of(step.astype(jnp.float64) - exact))
            return 0.5 * float(metric.norm2(x, error))

        rows = {}
        for name, dtype in (("float64", jnp.float64), ("float32", jnp.float32)):
            direct, iterated, taken = run(cast(fit, dtype), data.astype(dtype))
            assert direct.dtype == dtype
            rows[name] = (lost(direct), [lost(step) for step in iterated], int(taken[-1]))
        print(f"  {level}      {gain:10.3e}   |  {rows['float32'][0]:10.1e}             |  float64: "
              + " ".join(f"{v:8.1e}" for v in rows["float64"][1]) + f"   ({rows['float64'][2]})")  # fmt: skip
        print("                      |                         |  float32: "
              + " ".join(f"{v:8.1e}" for v in rows["float32"][1]) + f"   ({rows['float32'][2]})")  # fmt: skip


if __name__ == "__main__":
    print("device:", jax.devices()[0])
    for dimension in (10, 30):
        for variance in (5e-2, 1e-3, 1e-5):
            report((6, 6, 6), dimension, 2000, variance)
