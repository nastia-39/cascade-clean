"""How far the float32 evidence is from the float64 one, for ``clear.evidence.affine_laplace``
and for the code as it was (``clean.evidence.laplace``), at the same fitted cascade.

The fit is made in float32.  Printed: everything of ``−log Z`` but the part of the data
(prior, half the log determinant, normaliser), in float64 by the new code, and the error of
each float32 value against it.

    python scripts/evidence_precision.py            (from cascade-clean/src)
"""

import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from clean import evidence as old  # noqa: E402
from evidence_comparison import as_it_was  # noqa: E402
from list_update_comparison import ROOM, scene  # noqa: E402

from clear.em import Solve, Stop, em, fitted_capacities  # noqa: E402
from clear.evidence import affine_laplace  # noqa: E402
from clear.lists import PathLists, updated  # noqa: E402


def cast(tree, dtype):
    """Every floating-point leaf as ``dtype``."""

    def one(leaf):
        floating = isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
        return leaf.astype(dtype) if floating else leaf

    return jax.tree.map(one, tree)


def rest(found):
    return float(-found.objective.log_prior + 0.5 * found.log_determinant - found.log_normaliser)


def compare(atoms, depth, dimension, count, variance):
    start, _, data = scene("affine", (atoms,) * depth, dimension, count, variance, slots=atoms)
    start, data = cast(start, jnp.float32), cast(data, jnp.float32)
    lists = PathLists.single(start.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    fit = em(start, lists, data, Solve(), Stop(gain=1e-3, most=1000)).fit
    capacities = fitted_capacities(fit.cascade, fit.lists)
    closed = jax.jit(lambda c, held, y: affine_laplace(c, held, y, capacities)[0])
    single = closed(fit.cascade, fit.lists, data)
    began = time.perf_counter()
    double = closed(cast(fit.cascade, jnp.float64), fit.lists, cast(data, jnp.float64))
    jax.block_until_ready(double)
    took = time.perf_counter() - began
    _, theirs, valid = old.laplace(
        as_it_was(fit.cascade, fit.lists), data, fit.cascade.scales, jnp.float32(variance)
    )
    assert single.log_determinant.dtype == jnp.float32 and theirs.dtype == jnp.float32
    print(
        f"{atoms:5d} {depth:6d} {dimension:3d} {bool(double.valid)!s:>6} {bool(single.valid)!s:>6}"
        f" {bool(valid)!s:>6} {rest(double):14.3f} {rest(single) - rest(double):10.3f}"
        f" {float(theirs) - rest(double):10.3f} {took:8.1f}",
        flush=True,
    )


if __name__ == "__main__":
    print("device:", jax.devices()[0])
    jax.config.update("jax_default_matmul_precision", "highest")
    print(
        "atoms levels   d  valid: f64, ours f32, clean f32    rest f64   ours f32   clean f32   f64 s"
    )
    compare(4, 3, 10, 2000, 1e-3)
    compare(4, 3, 20, 2000, 1e-3)
    compare(8, 4, 20, 2000, 1e-3)
    compare(6, 3, 30, 2000, 1e-3)
    compare(6, 3, 50, 2000, 1e-3)
