"""A stored state of an earlier run (``runs/*/checkpoint*.npz``), taken through EM of the new
code (``clear.em.em``: the lists updated after every step) until it stops, and its Hessian
looked at: is it positive definite in float32, in float64, and what are its smallest
eigenvalues.  An atom that EM leaves without weight is then taken out (``moves.mending``).

The data are drawn as the run drew them (``clean.scene.draw``).  The fit is in float32; the
Hessian of the same state is then formed again in float64.

    python scripts/checkpoint_hessian.py ../runs/<run>/checkpoint.npz --ks 15 15 15 15 15 \
        --d 15 --n 1000 --rho 0.4 --sigma 0.00035          (from cascade-clean/src)
"""

import argparse
import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from clean.scene import draw  # noqa: E402
from evidence_precision import cast  # noqa: E402

from clear.cascade import Cascade  # noqa: E402
from clear.em import Solve, Stop, begun, e_step, em, fitted_capacities  # noqa: E402
from clear.evidence import affine_laplace  # noqa: E402
from clear.hessian import affine_hessian  # noqa: E402
from clear.lists import PathLists, updated  # noqa: E402
from clear.measure import AtomicMeasure  # noqa: E402
from clear.moves import Criteria, mending, separations  # noqa: E402
from clear.observation import Gaussian  # noqa: E402
from clear.rule import Affine  # noqa: E402
from clear.sweep import PrefixGroups  # noqa: E402


def stored(path, dimension, scales):
    """The cascade of a checkpoint, its atoms in use at the front of arrays of their number."""
    file = np.load(path)
    levels = []
    for index in range(len(scales)):
        weights = file[f"weights_{index}"]
        held = weights > 0
        flat = file[f"atoms_{index}"][held]
        atoms = np.concatenate(
            [flat[:, :dimension, None], flat[:, dimension:].reshape(-1, dimension, dimension)], 2
        )
        levels.append(
            AtomicMeasure(
                jnp.asarray(atoms, jnp.float32),
                jnp.asarray(weights[held] / weights[held].sum(), jnp.float32),
                jnp.ones(int(held.sum()), bool),
            )
        )
    variance = float(file["t"])
    return Cascade(
        tuple(levels), Affine(dimension), Gaussian(variance), jnp.asarray(scales, jnp.float32)
    )


def listed(cascade, data, size):
    """Lists of ``size`` paths a datum, updated until they no longer change."""
    lists = PathLists.single(cascade.levels, data.shape[0], size)
    step = jax.jit(updated)
    for _ in range(40):
        new = step(cascade, lists, data)
        same = bool(jnp.all(new.slots == lists.slots) & jnp.all(new.listed == lists.listed))
        lists = new
        if same:
            break
    return lists


def looked_at(name, cascade, lists, data):
    """One line on the state, and the smallest eigenvalues of its Hessian in float64."""
    count = data.shape[0]
    variance = float(cascade.observation.variance)
    capacities = fitted_capacities(cascade, lists)
    closed = jax.jit(lambda c, held, y: affine_laplace(c, held, y, capacities)[0])
    single = closed(cascade, lists, data)
    wide, wide_data = cast(cascade, jnp.float64), cast(data, jnp.float64)
    double = closed(wide, lists, wide_data)

    def whole(c, held, y):
        room = tuple(level.slots for level in c.levels)
        groups = PrefixGroups.of(held, room, capacities)
        found = e_step(c, held, y)
        matrix, used = affine_hessian(c, held, groups, found.shares, y)
        apart = [jnp.min(separations(c, held, found.shares, i)) for i in range(c.depth)]
        return matrix, used, jnp.stack(apart)

    matrix, used, apart = jax.jit(whole)(wide, lists, wide_data)
    kept = np.flatnonzero(np.asarray(used))
    matrix = matrix[kept][:, kept]
    diagonal = jnp.diagonal(matrix)
    scale = 1.0 / jnp.sqrt(jnp.abs(diagonal))
    plain = np.asarray(jnp.linalg.eigvalsh(matrix))
    scaled = np.asarray(jnp.linalg.eigvalsh(matrix * scale[:, None] * scale[None, :]))
    least = [
        float(jnp.min(jnp.where(level.support, level.weights, jnp.inf))) * count
        for level in cascade.levels
    ]
    print(f"\n-- {name}: K = {[int(level.size) for level in cascade.levels]}, t = {variance:.4g}")
    print(
        f"   -log likelihood {-float(jnp.sum(double.objective.log_likelihood)):.2f};"
        f" coordinates {len(kept)}; groups {capacities}"
    )
    print(f"   valid: float32 {bool(single.valid)}, float64 {bool(double.valid)}")
    print(
        f"   eigenvalues of H (float64): {int((plain <= 0).sum())} not positive;"
        f" smallest {plain[:4].round(4).tolist()}; largest {plain[-1]:.4g}"
        f"; prior's is {cascade.prior.precision:g}"
    )
    print(
        f"   of H scaled to a unit diagonal: smallest {scaled[:4].tolist()}; largest"
        f" {scaled[-1]:.4g}; float32 resolves about {len(kept) * 6e-8:.1e}"
    )
    print(f"   smallest diagonal entry {float(jnp.min(diagonal)):.4g}")
    print(f"   least data of an atom, per level: {[round(v, 3) for v in least]}")
    print(
        f"   least separation of two atoms over t, per level: "
        f"{[float(f'{v:.3g}') for v in np.asarray(apart) / variance]}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--ks", type=int, nargs="+", required=True)
    parser.add_argument("--d", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--rho", type=float, default=0.5)
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument("--paths", type=int, default=128)
    parser.add_argument("--most", type=int, default=3000)
    args = parser.parse_args()
    scales = np.array([args.rho ** (i + 1) for i in range(len(args.ks))], np.float32)
    _, _, data, _ = draw(
        0, tuple(args.ks), args.d, scales, args.sigma, args.n, max(args.n // 4, 200)
    )
    data = jnp.asarray(data, jnp.float32)
    cascade = stored(args.checkpoint, args.d, scales)
    print("device:", jax.devices()[0], " checkpoint:", args.checkpoint, flush=True)
    lists = listed(cascade, data, args.paths)
    looked_at("as stored, lists updated", cascade, lists, data)
    for gain in (1e-3, 1e-5):
        began = time.perf_counter()
        run = em(cascade, lists, data, Solve(), Stop(gain=gain, most=args.most))
        cascade, lists = run.fit.cascade, run.fit.lists
        took = time.perf_counter() - began
        name = f"after EM to a gain of {gain:g} ({int(run.steps)} steps, {took:.0f} s)"
        looked_at(name, cascade, lists, data)
        sys.stdout.flush()
    for _ in range(20):
        proposal = mending(begun(cascade, lists, data), data, Criteria())
        if proposal is None:
            break
        run = em(proposal.cascade, proposal.lists, data, Solve(), Stop(gain=1e-3, most=args.most))
        cascade, lists = run.fit.cascade, run.fit.lists
        name = f"an atom of level {proposal.level + 1} that lost its weight taken out, then EM"
        looked_at(f"{name} ({int(run.steps)} steps)", cascade, lists, data)
        sys.stdout.flush()


if __name__ == "__main__":
    jax.config.update("jax_default_matmul_precision", "highest")
    main()
