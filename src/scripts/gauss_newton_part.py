"""How much of ``log det H`` the Gauss–Newton part holds, at a fitted state of an earlier run:
whether the evidence could be taken in the coordinates of the data.

With ``J`` the Jacobian of the endpoints of the listed paths in the atoms, ``ρ = y − e`` the
residuals and ``r`` the responsibilities, the Hessian in the atoms is

    H = λ I + (1/t) Σ r JᵀJ  −  Cov_r(Jᵀρ / t)  −  (1/t) Σ r (∇²e · ρ).

The script forms ``J`` path by path (the ``TOP`` heaviest paths of a datum), and compares
``log det`` of: the whole ``H`` (``clear.hessian.affine_hessian``); the first two terms; the
first three; the first two with each datum on its heaviest path alone; and that last one
taken in the coordinates of the data, ``P log λ + log det(I + J Jᵀ / (λ t))``.

    python scripts/gauss_newton_part.py ../runs/<run>/checkpoint.npz --ks 15 15 15 15 15 \
        --d 15 --n 1000 --rho 0.4 --sigma 0.00035          (from cascade-clean/src)
"""

import argparse
import sys

sys.path[:0] = [".", "..", "scripts"]

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from checkpoint_hessian import listed, stored  # noqa: E402
from clean.scene import draw  # noqa: E402
from evidence_precision import cast  # noqa: E402
from hessian_spectrum import fitted, labels  # noqa: E402

from clear.em import e_step, fitted_capacities  # noqa: E402
from clear.hessian import affine_hessian, seen_atoms  # noqa: E402
from clear.rule import Affine  # noqa: E402
from clear.sweep import PrefixGroups  # noqa: E402

TOP = 4


def log_det(matrix):
    sign, value = jnp.linalg.slogdet(matrix)
    return float(value) if float(sign) > 0 else float("nan")


def endpoint(atoms, scales):
    """The endpoint of the path through ``atoms`` ``(L, d, d + 1)``, from the origin."""
    state = jnp.zeros(atoms.shape[1], atoms.dtype)
    for level in range(atoms.shape[0]):
        step = Affine.offset(atoms[level]) + Affine.matrix(atoms[level]) @ state
        state = state + scales[level] * step
    return state


def jacobian(cascade, slots, kept):
    """``J`` ``(paths · d, coordinates in use)`` and the endpoints ``(paths, d)``, for paths
    given by their atoms' ``slots`` ``(paths, L)``."""
    depth, dimension = cascade.depth, cascade.rule.dimension
    scales = cascade.scales
    own = jnp.stack(
        [cascade.levels[level].atoms[slots[:, level]] for level in range(depth)], axis=1
    )
    ends = jax.vmap(lambda atoms: endpoint(atoms, scales))(own)
    moved = np.asarray(jax.vmap(jax.jacfwd(lambda atoms: endpoint(atoms, scales)))(own))
    widths = [seen.shape[2] for seen in seen_atoms(cascade)]
    sizes = [
        level.slots * dimension * width for level, width in zip(cascade.levels, widths, strict=True)
    ]
    paths = slots.shape[0]
    out = np.zeros((paths * dimension, sum(sizes) + sum(level.slots for level in cascade.levels)))
    rows = (np.arange(paths)[:, None, None] * dimension) + np.arange(dimension)[None, :, None]
    for level in range(depth):
        span = dimension * widths[level]
        start = sum(sizes[:level]) + np.asarray(slots[:, level]) * span
        columns = start[:, None, None] + np.arange(span)[None, None, :]
        out[rows, columns] = moved[:, :, level, :, : widths[level]].reshape(paths, dimension, span)
    return out[:, kept], ends


def compared(cascade, lists, data):
    count, dimension = data.shape[0], cascade.rule.dimension
    precision = float(cascade.prior.precision)
    variance = float(cascade.observation.variance)
    capacities = fitted_capacities(cascade, lists)
    wide, wide_data = cast(cascade, jnp.float64), cast(data, jnp.float64)

    def whole(c, held, y):
        room = tuple(level.slots for level in c.levels)
        found = e_step(c, held, y)
        matrix, used = affine_hessian(
            c, held, PrefixGroups.of(held, room, capacities), found.shares, y
        )
        return matrix, used, found.shares

    matrix, used, shares = jax.jit(whole)(wide, lists, wide_data)
    level, _ = labels(cascade)
    kept = np.flatnonzero(np.asarray(used) & (level < cascade.depth))
    full = jnp.asarray(np.asarray(matrix)[kept][:, kept])
    size = len(kept)
    print(
        f"\nK = {[int(m.size) for m in cascade.levels]}, t = {variance:.3g}, λ = {precision:g};"
        f" coordinates of atoms {size}, data numbers N d = {count * dimension}",
        flush=True,
    )

    held = np.asarray(shares)
    order = np.argsort(-held, axis=1)[:, :TOP]
    weight = np.take_along_axis(held, order, axis=1)
    print(f"the {TOP} heaviest paths hold at least {weight.sum(1).min():.6f} of a datum")
    weight = weight / weight.sum(1, keepdims=True)
    slots = np.take_along_axis(np.asarray(lists.slots), order[:, :, None], axis=1)
    moved, ends = jacobian(wide, jnp.asarray(slots.reshape(count * TOP, -1)), kept)
    moved = jnp.asarray(moved)
    residuals = jnp.repeat(wide_data, TOP, axis=0) - ends
    flat = jnp.asarray(weight.reshape(-1))
    eye = jnp.eye(size)

    by_row = jnp.repeat(flat, dimension)
    newton = precision * eye + (moved.T * by_row) @ moved / variance
    pulls = jnp.einsum(
        "pjc,pj->pc", moved.reshape(count * TOP, dimension, size), residuals
    ) / variance  # fmt: skip
    means = jnp.einsum("nk,nkc->nc", jnp.asarray(weight), pulls.reshape(count, TOP, size))
    spread = (pulls.T * flat) @ pulls - means.T @ means
    first = moved.reshape(count, TOP, dimension, size)[:, 0].reshape(count * dimension, size)
    hard = precision * eye + first.T @ first / variance
    dual = jnp.eye(count * dimension) + first @ first.T / (precision * variance)

    base = size * np.log(precision)
    exact = log_det(full)
    rows = [
        ("the whole H", exact),
        ("λ I + Σ r JᵀJ / t  (Gauss–Newton)", log_det(newton)),
        ("  the same less Cov_r(Jᵀρ / t)", log_det(newton - spread)),
        ("  the same, each datum on its heaviest path", log_det(hard)),
        ("  that, in the coordinates of the data", base + log_det(dual)),
    ]
    print(f"   {'':<46} {'log det(· / λ)':>15} {'less the whole':>15}")
    for name, value in rows:
        print(f"   {name:<46} {value - base:15.2f} {value - exact:15.2f}", flush=True)
    rest = full - (newton - spread)
    print(
        f"   what is left, the term of ∇²e · ρ: norm {float(jnp.linalg.norm(rest)):.4g} against"
        f" {float(jnp.linalg.norm(full - precision * eye)):.4g} of H − λ I;"
        f" the mean of |ρ|² / (t d) is {float(jnp.mean(jnp.sum(residuals[::TOP] ** 2, 1))) / (variance * dimension):.3f}"
    )
    factor = jnp.linalg.cholesky(newton)
    inner = jax.scipy.linalg.solve_triangular(factor, full, lower=True)
    joined = jax.scipy.linalg.solve_triangular(factor, inner.T, lower=True)
    values = np.asarray(jnp.linalg.eigvalsh(0.5 * (joined + joined.T)))
    away = np.abs(values - 1)
    print(
        f"   H against the Gauss–Newton part, eigenvalues of G^(-1/2) H G^(-1/2): from"
        f" {values[0]:.4g} to {values[-1]:.4g}; more than 0.01 from 1: {int((away > 0.01).sum())},"
        f" 0.1: {int((away > 0.1).sum())}, 0.5: {int((away > 0.5).sum())}"
    )
    logs = np.log(np.maximum(values, 1e-300))
    print(
        f"   one probe of a stochastic estimate of that correction is off by about"
        f" {np.sqrt(2 * np.sum(logs**2)):.1f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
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
    print("device:", jax.devices()[0], flush=True)
    for path in args.checkpoints:
        print(f"\n== {path}", flush=True)
        cascade = stored(path, args.d, scales)
        cascade, lists = fitted(cascade, listed(cascade, data, args.paths), data, args.most)
        print("fitted", flush=True)
        compared(cascade, lists, data)


if __name__ == "__main__":
    jax.config.update("jax_default_matmul_precision", "highest")
    main()
