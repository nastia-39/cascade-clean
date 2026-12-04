"""How far the Hessian of a fitted state is from the prior's ``λ I``, and where: what a cheaper
``log det H`` could lean on.

A stored state of an earlier run is taken through EM of the new code and mended, as in
``checkpoint_hessian``; its Hessian is formed in float64 and looked at:

    whole       how many eigenvalues differ from ``λ``, and how much of ``log det(H / λ)`` the
                largest of them hold
    by level    the same for the block of every level's atoms, and that block's
                ``log det`` against the series ``tr E − ½ tr E²``, ``E = H_ll / λ − I``
    coupling    ``log det H`` less the sum over the blocks of the levels, and of the atoms;
                the spectrum of ``H`` with the atoms' own blocks divided out
    the lists   how many paths of a datum hold its responsibility

    python scripts/hessian_spectrum.py ../runs/<run>/checkpoint.npz --ks 15 15 15 15 15 \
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

from clear.em import Solve, Stop, begun, e_step, em, fitted_capacities  # noqa: E402
from clear.hessian import affine_hessian, seen_atoms  # noqa: E402
from clear.moves import Criteria, mending  # noqa: E402
from clear.sweep import PrefixGroups  # noqa: E402


def fitted(cascade, lists, data, most):
    """EM to its stop, an atom that lost its weight or a merged pair mended, EM again."""
    run = em(cascade, lists, data, Solve(), Stop(gain=1e-5, most=most))
    cascade, lists = run.fit.cascade, run.fit.lists
    for _ in range(20):
        proposal = mending(begun(cascade, lists, data), data, Criteria())
        if proposal is None:
            break
        run = em(proposal.cascade, proposal.lists, data, Solve(), Stop(gain=1e-5, most=most))
        cascade, lists = run.fit.cascade, run.fit.lists
    return cascade, lists


def labels(cascade):
    """For every coordinate of the Hessian: its level (the weights of level ``l`` are
    ``depth + l``) and its atom within the level."""
    dimension = cascade.rule.dimension
    level, atom = [], []
    for index, seen in enumerate(seen_atoms(cascade)):
        slots, width = seen.shape[0], seen.shape[2]
        level.append(np.full(slots * dimension * width, index))
        atom.append(np.repeat(np.arange(slots), dimension * width))
    for index, measure in enumerate(cascade.levels):
        level.append(np.full(measure.slots, cascade.depth + index))
        atom.append(np.zeros(measure.slots, int))
    return np.concatenate(level), np.concatenate(atom)


def log_det(matrix):
    sign, value = np.linalg.slogdet(matrix)
    return float(value) if sign > 0 else float("nan")


def away(values, precision):
    ratio = values / precision
    return (
        f"above 1.01λ {int((ratio > 1.01).sum())}, 1.1λ {int((ratio > 1.1).sum())},"
        f" 2λ {int((ratio > 2).sum())}, 10λ {int((ratio > 10).sum())};"
        f" below 0.99λ {int((ratio < 0.99).sum())}, 0.9λ {int((ratio < 0.9).sum())}"
    )


def coupling(atoms, block):
    """``C = D^{-1/2} H D^{-1/2}`` with ``D`` the atoms' own blocks: its spectrum, what a
    series or a stochastic estimate of ``log det C`` would meet."""
    whiten = np.zeros_like(atoms)
    for key in np.unique(block):
        mine = np.flatnonzero(block == key)
        factor = np.linalg.cholesky(atoms[np.ix_(mine, mine)])
        whiten[np.ix_(mine, mine)] = np.linalg.inv(factor)
    wide = jnp.asarray(whiten)
    joined = wide @ jnp.asarray(atoms) @ wide.T
    values = np.asarray(jnp.linalg.eigvalsh(0.5 * (joined + joined.T)))
    excess = values - 1.0
    logs = np.log(values)
    print(
        f"coupling matrix C: eigenvalues from {values[0]:.4g} to {values[-1]:.4g};"
        f" |c − 1| above 0.01: {int((np.abs(excess) > 0.01).sum())}, 0.1:"
        f" {int((np.abs(excess) > 0.1).sum())}, 0.5: {int((np.abs(excess) > 0.5).sum())},"
        f" 0.9: {int((np.abs(excess) > 0.9).sum())}"
    )
    print(f"   log det C = {logs.sum():.2f}; one probe of a stochastic estimate is off by about"
          f" {np.sqrt(2 * np.sum(logs**2)):.1f}")  # fmt: skip
    order = np.argsort(-np.abs(logs))
    for share in (0.5, 0.9, 0.99):
        need = int(np.searchsorted(np.cumsum(np.abs(logs[order])), share * np.abs(logs).sum()) + 1)
        print(f"   {share:.0%} of Σ |log c| is held by {need} eigenvalues")
    sums, power = [], np.ones_like(excess)
    for term in range(1, 65):
        power = power * excess
        sums.append((sums[-1] if sums else 0.0) + (-1) ** (term + 1) * power.sum() / term)
    print("   series Σ (−1)^{k+1} tr E^k / k, E = C − I, to k = 2, 4, 8, 16, 32, 64: "
          + ", ".join(f"{sums[k - 1]:.2f}" for k in (2, 4, 8, 16, 32, 64)))  # fmt: skip


def looked_at(cascade, lists, data):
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
    kept = np.flatnonzero(np.asarray(used))
    matrix = np.asarray(matrix)[kept][:, kept]
    level, atom = (found[kept] for found in labels(cascade))
    depth = cascade.depth
    of_atoms = level < depth
    sizes = [int(measure.size) for measure in cascade.levels]
    scales = np.asarray(cascade.scales)
    print(
        f"\nK = {sizes}, t = {variance:.3g}, λ = {precision:g}; coordinates {len(kept)}"
        f" ({int(of_atoms.sum())} of atoms), data numbers N d = {count * dimension}"
    )

    # the lists
    held = np.asarray(shares)
    entropy = -np.sum(np.where(held > 0, held * np.log(np.maximum(held, 1e-300)), 0.0), axis=1)
    print(
        f"paths of a datum that hold its responsibility: exp(entropy) median"
        f" {np.median(np.exp(entropy)):.2f}, mean {np.mean(np.exp(entropy)):.2f};"
        f" with a share above 0.01: median {int(np.median((held > 0.01).sum(1)))},"
        f" most {int((held > 0.01).sum(1).max())}"
    )

    # the atoms alone: the weights are few and are kept apart
    atoms = matrix[of_atoms][:, of_atoms]
    values = np.asarray(jnp.linalg.eigvalsh(jnp.asarray(atoms)))
    total = float(np.sum(np.log(values / precision))) if values[0] > 0 else float("nan")
    print(f"atoms, whole: {away(values, precision)}")
    print(f"   smallest {values[0]:.3g}, largest {values[-1]:.3g}; log det(H / λ) = {total:.2f}")
    logs = np.sort(np.abs(np.log(values / precision)))[::-1]
    for share in (0.5, 0.9, 0.99, 0.999):
        need = int(np.searchsorted(np.cumsum(logs), share * logs.sum()) + 1)
        print(f"   {share:.1%} of Σ |log(h / λ)| is held by {need} eigenvalues")

    # by level
    print(
        f"   {'level':>5} {'s²/t':>9} {'coords':>7} {'>1.1λ':>6} {'>2λ':>6} {'<0.9λ':>6}"
        f" {'log det(H_ll/λ)':>16} {'series':>10} {'‖E‖':>8}"
    )
    by_level, by_atom = 0.0, 0.0
    for index in range(depth):
        mine = level[of_atoms] == index
        block = atoms[mine][:, mine]
        own = np.linalg.eigvalsh(block)
        exact = log_det(block / precision)
        excess = block / precision - np.eye(block.shape[0])
        series = float(np.trace(excess) - 0.5 * np.sum(excess * excess))
        by_level += exact
        for slot in np.unique(atom[of_atoms][mine]):
            one = atom[of_atoms][mine] == slot
            by_atom += log_det(block[one][:, one] / precision)
        ratio = own / precision
        print(
            f"   {index + 1:5d} {scales[index] ** 2 / variance:9.3g} {int(mine.sum()):7d}"
            f" {int((ratio > 1.1).sum()):6d} {int((ratio > 2).sum()):6d} {int((ratio < 0.9).sum()):6d}"
            f" {exact:16.2f} {series:10.2f} {np.abs(own / precision - 1).max():8.3g}"
        )
    print(
        f"coupling: log det(H / λ) {total:.2f}; less the levels' blocks {total - by_level:.2f};"
        f" less the atoms' blocks {total - by_atom:.2f}"
    )
    coupling(atoms, level[of_atoms] * 100000 + atom[of_atoms])
    everything = log_det(matrix)
    print(
        f"with the weights: log det H = {everything:.2f}; less that of the atoms alone and of"
        f" the weights alone {everything - log_det(atoms) - log_det(matrix[~of_atoms][:, ~of_atoms]):.2f}"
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
        looked_at(cascade, lists, data)
        sys.stdout.flush()


if __name__ == "__main__":
    jax.config.update("jax_default_matmul_precision", "highest")
    main()
