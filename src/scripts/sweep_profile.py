"""Where the time of ``clear.sweep.affine_sweep`` goes at d = 50, 30 atoms on each of 10 levels,
N = 2000, S = 64, in float32 on the GPU.

    python scripts/sweep_profile.py            (from cascade-clean/src)
"""

import sys

sys.path[:0] = [".", "..", "scripts"]

import clean  # noqa: F401  (full float32 products on the GPU, as the code as it was)
import jax
import jax.numpy as jnp
from mstep_comparison import cast, milliseconds, problem, responsibilities
from sweep_gpu import capacity_for

from clear import jx
from clear.rule import Affine
from clear.sweep import PrefixGroups, affine_sweep

SIZES, DIMENSION, COUNT, VARIANCE = (30,) * 10, 50, 2000, 1e-3


def main():
    fit, data, lists = problem(SIZES, DIMENSION, COUNT, VARIANCE)
    single, seen = cast(fit, jnp.float32), data.astype(jnp.float32)
    shares = jax.jit(responsibilities)(single, seen, lists)
    room = tuple(level.slots for level in single.levels)
    capacities = capacity_for(lists, room)
    groups = jax.jit(PrefixGroups.of, static_argnums=(1, 2))(lists, room, capacities)
    sweep = jax.jit(affine_sweep, static_argnums=(5, 6))
    whole = milliseconds(sweep, single, lists, groups, shares, seen, 1e-6, 1000)
    never = milliseconds(sweep, single, lists, groups, shares, seen, 1e-6, 0)

    entries = lists.slots.shape[0] * lists.slots.shape[1]
    last = len(SIZES) - 1
    slots = lists.slots.reshape(-1, len(SIZES))
    weights = shares.reshape(-1)
    points = jnp.repeat(seen, lists.size, axis=0)
    own = single.levels[last].atoms

    def leaf_pass(atoms, slot, entering, weights, points):
        """What the sweep does per list entry, twice: the last level's step, residuals and sums."""
        mine = atoms[slot]
        step = Affine.offset(mine) + jx.einsum("eij,ej->ei", Affine.matrix(mine), entering)
        residuals = weights[:, None] * (points - entering - step)
        pair = groups.group[last - 1] * room[last] + slot
        return jx.segment_sum(residuals, pair, capacities[last - 1] * room[last])

    per_entry = milliseconds(jax.jit(leaf_pass), own, slots[:, last], points, weights, points)
    print(
        f"device: {jax.devices()[0]}  float32   {entries} entries, d = {DIMENSION}, {len(SIZES)} levels"
    )
    print(f"  one sweep, with its solves                                  {whole:7.1f} ms")
    print(f"  one sweep, with no product G v taken                        {never:7.1f} ms")
    print(f"  so the solves by conjugate gradients                        {whole - never:7.1f} ms")
    print(f"  one pass over the list entries (done twice per sweep)       {per_entry:7.1f} ms")
    print(
        f"  the rest: the tree from the leaves up, states, directions   {never - 2 * per_entry:7.1f} ms"
    )


if __name__ == "__main__":
    main()
