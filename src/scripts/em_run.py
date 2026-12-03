"""EM on lists (``clear.em.em``) run to its stop on the device at hand, float32, affine rule:
the steps it takes, the time of a step, and how often the groups outgrow their room.

    python scripts/em_run.py            (from cascade-clean/src)
"""

import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax
from list_update_comparison import ROOM, scene

from clear.em import Solve, Stop, _climb, begun, em
from clear.lists import PathLists, updated


def away(truth, dimension):
    """The cascade the data were drawn from with its atoms moved, to be fitted back."""
    moved = tuple(
        atoms
        + 0.1
        * jax.random.normal(jax.random.key(index), atoms.shape)
        * level.support[:, None, None]
        / dimension**0.5
        for index, (atoms, level) in enumerate(zip(truth.atoms, truth.levels, strict=True))
    )
    return truth.with_atoms((moved[0].at[:, :, 1:].set(0.0), *moved[1:]))


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    jax.config.update("jax_default_matmul_precision", "highest")
    for sizes, dimension, most in (
        ((8, 8, 8, 8), 10, 300),
        ((20, 20, 20), 40, 300),
        ((30,) * 10, 50, 60),
    ):
        truth, _, data = scene("affine", sizes, dimension, 2000, 1e-3)
        cascade = away(truth, dimension)
        lists = PathLists.single(cascade.levels, 2000, ROOM)
        for _ in range(3):
            lists = jax.jit(updated)(cascade, lists, data)
        first = float(begun(cascade, lists, data).objective.value)
        laps = []
        for _ in range(2):  # the second run has everything compiled
            _climb.cache_info()
            start = time.perf_counter()
            run = em(cascade, lists, data, Solve(), Stop(most=most))
            jax.block_until_ready(run)
            laps.append(time.perf_counter() - start)
        print(
            f"K={sizes[0]}x{len(sizes)} d={dimension}: {int(run.steps)} steps, objective {first:.1f} -> "
            f"{float(run.fit.objective.value):.1f}, last gain {float(run.gain):.4f}, "
            f"{int(run.products)} products; first run {laps[0]:.1f} s, again {laps[1]:.2f} s "
            f"({1e3 * laps[1] / int(run.steps):.1f} ms a step); "
            f"loops compiled so far {_climb.cache_info().currsize}"
        )
