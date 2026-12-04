"""How the time of one judged split grows with the number of levels, in the new code
(``clear.moves``) and in the code as it was, with the dimension, the atoms of a level and the
data held fixed.  The trial is taken apart: the descent on the twinned lists, the lists cut to
what they keep, the descent again, and the evidence; for each descent the steps it took.

Both stop a descent when a step gains no more than 1e-3, at 1000 steps at most.  Each part is
run twice and the second is timed, so nothing is compiled in the time shown.

Float32, on the device at hand, 64 listed paths per datum.

    python scripts/birth_depth.py            (from cascade-clean/src)
"""

import sys

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from birth_timing import GAIN, MOST, as_it_was, clock
from clean import descent, model
from clean import evidence as old_evidence
from clean import lists as old_lists
from list_update_comparison import ROOM, scene

from clear.em import Solve, Stop, em, fitted_capacities
from clear.lists import PathLists, cut, updated
from clear.moves import evaluated, split_proposed
from clear.split import splits
from clear.sweep import PrefixGroups


def twice(function):
    function()
    return clock(function)


def ours(proposal, data, solve, stop):
    """Steps and seconds of the two descents, seconds of the cut and of the evidence."""
    wide, first = twice(lambda: em(proposal.cascade, proposal.lists, data, solve, stop))
    kept, cutting = twice(
        lambda: jax.jit(lambda c, held: cut(c, held, data, ROOM))(wide.fit.cascade, wide.fit.lists)
    )
    narrow, second = twice(lambda: em(wide.fit.cascade, kept, data, solve, stop))
    found, judging = twice(lambda: evaluated(narrow.fit, data))
    steps = int(wide.steps) + int(narrow.steps)
    return steps, first + second, cutting, judging, found


def theirs(proposal, data, variance):
    scales = proposal.cascade.scales
    t = jnp.asarray(variance, jnp.float32)
    tol, most = jnp.asarray(GAIN, jnp.float32), jnp.asarray(MOST)
    state = as_it_was(proposal.cascade, proposal.lists)
    (wide, _, first_steps, _), first = twice(
        lambda: descent.descend(state, data, scales, t, tol, most)
    )
    resampled, cutting = twice(
        lambda: old_lists.resample(
            wide,
            data,
            scales,
            t,
            jax.random.PRNGKey(0),
            ROOM,
            levels=(proposal.level,),
            heaviest=True,
        )
    )
    (narrow, _, second_steps, _), second = twice(
        lambda: descent.descend(resampled, data, scales, t, tol, most)
    )
    slots = int(narrow.w[0].shape[0])
    packed = model.packed(narrow, room=slots)
    _, judging = twice(lambda: old_evidence.laplace(packed, data, scales, t))
    return int(first_steps) + int(second_steps), first + second, cutting, judging


def compare(depth, truth_atoms=4, atoms=3, dimension=10, count=2000, variance=1e-2, trials=2):
    _, _, data = scene(
        "affine", (truth_atoms,) * depth, dimension, count, variance, slots=truth_atoms
    )
    start, _, _ = scene("affine", (atoms,) * depth, dimension, count, variance, slots=truth_atoms)
    lists = PathLists.single(start.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    solve, stop = Solve(), Stop(gain=GAIN, most=MOST)
    fit = em(start, lists, data, solve, stop).fit
    room = tuple(level.slots for level in fit.cascade.levels)
    capacities = fitted_capacities(fit.cascade, fit.lists)
    groups = PrefixGroups.of(fit.lists, room, capacities)
    candidates = splits(fit.cascade, fit.lists, groups, fit.found.shares, data)
    done = 0
    for level, of_level in enumerate(candidates):
        for source in np.flatnonzero(np.asarray(of_level.candidate)):
            if done == trials:
                return
            done += 1
            proposal = split_proposed(fit, level, int(source), of_level.change[source])
            steps, descending, cutting, judging, found = ours(proposal, data, solve, stop)
            old_steps, old_descending, old_cutting, old_judging = theirs(proposal, data, variance)
            most = max(capacities) if capacities else 0
            print(
                f"{depth:6d} {level:5d} {most:7d} {bool(found.valid)!s:>5} |"
                f" {steps:5d} {1e3 * descending / max(steps, 1):8.2f} {descending:7.2f} {cutting:6.3f}"
                f" {judging:7.4f} {descending + cutting + judging:7.2f} |"
                f" {old_steps:5d} {1e3 * old_descending / max(old_steps, 1):8.2f} {old_descending:7.2f}"
                f" {old_cutting:6.3f} {old_judging:7.4f} {old_descending + old_cutting + old_judging:7.2f}",
                flush=True,
            )


if __name__ == "__main__":
    print(
        "device:",
        jax.devices()[0],
        " float32; 3 atoms a level split to 4, d = 10, N = 2000, t = 1e-2",
    )
    jax.config.update("jax_default_matmul_precision", "highest")
    print(
        "levels level  groups valid |"
        " steps  ms/step descent    cut evidence   total |"
        " steps  ms/step descent    cut evidence   total     (left: new code, right: as it was)"
    )
    for depth in (2, 3, 4, 5, 6):
        compare(depth)
