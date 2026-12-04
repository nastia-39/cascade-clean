"""Two atoms made one (``clear.moves.merge_proposed``, ``closest``, ``mending``), descended
and judged, against the evidence of the code as it was.  Run: python -m pytest tests -q"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from test_em import ROOM, TIGHT  # noqa: E402
from test_moves import STOP, as_it_was_judged, fitted  # noqa: E402
from test_removal import heaviest_by_hand  # noqa: E402

from clear.em import begun  # noqa: E402
from clear.lists import twinned  # noqa: E402
from clear.moves import (  # noqa: E402
    Criteria,
    closest,
    evaluated,
    mending,
    merge_proposed,
    separations,
    tried,
)
from clear.support import free_slot, merged, with_atom  # noqa: E402
from scenes import VARIANCE  # noqa: E402


def doubled(fit, data, level, slot, shift=0.0):
    """``fit`` with the atom of ``slot`` as two of half its weight, ``shift`` apart in the
    first coordinate, and every listed path through it listed through both."""
    measure = fit.cascade.levels[level]
    free, half = free_slot(measure), 0.5 * measure.weights[slot]
    atom = measure.atom(slot)
    twin = atom.at[0, 0].add(shift)
    pair = with_atom(with_atom(measure, slot, atom, half), free, twin, half)
    cascade = fit.cascade.with_level(level, pair)
    return begun(cascade, twinned(fit.lists, level, slot, free), data), int(free)


def test_two_atoms_made_one_are_at_their_mean_with_their_weight():
    fit, _ = fitted((3, 2), (3, 2))
    level = fit.cascade.levels[0]
    one = merged(level, 0, 2)
    weights, atoms = level.weights, level.atoms
    assert bool(one.support[0]) and not bool(one.support[2]) and int(one.size) == 2
    assert float(one.weights[0]) == pytest.approx(float(weights[0] + weights[2]))
    assert float(one.weights[2]) == 0.0 and float(jnp.sum(one.weights)) == pytest.approx(1.0)
    mean = (weights[0] * atoms[0] + weights[2] * atoms[2]) / (weights[0] + weights[2])
    assert jnp.allclose(one.atoms[0], mean, rtol=1e-12)
    assert jnp.array_equal(one.atoms[1], atoms[1]) and not bool(jnp.any(one.atoms[2]))
    before = jnp.einsum("k,kij->ij", weights, atoms)
    assert jnp.allclose(jnp.einsum("k,kij->ij", one.weights, one.atoms), before, rtol=1e-12)


@pytest.mark.parametrize("sizes, level", [((3, 2), 0), ((2, 3), 1), ((2, 3, 2), 1)])
def test_the_closest_pair_is_made_one_and_the_lists_hold_the_heaviest_paths(sizes, level):
    fit, data = fitted(sizes, sizes)
    pair, least = closest(fit, level)
    apart = np.asarray(separations(fit.cascade, fit.lists, fit.found.shares, level))
    kept, gone = int(pair[0]), int(pair[1])
    assert kept < gone and float(least) == apart.min() == apart[kept, gone]
    proposal = merge_proposed(fit, data, level, kept, gone)
    after = proposal.cascade.levels[level]
    assert proposal.slot is None and int(after.size) == sizes[level] - 1
    assert bool(after.support[kept]) and not bool(after.support[gone])
    listed, slots = np.asarray(proposal.lists.listed), np.asarray(proposal.lists.slots)
    assert listed.any(axis=1).all()
    assert not (slots[..., level][listed] == gone).any()
    for datum in range(0, data.shape[0], 9):
        ours = {tuple(int(v) for v in path) for path in slots[datum][listed[datum]]}
        assert len(ours) == int(listed[datum].sum())
        by_hand = heaviest_by_hand(
            proposal.cascade,
            proposal.lists,
            data[datum],
            fit.lists.slots[datum],
            fit.lists.listed[datum],
            level,
        )
        assert ours == by_hand


@pytest.mark.parametrize("sizes, truth_sizes", [((3, 2), (2, 2)), ((2, 3), (2, 2))])
def test_a_merge_is_judged_as_the_code_as_it_was_would(sizes, truth_sizes):
    fit, data = fitted(sizes, truth_sizes)
    base = evaluated(fit, data)
    before, rest_before = as_it_was_judged(fit, data)
    verdicts = []
    for level in range(len(sizes)):
        pair, _ = closest(fit, level)
        proposal = merge_proposed(fit, data, level, pair[0], pair[1])
        trial = tried(proposal, base, data, ROOM, TIGHT, STOP, Criteria())
        assert int(trial.fit.cascade.levels[level].size) == sizes[level] - 1
        assert bool(trial.judged) and not bool(trial.merged) and not bool(trial.restores)
        after, rest_after = as_it_was_judged(trial.fit, data)
        theirs = -(float(jnp.sum(after - before)) + float(rest_after - rest_before))
        assert float(trial.gain) == pytest.approx(theirs, rel=1e-7, abs=1e-6)
        assert bool(trial.accepted) == (theirs > 0 and not bool(trial.lost))
        verdicts.append(bool(trial.accepted))
    assert verdicts == ([True, False] if sizes == (3, 2) else [False, False])


def test_a_pair_that_has_merged_is_made_one_without_a_test():
    fit, data = fitted((2, 2), (2, 2))
    assert mending(fit, data, Criteria()) is None
    near, free = doubled(fit, data, 1, 0, shift=1e-9)
    pair, apart = closest(near, 1)
    assert [int(v) for v in pair] == [0, free] and float(apart) < Criteria().merged * VARIANCE
    proposal = mending(near, data, Criteria())
    assert proposal is not None and proposal.level == 1 and proposal.slot is None
    after = proposal.cascade.levels[1]
    assert int(after.size) == 2 and not bool(after.support[free])
    assert jnp.allclose(after.atoms[0], fit.cascade.levels[1].atoms[0], atol=1e-9)
    assert float(after.weights[0]) == pytest.approx(float(fit.cascade.levels[1].weights[0]))
    trial = tried(proposal, evaluated(near, data), data, ROOM, TIGHT, STOP, Criteria())
    assert bool(trial.evidence.valid) and bool(trial.accepted)
    assert mending(trial.fit, data, Criteria()) is None


def test_a_pair_that_is_apart_is_left_alone_and_a_lost_atom_goes_first():
    fit, data = fitted((2, 2), (2, 2))
    apart, _ = doubled(fit, data, 1, 0, shift=0.5)
    assert mending(apart, data, Criteria()) is None
    near, free = doubled(fit, data, 0, 0, shift=1e-9)
    level = near.cascade.levels[0]
    weights = level.weights.at[1].set(0.0)
    lost = begun(near.cascade.with_level(0, level.with_weights(weights)), near.lists, data)
    proposal = mending(lost, data, Criteria())
    assert proposal is not None and not bool(proposal.cascade.levels[0].support[1])
    assert bool(proposal.cascade.levels[0].support[free])
