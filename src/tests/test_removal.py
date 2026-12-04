"""An atom taken out (``clear.moves.removal_proposed``, ``mending``), descended and judged,
against the evidence of the code as it was.  Run: python -m pytest tests -q"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from test_em import ROOM, TIGHT  # noqa: E402
from test_moves import STOP, as_it_was_judged, fitted  # noqa: E402

from clear.em import begun  # noqa: E402
from clear.moves import (  # noqa: E402
    Criteria,
    evaluated,
    least_data,
    mending,
    removal_proposed,
    tried,
)
from clear.support import lightest  # noqa: E402


def without_weight(fit, data, level, slot):
    """``fit`` with the atom of ``slot`` at no weight, the others of its level sharing it."""
    measure = fit.cascade.levels[level]
    weights = measure.weights.at[slot].set(0.0)
    cascade = fit.cascade.with_level(level, measure.with_weights(weights / jnp.sum(weights)))
    return begun(cascade, fit.lists, data)


def heaviest_by_hand(cascade, lists, datum, entry_slots, entry_listed, level):
    """The paths of one datum's list with every atom of ``level`` in place of their own, each
    once, by weight: the ``S`` heaviest."""
    paths = set()
    for path, listed in zip(np.asarray(entry_slots), np.asarray(entry_listed), strict=True):
        if listed:
            for slot in np.flatnonzero(np.asarray(cascade.levels[level].support)):
                changed = path.copy()
                changed[level] = slot
                paths.add(tuple(int(v) for v in changed))
    weight = {path: float(cascade.log_joint(datum, jnp.asarray(path))) for path in paths}
    return set(sorted(paths, key=weight.get, reverse=True)[: lists.size])


@pytest.mark.parametrize("sizes, level", [((3, 2), 0), ((2, 3), 1), ((2, 3, 2), 1)])
def test_a_removal_takes_the_atom_out_and_lists_the_heaviest_paths_through_the_rest(sizes, level):
    fit, data = fitted(sizes, sizes)
    measure = fit.cascade.levels[level]
    slot = int(lightest(measure))
    assert float(measure.weights[slot]) == float(jnp.min(measure.weights[measure.support]))
    proposal = removal_proposed(fit, data, level, slot)
    after = proposal.cascade.levels[level]
    assert proposal.slot is None and proposal.level == level
    assert int(after.size) == int(measure.size) - 1 and not bool(after.support[slot])
    assert float(jnp.sum(after.weights)) == pytest.approx(1.0)
    kept = np.asarray(after.support)
    ratio = np.asarray(after.weights)[kept] / np.asarray(measure.weights)[kept]
    assert np.allclose(ratio, ratio[0])
    for other in range(len(sizes)):
        if other != level:
            assert proposal.cascade.levels[other] is fit.cascade.levels[other]
    listed = np.asarray(proposal.lists.listed)
    slots = np.asarray(proposal.lists.slots)
    assert listed.any(axis=1).all()
    assert not (slots[..., level][listed] == slot).any()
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


@pytest.mark.parametrize(
    "sizes, truth_sizes", [((3, 2), (2, 2)), ((2, 3), (2, 2)), ((2, 2), (2, 2))]
)
def test_a_removal_is_judged_as_the_code_as_it_was_would(sizes, truth_sizes):
    fit, data = fitted(sizes, truth_sizes)
    base = evaluated(fit, data)
    assert bool(base.valid)
    before, rest_before = as_it_was_judged(fit, data)
    for level, measure in enumerate(fit.cascade.levels):
        proposal = removal_proposed(fit, data, level, lightest(measure))
        trial = tried(proposal, base, data, ROOM, TIGHT, STOP, Criteria())
        assert int(trial.fit.cascade.levels[level].size) == int(measure.size) - 1
        assert not bool(trial.merged) and not bool(trial.restores)
        assert bool(trial.judged)
        after, rest_after = as_it_was_judged(trial.fit, data)
        theirs = -(float(jnp.sum(after - before)) + float(rest_after - rest_before))
        assert float(trial.gain) == pytest.approx(theirs, rel=1e-7, abs=1e-6)
        assert bool(trial.accepted) == (theirs > 0 and not bool(trial.lost))


def test_an_atom_the_data_need_stays_and_one_they_do_not_need_goes():
    fit, data = fitted((2, 2), (2, 2))
    base = evaluated(fit, data)
    needed = tried(removal_proposed(fit, data, 0, 0), base, data, ROOM, TIGHT, STOP, Criteria())
    assert bool(needed.judged) and not bool(needed.accepted) and float(needed.gain) < 0
    fit, data = fitted((3, 2), (2, 2))
    base = evaluated(fit, data)
    slot = lightest(fit.cascade.levels[0])
    spare = tried(removal_proposed(fit, data, 0, slot), base, data, ROOM, TIGHT, STOP, Criteria())
    assert bool(spare.judged) and bool(spare.accepted) and float(spare.gain) > 0


def test_an_atom_that_lost_its_weight_is_taken_out_without_a_test():
    fit, data = fitted((3, 2), (3, 2))
    assert mending(fit, data, Criteria()) is None
    assert bool(jnp.all(least_data(fit) >= 1.0))
    broken = without_weight(fit, data, 1, 0)
    assert float(least_data(broken)[1]) == 0.0
    base = evaluated(broken, data)
    assert not bool(base.valid)
    proposal = mending(broken, data, Criteria())
    assert proposal is not None and proposal.level == 1 and proposal.slot is None
    assert not bool(proposal.cascade.levels[1].support[0])
    trial = tried(proposal, base, data, ROOM, TIGHT, STOP, Criteria())
    assert not bool(trial.judged) and bool(trial.evidence.valid)
    assert bool(trial.restores) and bool(trial.accepted)
    assert mending(trial.fit, data, Criteria()) is None


def test_a_level_keeps_its_last_atom():
    fit, data = fitted((1, 2), (1, 2))
    lone = without_weight(fit, data, 1, 0)
    proposal = mending(lone, data, Criteria())
    assert proposal is not None and proposal.level == 1
    assert int(proposal.cascade.levels[0].size) == 1
