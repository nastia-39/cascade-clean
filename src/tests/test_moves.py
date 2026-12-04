"""One birth by a split, descended and judged (``clear.moves``), against the evidence of the
code as it was.  Run: python -m pytest tests -q"""

import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from clean import evidence as old  # noqa: E402
from test_em import ROOM, TIGHT, as_it_was  # noqa: E402

from clear import jx  # noqa: E402
from clear.em import Stop, em, fitted_capacities  # noqa: E402
from clear.lists import PathLists, updated  # noqa: E402
from clear.moves import Criteria, evaluated, separations, split_proposed, tried  # noqa: E402
from clear.split import splits  # noqa: E402
from clear.sweep import PrefixGroups  # noqa: E402
from scenes import VARIANCE, affine_pair  # noqa: E402

STOP = Stop(gain=1e-7, most=3000)


def fitted(sizes, truth_sizes, count=80):
    """EM stopped on a cascade of ``sizes``, for data drawn from one of ``truth_sizes``."""
    _, cascade, _ = affine_pair(sizes)
    _, truth, _ = affine_pair(truth_sizes, seed=1)
    data = jx.vmap(truth.sample)(jx.split_key(jx.key(1), count))
    lists = updated(cascade, PathLists.single(cascade.levels, count, ROOM), data)
    return em(cascade, lists, data, TIGHT, STOP).fit, data


def candidates(fit, data):
    room = tuple(level.slots for level in fit.cascade.levels)
    groups = PrefixGroups.of(fit.lists, room, fitted_capacities(fit.cascade, fit.lists))
    return splits(fit.cascade, fit.lists, groups, fit.found.shares, data)


def as_it_was_judged(fit, data):
    """``−log Z`` of the code as it was at a fit: the part of the data, and the rest."""
    per_datum, rest, valid = old.laplace(
        as_it_was(fit.cascade, fit.lists), data, fit.cascade.scales, jnp.asarray(VARIANCE)
    )
    assert bool(valid)
    return per_datum, rest


def trials(sizes, truth_sizes):
    fit, data = fitted(sizes, truth_sizes)
    base = evaluated(fit, data)
    out = []
    for level, found in enumerate(candidates(fit, data)):
        for source in np.flatnonzero(np.asarray(found.candidate)):
            proposal = split_proposed(fit, level, int(source), found.change[source])
            out.append((proposal, tried(proposal, base, data, ROOM, TIGHT, STOP, Criteria())))
    return fit, data, base, out


@pytest.mark.parametrize(
    "sizes, truth_sizes", [((2, 2), (3, 3)), ((1, 2), (3, 2)), ((2, 1, 2), (2, 2, 2))]
)
def test_a_split_is_judged_as_the_code_as_it_was_would(sizes, truth_sizes):
    fit, data, base, tries = trials(sizes, truth_sizes)
    assert tries
    before, rest_before = as_it_was_judged(fit, data)
    for proposal, trial in tries:
        level = proposal.level
        assert int(trial.fit.cascade.levels[level].size) == int(fit.cascade.levels[level].size) + 1
        assert trial.fit.lists.size == ROOM
        assert 0 < int(trial.steps) <= 2 * 3000
        assert bool(trial.judged) == bool(trial.evidence.valid)
        if not bool(trial.judged):
            assert not bool(trial.accepted)
            continue
        after, rest_after = as_it_was_judged(trial.fit, data)
        theirs = -(float(jnp.sum(after - before)) + float(rest_after - rest_before))
        assert float(trial.gain) == pytest.approx(theirs, rel=1e-7, abs=1e-6)
        judged = bool(trial.accepted)
        assert judged == (theirs > 0 and not bool(trial.lost) and not bool(trial.merged))


def test_a_split_the_data_ask_for_is_accepted_and_one_they_do_not_is_refused():
    verdicts = []
    for sizes, truth_sizes in [((2, 2), (3, 3)), ((1, 2), (3, 2)), ((3, 2), (3, 2))]:
        _, _, _, tries = trials(sizes, truth_sizes)
        verdicts += [(sizes, bool(trial.accepted), float(trial.gain)) for _, trial in tries]
    assert any(accepted for _, accepted, _ in verdicts)
    assert any(not accepted for _, accepted, _ in verdicts)


def test_the_separations_are_zero_between_equal_atoms_only():
    fit, _ = fitted((3, 2), (3, 2))
    apart = separations(fit.cascade, fit.lists, fit.found.shares, 0)
    on = np.asarray(fit.cascade.levels[0].support)
    assert bool(jnp.all(jnp.isinf(jnp.diagonal(apart))))
    assert bool(jnp.all(apart[on][:, on][~np.eye(3, dtype=bool)] > 0))
    assert jnp.allclose(apart, apart.T)
    level = fit.cascade.levels[0]
    same = fit.cascade.with_level(0, level.with_atoms(level.atoms.at[1].set(level.atoms[0])))
    assert float(separations(same, fit.lists, fit.found.shares, 0)[0, 1]) == pytest.approx(0.0)
    assert math.isinf(float(apart[0, 3]))
