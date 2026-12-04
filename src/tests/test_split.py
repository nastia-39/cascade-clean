"""Split candidates on lists (``clear.split``) and the split of a level (``clear.support``)
against the code as it was (``clean.moves``).  Run: python -m pytest tests -q"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from clean import lists as old_lists  # noqa: E402
from clean import moves  # noqa: E402
from test_em import as_it_was, listed  # noqa: E402

from clear.em import e_step, fitted_capacities  # noqa: E402
from clear.lists import cut, listed_log_likelihood, twinned  # noqa: E402
from clear.observation import Gaussian  # noqa: E402
from clear.split import splits  # noqa: E402
from clear.support import free_slot, has_room, split, without_atom  # noqa: E402
from clear.sweep import PrefixGroups  # noqa: E402

SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (1, 1), (3,), (2, 1, 2)])
TEMPERATURES = (0.05, 0.004)


def candidates(sizes, variance):
    cascade, data, lists = listed(sizes, 40)
    cascade = cascade.with_observation(Gaussian(variance))
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, fitted_capacities(cascade, lists))
    shares = e_step(cascade, lists, data).shares
    return cascade, lists, data, splits(cascade, lists, groups, shares, data)


@SIZES
def test_the_split_candidates_are_those_of_the_code_as_it_was(sizes):
    found = 0
    for variance in TEMPERATURES:
        cascade, lists, data, ours = candidates(sizes, variance)
        theirs = moves.splits(
            as_it_was(cascade, lists), data, cascade.scales, jnp.asarray(variance)
        )
        for index, level in enumerate(cascade.levels):
            mine, old = ours[index], theirs[index]
            on = np.asarray(level.support)
            scale = float(max(1.0, jnp.max(jnp.abs(old.mu[on]))))
            assert jnp.allclose(mine.eigenvalue[on], old.mu[on], rtol=1e-8, atol=1e-9 * scale)
            assert jnp.array_equal(mine.candidate, old.excess > 0)
            chosen = np.asarray(mine.candidate)
            found += int(chosen.sum())
            assert jnp.allclose(mine.size[chosen], old.a[chosen], rtol=1e-6)
            assert bool(jnp.all(jnp.isinf(mine.gain[~chosen])))
            for slot in np.flatnonzero(chosen):
                agreement = jnp.sum(mine.direction[slot] * old.v[slot])
                assert abs(float(agreement)) == pytest.approx(1.0, abs=1e-6)
                assert float(jnp.sum(mine.direction[slot] ** 2)) == pytest.approx(1.0)
    assert found or sizes == (1, 1)


@SIZES
def test_the_gain_of_a_split_is_the_change_of_the_objective_there(sizes):
    """``ΔF_t^split`` against ``F_t`` at the split, on the lists with the twins, less ``F_t``."""
    cascade, lists, data, ours = candidates(sizes, 0.004)
    base = jnp.sum(listed_log_likelihood(cascade, lists, data)) + cascade.log_prior
    for index, level in enumerate(cascade.levels):
        for source in np.flatnonzero(np.asarray(ours[index].candidate)):
            slot = int(free_slot(level))
            halves = split(level, int(source), slot, ours[index].change[source])
            new = cascade.with_level(index, halves)
            both = twinned(lists, index, int(source), slot)
            there = jnp.sum(listed_log_likelihood(new, both, data)) + new.log_prior
            assert float(ours[index].gain[source]) == pytest.approx(float(base - there), rel=1e-9)


def test_twins_double_the_listed_paths_through_the_atom():
    cascade, lists, data, _ = candidates((2, 3, 2), 0.05)
    slot = int(free_slot(cascade.levels[1]))
    both = twinned(lists, 1, 0, slot)
    theirs = np.asarray(old_lists.twinned(as_it_was(cascade, lists), 1, 0, slot).paths.chains)
    there = (theirs >= 0).all(axis=-1)  # the code as it was marks an entry that holds no path
    assert np.array_equal(np.asarray(both.listed), there)
    assert np.array_equal(np.asarray(both.slots)[there], theirs[there])
    assert both.size == 2 * lists.size
    back = cut(cascade, both, data, lists.size)
    assert back.size == lists.size
    assert jnp.allclose(
        listed_log_likelihood(cascade, back, data), listed_log_likelihood(cascade, lists, data)
    )


def test_some_atom_is_a_candidate_at_a_low_temperature():
    _, _, _, ours = candidates((2, 3, 2), 0.004)
    assert any(bool(jnp.any(level.candidate)) for level in ours)


def test_a_split_keeps_the_weight_and_the_mean_of_the_atom():
    cascade, lists, _, ours = candidates((2, 3, 2), 0.004)
    level = cascade.levels[1]
    assert bool(has_room(level))
    slot = int(free_slot(level))
    assert not bool(level.support[slot])
    change = ours[1].change[0]
    new = split(level, 0, slot, change)
    old = moves.with_split(as_it_was(cascade, lists), 1, 0, slot, np.asarray(ours[1].direction[0]),
                           float(ours[1].size[0]))  # fmt: skip
    assert jnp.allclose(new.atoms, old.theta[1], rtol=1e-12)
    assert jnp.allclose(new.weights, old.w[1], rtol=1e-12)
    assert jnp.array_equal(new.support, old.on[1])
    assert jnp.allclose(jnp.sum(new.weights), 1.0)
    assert jnp.allclose(0.5 * (new.atoms[0] + new.atoms[slot]), level.atoms[0])


def test_an_atom_taken_out_leaves_its_slot_free():
    cascade, _, _, _ = candidates((3, 2), 0.05)
    level = cascade.levels[0]
    fewer = without_atom(level, 1)
    assert int(free_slot(fewer)) == 1 and not bool(fewer.support[1])
    assert float(fewer.weights[1]) == 0.0 and bool(jnp.all(fewer.atoms[1] == 0.0))
    assert jnp.array_equal(fewer.atoms[0], level.atoms[0])
