"""The EM step on lists (``clear.em``) against the code as it was (``clean.descent``) and
against what an EM step must do.  Run: python -m pytest tests -q"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from clean import descent, model  # noqa: E402
from clean import lists as old_lists  # noqa: E402

from clear import jx  # noqa: E402
from clear.em import (  # noqa: E402
    Run,
    Solve,
    Stop,
    begun,
    climbed,
    e_step,
    em,
    fitted_capacities,
    gain,
    level_weights,
    m_step,
    objective,
    stepped,
)
from clear.lists import PathLists, updated  # noqa: E402
from clear.sweep import PrefixGroups  # noqa: E402
from scenes import VARIANCE, affine_pair  # noqa: E402

SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (3, 3, 3), (1, 1), (3,)])
ROOM = 4
TIGHT = Solve(1e-13, 2000)


def listed(sizes, count=30):
    """A cascade, data drawn from another, and the lists of the data's heaviest paths."""
    _, cascade, _ = affine_pair(sizes)
    _, truth, _ = affine_pair(sizes, seed=1)
    data = jx.vmap(truth.sample)(jx.split_key(jx.key(1), count))
    return cascade, data, updated(cascade, PathLists.single(cascade.levels, count, ROOM), data)


def as_it_was(cascade, lists):
    """The state of the code as it was, on the same lists."""
    chains = np.where(np.asarray(lists.listed)[:, :, None], np.asarray(lists.slots), -1)
    state = model.State(
        tuple(level.atoms for level in cascade.levels),
        tuple(level.weights for level in cascade.levels),
        tuple(level.support for level in cascade.levels),
        None,
    )
    return old_lists.with_chains(state, chains)


@SIZES
def test_the_shares_of_a_list_sum_to_one_and_are_on_its_paths(sizes):
    cascade, data, lists = listed(sizes)
    found = e_step(cascade, lists, data)
    assert jnp.allclose(jnp.sum(found.shares, axis=1), 1.0, rtol=1e-12)
    assert bool(jnp.all(jnp.where(lists.listed, True, found.shares == 0.0)))
    assert bool(jnp.all(jnp.isfinite(found.log_likelihood)))


@SIZES
def test_the_e_step_is_that_of_the_code_as_it_was(sizes):
    cascade, data, lists = listed(sizes)
    moments = descent.moments(
        as_it_was(cascade, lists), data, cascade.scales, jnp.asarray(VARIANCE)
    )
    ours = e_step(cascade, lists, data).log_likelihood
    constant = 0.5 * data.shape[1] * jnp.log(2.0 * jnp.pi * VARIANCE)
    assert jnp.allclose(-ours - constant, moments.nll, rtol=1e-10, atol=1e-10)


@SIZES
def test_the_weights_are_a_measure_on_the_support(sizes):
    cascade, data, lists = listed(sizes)
    weights = level_weights(cascade, lists, e_step(cascade, lists, data).shares)
    for level, weight in zip(cascade.levels, weights, strict=True):
        assert jnp.allclose(jnp.sum(weight), 1.0, rtol=1e-12)
        assert bool(jnp.all(jnp.where(level.support, weight >= 0.0, weight == 0.0)))


@SIZES
def test_the_m_step_is_the_step_of_the_code_as_it_was(sizes):
    cascade, data, lists = listed(sizes)
    state, temperature = as_it_was(cascade, lists), jnp.asarray(VARIANCE)
    moments = descent.moments(state, data, cascade.scales, temperature)
    theirs, _ = descent.step(state, moments, cascade.scales, temperature)
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, fitted_capacities(cascade, lists))
    shares = e_step(cascade, lists, data).shares
    ours, _ = m_step(cascade, lists, groups, shares, data, 1e-13, 2000)
    for index, level in enumerate(ours.levels):
        assert jnp.allclose(level.weights, theirs.w[index], rtol=1e-10, atol=1e-12)
        assert jnp.allclose(level.atoms, theirs.theta[index], rtol=1e-7, atol=1e-9)


@SIZES
def test_steps_do_not_lower_the_objective(sizes):
    cascade, data, lists = listed(sizes)
    fit, values = begun(cascade, lists, data), []
    for _ in range(6):
        new, fits, _ = stepped(fit, data, fitted_capacities(fit.cascade, fit.lists), TIGHT)
        assert bool(fits)
        before = e_step(new.cascade, fit.lists, data)  # on the lists the step was taken on
        between = objective(new.cascade, before)
        assert float(gain(between, fit.objective)) >= -1e-9
        assert float(gain(new.objective, between)) >= -1e-9
        values.append(float(gain(new.objective, fit.objective)))
        fit = new
    assert sum(values) > 1e-3


def test_a_step_with_too_little_room_for_the_groups_is_not_taken():
    cascade, data, lists = listed((3, 3, 3))
    start = Run.at(begun(cascade, lists, data))
    run = climbed(start, data, (1, 1), TIGHT, Stop())
    assert not bool(run.fits) and int(run.steps) == 0
    for ours, theirs in zip(run.fit.cascade.atoms, cascade.atoms, strict=True):
        assert jnp.array_equal(ours, theirs)


@SIZES
def test_the_loop_takes_the_steps_one_by_one_would(sizes):
    cascade, data, lists = listed(sizes)
    capacities = (64,) * (cascade.depth - 1)
    run = climbed(Run.at(begun(cascade, lists, data)), data, capacities, TIGHT, Stop(most=3))
    fit = begun(cascade, lists, data)
    for _ in range(3):
        fit, _, _ = stepped(fit, data, capacities, TIGHT)
    assert int(run.steps) == 3 and bool(run.fits)
    assert jnp.array_equal(run.fit.lists.slots, fit.lists.slots)
    for ours, theirs in zip(run.fit.cascade.atoms, fit.cascade.atoms, strict=True):
        assert jnp.allclose(ours, theirs, rtol=1e-9, atol=1e-11)


@SIZES
def test_em_stops_when_a_step_gains_too_little(sizes):
    cascade, data, lists = listed(sizes)
    stop = Stop(gain=1e-4, most=2000)
    run = em(cascade, lists, data, TIGHT, stop)
    assert bool(run.fits) and 0 < int(run.steps) < 2000
    assert -1e-9 <= float(run.gain) <= 1e-4
    assert float(gain(run.fit.objective, begun(cascade, lists, data).objective)) > 0.0
    further, _, _ = stepped(run.fit, data, fitted_capacities(run.fit.cascade, run.fit.lists), TIGHT)
    assert abs(float(gain(further.objective, run.fit.objective))) <= 1e-4


def test_em_stops_at_the_most_steps():
    cascade, data, lists = listed((3, 3, 3))
    run = em(cascade, lists, data, TIGHT, Stop(gain=0.0, most=4))
    assert int(run.steps) == 4
