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
    e_step,
    em_step,
    fitted_capacities,
    level_weights,
    m_step,
    objective,
)
from clear.lists import PathLists, updated  # noqa: E402
from clear.sweep import PrefixGroups  # noqa: E402
from scenes import VARIANCE, affine_pair  # noqa: E402

SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (3, 3, 3), (1, 1), (3,)])
ROOM = 4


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
    step = jax.jit(em_step, static_argnums=(3, 4, 5))
    capacities = fitted_capacities(cascade, lists)
    values = []
    for _ in range(6):
        taken = step(cascade, lists, data, capacities, 1e-13, 2000)
        if not bool(taken.fits):
            capacities = fitted_capacities(cascade, lists)
            taken = step(cascade, lists, data, capacities, 1e-13, 2000)
        assert bool(taken.fits)
        values.append(float(objective(cascade, taken.found)))
        after = e_step(taken.cascade, lists, data)  # on the lists the step was taken on
        assert float(objective(taken.cascade, after)) >= values[-1] - 1e-9
        cascade, lists = taken.cascade, taken.lists
    assert all(later >= earlier - 1e-9 for earlier, later in zip(values, values[1:], strict=False))
    assert values[-1] > values[0] + 1e-3


def test_too_little_room_for_the_groups_is_reported():
    cascade, data, lists = listed((3, 3, 3))
    assert not bool(em_step(cascade, lists, data, (1, 1), 1e-13, 2000).fits)
    capacities = fitted_capacities(cascade, lists)
    assert all(size & (size - 1) == 0 for size in capacities)
    assert bool(em_step(cascade, lists, data, capacities, 1e-13, 2000).fits)
