"""The evidence on lists (``clear.evidence``) against the code as it was (``clean.evidence``).
Run: python -m pytest tests -q"""

import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402
from clean import evidence as old  # noqa: E402
from test_em import TIGHT, as_it_was, listed  # noqa: E402

from clear import jx  # noqa: E402
from clear.em import Stop, e_step, em, fitted_capacities  # noqa: E402  # noqa: E402
from clear.evidence import affine_laplace, compared, laplace, log_determinant  # noqa: E402
from clear.hessian import (  # noqa: E402
    Displacement,
    affine_hessian,
    differentiated,
    displaced,
    free_weights,
    unchanged,
    unseen,
)
from clear.lists import listed_log_likelihood  # noqa: E402
from clear.sweep import PrefixGroups  # noqa: E402
from scenes import DIMENSION, VARIANCE  # noqa: E402

SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (1, 1), (3,), (2, 1, 2)])


def stopped(sizes, count=60):
    """A cascade where EM has stopped, its lists and the data."""
    cascade, data, lists = listed(sizes, count)
    fit = em(cascade, lists, data, TIGHT, Stop(gain=1e-9, most=3000)).fit
    return fit.cascade, fit.lists, data


@SIZES
def test_the_evidence_is_that_of_the_code_as_it_was(sizes):
    cascade, lists, data = stopped(sizes)
    ours = laplace(cascade, lists, data, 7)
    per_datum, rest, valid = old.laplace(
        as_it_was(cascade, lists), data, cascade.scales, jnp.asarray(VARIANCE)
    )
    assert bool(valid) and bool(ours.valid)
    # the code as it was leaves the constant of the noise out of the part of a datum
    constant = 0.5 * DIMENSION * math.log(2.0 * math.pi * VARIANCE)
    assert jnp.allclose(-ours.objective.log_likelihood, per_datum + constant, rtol=1e-10)
    theirs = -(jnp.sum(per_datum + constant) + rest)
    assert float(ours.value) == pytest.approx(float(theirs), rel=1e-9, abs=1e-7)


@SIZES
def test_the_hessian_is_that_of_all_the_data_at_once(sizes):
    cascade, lists, data = stopped(sizes, 20)
    still, shaped = jx.ravel(unchanged(cascade))

    def whole(change):
        moved = displaced(cascade, shaped(change))
        return -jnp.sum(listed_log_likelihood(moved, lists, data)) - moved.log_prior

    direct = jax.hessian(whole)(still)
    for batch in (1, 3, 20):
        ours, used = differentiated(cascade, lists, data, batch)
        both = used[:, None] & used[None, :]
        assert jnp.allclose(jnp.where(both, ours, 0.0), direct, rtol=1e-9, atol=1e-9)
        assert jnp.array_equal(jnp.where(both, 0.0, ours), jnp.diag(1.0 * ~used))


def seen_coordinates(cascade):
    """Among the coordinates of ``Displacement``, those of ``seen_atoms``: booleans."""
    still = unchanged(cascade)
    first = jnp.zeros(still.atoms[0].shape, bool).at[:, :, 0].set(True)
    atoms = (first, *(jnp.ones(atoms.shape, bool) for atoms in still.atoms[1:]))
    weights = tuple(jnp.ones(weights.shape, bool) for weights in still.weights)
    return jx.ravel(Displacement(atoms, weights))[0]


def closed(cascade, lists, data, capacities=None):
    room = tuple(level.slots for level in cascade.levels)
    capacities = capacities or fitted_capacities(cascade, lists)
    groups = PrefixGroups.of(lists, room, capacities)
    assert bool(groups.fit)
    return affine_hessian(cascade, lists, groups, e_step(cascade, lists, data).shares, data)


@SIZES
def test_the_closed_form_is_the_hessian_differentiated(sizes):
    start, data, lists = listed(sizes, 20)
    for cascade, held in (stopped(sizes, 20)[:2], (start, lists)):  # stopped, and not
        whole, used = differentiated(cascade, held, data, 20)
        ours, ours_used = closed(cascade, held, data)
        seen = seen_coordinates(cascade)
        assert jnp.array_equal(used[seen], ours_used)
        assert jnp.allclose(ours, whole[seen][:, seen], rtol=1e-8, atol=1e-8)
        # the coordinates left out: the prior's curvature on those in use, and nothing else
        apart = jnp.where(used & ~seen, float(DIMENSION), 1.0 * ~seen)
        assert jnp.allclose(whole[~seen][:, ~seen], jnp.diag(apart[~seen]), atol=1e-9)
        assert jnp.allclose(whole[~seen][:, seen], 0.0, atol=1e-9)
        assert int(unseen(cascade)) == int(jnp.sum(used & ~seen))


@SIZES
def test_the_closed_form_gives_the_evidence_of_the_code_as_it_was(sizes):
    cascade, lists, data = stopped(sizes)
    ours, fits = affine_laplace(cascade, lists, data, fitted_capacities(cascade, lists))
    slow = laplace(cascade, lists, data, 60)
    assert bool(fits) and bool(ours.valid)
    assert float(ours.value) == pytest.approx(float(slow.value), rel=1e-10)
    per_datum, rest, _ = old.laplace(
        as_it_was(cascade, lists), data, cascade.scales, jnp.asarray(VARIANCE)
    )
    constant = 0.5 * DIMENSION * math.log(2.0 * math.pi * VARIANCE)
    theirs = -(jnp.sum(per_datum + constant) + rest)
    assert float(ours.value) == pytest.approx(float(theirs), rel=1e-9, abs=1e-7)


def test_room_for_more_groups_than_there_are_changes_nothing():
    cascade, lists, data = stopped((2, 3, 2), 20)
    tight, _ = closed(cascade, lists, data)
    roomy, _ = closed(cascade, lists, data, (40, 90))
    assert jnp.allclose(tight, roomy, rtol=1e-12, atol=1e-12)


def test_the_free_weights_are_all_of_the_support_but_its_last():
    cascade, _, _ = listed((3, 2))
    level = cascade.levels[1]
    assert int(jnp.sum(level.support)) == 2 and level.slots > 2
    assert jnp.array_equal(free_weights(level), jx.arange(level.slots) == 0)


def test_a_displacement_keeps_the_weights_a_measure():
    cascade, _, _ = listed((3, 2))
    none = unchanged(cascade)
    change = Displacement(none.atoms, tuple(0.01 + weights for weights in none.weights))
    for level, moved in zip(cascade.levels, displaced(cascade, change).levels, strict=True):
        assert jnp.allclose(jnp.sum(moved.weights), 1.0, rtol=1e-12)
        assert jnp.array_equal(moved.weights == 0.0, ~level.support)
        assert jnp.allclose(
            moved.weights - level.weights,
            jnp.where(free_weights(level), 0.01, 0.0)
            - jnp.where(level.support & ~free_weights(level), 0.01 * (level.size - 1), 0.0),
        )


def test_the_determinant_of_a_matrix_with_no_factor_does_not_exist():
    value, exists = log_determinant(jnp.diag(jnp.asarray([2.0, 3.0])))
    assert bool(exists) and float(value) == pytest.approx(math.log(6.0))
    assert not bool(log_determinant(jnp.asarray([[1.0, 2.0], [2.0, 1.0]]))[1])
    assert not bool(log_determinant(jnp.diag(jnp.asarray([2.0, -3.0])))[1])


def test_two_supports_are_compared_by_their_evidence():
    small = laplace(*stopped((2, 2)), 60)
    large = laplace(*stopped((3, 2)), 60)
    difference = float(large.value) - float(small.value)
    assert float(compared(large, small)) == pytest.approx(difference, rel=1e-9)


def test_a_weight_of_zero_makes_the_evidence_invalid():
    cascade, lists, data = stopped((3, 2))
    level = cascade.levels[1]
    emptied = cascade.with_level(1, level.with_weights(jnp.where(free_weights(level), 0.0, 1.0)))
    assert not bool(laplace(emptied, lists, data, 60).valid)
