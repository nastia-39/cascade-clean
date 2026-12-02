"""The model as classes (``clean.cascade``) against the code as it was (``clean.model``,
``clean.shift``): the same endpoints, input states, path weights and likelihood, for both
rules, in double precision.  Run: python -m pytest tests -q"""

import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402
from clean import model  # noqa: E402

from clear import jx  # noqa: E402
from clear.cascade import Cascade  # noqa: E402
from clear.geometry import Point  # noqa: E402
from clear.measure import AtomicMeasure  # noqa: E402
from clear.observation import Gaussian  # noqa: E402
from clear.rule import Affine, Translation  # noqa: E402
from scenes import DIMENSION, VARIANCE, affine_pair, drawn, translation_pair  # noqa: E402

PAIRS = pytest.mark.parametrize("pair", [affine_pair, translation_pair])
SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (1, 1)])


@PAIRS
@SIZES
def test_endpoints_and_path_weights_are_those_of_the_table(pair, sizes):
    state, cascade, geometry = pair(sizes)
    paths = state.paths.lab
    endpoints = jx.vmap(lambda path: cascade.endpoint(path).value)(paths)
    assert jnp.allclose(endpoints, geometry.e, rtol=1e-12, atol=1e-12)
    log_weights = jx.vmap(cascade.log_weight)(paths)
    on_support = jnp.isfinite(geometry.logpi)
    assert bool(jnp.all(on_support == geometry.live))
    assert bool(jnp.all(jnp.isfinite(log_weights) == on_support))
    assert jnp.allclose(log_weights[on_support], geometry.logpi[on_support], rtol=1e-12)


@SIZES
def test_states_are_the_input_states_of_every_level(sizes):
    state, cascade, geometry = affine_pair(sizes)
    states = jx.vmap(lambda path: tuple(x.value for x in cascade.states(path)))(state.paths.lab)
    assert len(states) == cascade.depth + 1
    assert not jnp.any(states[0])  # x_0 is the origin
    for level in range(cascade.depth):
        assert jnp.allclose(states[level], geometry.x[level], rtol=1e-12, atol=1e-12)
    assert jnp.allclose(states[-1], geometry.e, rtol=1e-12, atol=1e-12)


@PAIRS
@SIZES
def test_the_likelihood_is_the_sum_of_the_joint_over_paths(pair, sizes):
    state, cascade, geometry = pair(sizes)
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(1), 40))
    nll, _, _ = model.responsibilities(geometry, data, jnp.asarray(VARIANCE), None)
    joint = jx.vmap(
        lambda datum: jx.vmap(lambda path: cascade.log_joint(datum, path))(state.paths.lab)
    )
    log_density = jax.nn.logsumexp(joint(data), axis=1)
    constant = 0.5 * DIMENSION * math.log(2.0 * math.pi * VARIANCE)  # left out of ``nll``
    assert jnp.allclose(-log_density, nll + constant, rtol=1e-12)


def test_a_datum_is_a_drawn_path_seen_through_the_noise():
    _, cascade, _ = affine_pair((3, 2))
    key = jx.key(7)
    path_key, datum_key = jx.split_key(key, 2)
    path = cascade.sample_path(path_key)
    by_hand = cascade.observation.sample(datum_key, cascade.endpoint(path))
    assert jnp.array_equal(cascade.sample(key), by_hand)
    noise = by_hand - cascade.endpoint(path).value
    assert jnp.allclose(noise, math.sqrt(VARIANCE) * jx.normal(datum_key, (DIMENSION,)), rtol=1e-12)


def test_paths_are_drawn_by_weight_and_never_off_the_support():
    _, cascade, _ = translation_pair((3, 2))
    draws = 20000
    paths = jx.vmap(cascade.sample_path)(jx.split_key(jx.key(3), draws))
    for index, level in enumerate(cascade.levels):
        share = jnp.bincount(paths[:, index], length=level.slots) / draws
        assert not jnp.any(share[~level.support])
        assert jnp.allclose(share, level.weights, atol=4.0 / math.sqrt(draws))


def test_another_temperature_is_another_observation():
    _, cascade, _ = translation_pair((2, 2))
    hot = cascade.with_observation(Gaussian(4.0 * VARIANCE))
    path, datum = jnp.asarray([1, 0]), jnp.ones(DIMENSION)
    assert jnp.array_equal(hot.endpoint(path).value, cascade.endpoint(path).value)
    square = jnp.sum((datum - cascade.endpoint(path).value) ** 2)
    expected = -square / (8.0 * VARIANCE) - 0.5 * DIMENSION * math.log(8.0 * math.pi * VARIANCE)
    assert jnp.allclose(hot.observation.log_density(datum, hot.endpoint(path)), expected)


def test_the_scales_of_the_page_are_powers_of_one_half():
    atoms, weights = drawn((2, 2, 2), (DIMENSION,), seed=0)
    levels = tuple(AtomicMeasure.full(a, w) for a, w in zip(atoms, weights, strict=True))
    cascade = Cascade.geometric(levels, Translation(DIMENSION), Gaussian(VARIANCE))
    assert jnp.allclose(cascade.scales, jnp.asarray([0.5, 0.25, 0.125]))
    assert [int(level.size) for level in cascade.levels] == [2, 2, 2]


def test_affine_atoms_are_the_matrix_of_offset_and_matrix():
    atoms, _ = drawn((2,), (DIMENSION, DIMENSION + 1), seed=0)
    atom = atoms[0][1]
    assert jnp.array_equal(Affine.atom(Affine.offset(atom), Affine.matrix(atom)), atom)
    state = Point(jnp.arange(1.0, DIMENSION + 1))
    moved = Affine(DIMENSION).increment(state, atom).value
    assert jnp.allclose(moved, atom[:, 0] + atom[:, 1:] @ state.value)


def test_what_does_not_fit_is_refused():
    atoms, weights = drawn((2, 2), (DIMENSION,), seed=0)
    levels = tuple(AtomicMeasure.full(a, w) for a, w in zip(atoms, weights, strict=True))
    with pytest.raises(ValueError, match="an atom has shape"):
        Cascade.geometric(levels, Affine(DIMENSION), Gaussian(VARIANCE))
    with pytest.raises(ValueError, match="scales"):
        Cascade(levels, Translation(DIMENSION), Gaussian(VARIANCE), jnp.ones(3))
    with pytest.raises(ValueError, match="slots"):
        AtomicMeasure(atoms[0], jnp.ones(3) / 3, jnp.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="booleans"):
        AtomicMeasure(atoms[0], weights[0], jnp.ones(2))
