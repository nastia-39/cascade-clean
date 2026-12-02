"""The metrics (``clear.metric``, ``clear.information``): what defines a gradient, and that
one step of length one along it is the update of the descent in the code as it was
(``clean.descent``, ``clean.shift``; ALGORITHM.md §3).  Run: python -m pytest tests -q"""

import functools
import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402
from clean import descent, shift  # noqa: E402

from clear import jx  # noqa: E402
from clear.geometry import Cotangent, Point, Tangent  # noqa: E402
from clear.information import (  # noqa: E402
    FisherRao,
    frozen_differential,
    joint_information,
    level_information,
    translation_information,
)
from clear.metric import Flat, Metric, differential, directional, moved, pair, solved_sharp  # noqa: E402
from clear.observation import Gaussian, Observation  # noqa: E402
from clear.paths import PathTable  # noqa: E402
from scenes import DIMENSION, VARIANCE, affine_pair, translation_pair  # noqa: E402

SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (1, 1)])
TEMPERATURE = jnp.asarray(VARIANCE)


def frozen(cascade, paths, count=40):
    """Data drawn from the cascade and, with the responsibilities ``r_{n,κ}`` frozen at it,
    ``N_κ = Σ_n r_{n,κ}`` and ``Σ_n r_{n,κ} y_n`` per path."""
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(1), count))
    joint = jx.vmap(lambda datum: jx.vmap(lambda path: cascade.log_joint(datum, path))(paths))
    responsibilities = jax.nn.softmax(joint(data), axis=1)
    return data, jnp.sum(responsibilities, axis=0), responsibilities.T @ data


def frozen_objective(metric, masses, sums):
    """``Q(θ) = Σ_n Σ_κ r_{n,κ} log k_t(y_n − e_κ(θ)) − (d/2) ‖θ‖²`` up to a constant: what the
    position step of §3 maximizes."""

    def value(atoms):
        endpoints = metric.endpoints.at(atoms)
        square = jnp.sum(masses * jnp.sum(endpoints * endpoints, axis=1))
        fit = -(square - 2.0 * jnp.sum(endpoints * sums)) / (2.0 * VARIANCE)
        return fit - 0.5 * metric.precision * jx.tree_vdot(atoms, atoms)

    return value


def random_like(tree, seed):
    flat, restore = jx.ravel(tree)
    return restore(jx.normal(jx.key(seed), flat.shape, flat.dtype))


# ------------------------------------------------------------------------- what a metric is
def test_in_the_flat_metric_the_partials_are_the_gradient():
    x = Point((jnp.arange(3.0), jnp.ones((2, 2))))
    value, xi = differential(lambda p: jnp.sum(p[0] ** 2) * jnp.sum(p[1]), x)
    assert float(value) == 20.0
    gradient = Flat().sharp(x, xi)
    assert jnp.array_equal(gradient.value[0], xi.value[0])
    assert jnp.array_equal(Flat().flat(x, gradient).value[1], xi.value[1])
    assert jnp.array_equal(moved(x, gradient).value[0], x.value[0] + xi.value[0])


def test_a_scaled_metric_scales_lengths_and_shrinks_gradients():
    x, u = Point(jnp.arange(3.0)), Tangent(jnp.asarray([1.0, -2.0, 0.5]))
    metric = 4.0 * Flat()
    assert float(metric.norm2(x, u)) == pytest.approx(4.0 * float(Flat().norm2(x, u)))
    assert jnp.allclose(metric.sharp(x, Cotangent(u.value)).value, u.value / 4.0)
    assert jnp.allclose(metric.sharp(x, metric.flat(x, u)).value, u.value)
    by_autodiff = Metric.flat(metric, x, u)  # the rule every metric inherits
    assert jnp.allclose(by_autodiff.value, metric.flat(x, u).value)


def test_the_information_of_gaussian_noise_is_the_curvature_of_its_log_density():
    observation = Gaussian(VARIANCE)
    endpoint, datum = jnp.arange(1.0, 4.0), jnp.asarray([0.3, -1.0, 2.0])
    hessian = jax.hessian(lambda e: observation.log_density(datum, Point(e)))(endpoint)
    u, v = Tangent(jnp.asarray([1.0, 2.0, -1.0])), Tangent(jnp.asarray([0.5, 0.0, 3.0]))
    seen = observation.information().inner(Point(endpoint), u, v)
    assert float(seen) == pytest.approx(float(-u.value @ hessian @ v.value))


@SIZES
def test_the_fisher_gradient_is_defined_by_the_directional_derivative(sizes):
    state, cascade, _ = affine_pair(sizes)
    paths = PathTable.through(cascade.levels).slots
    _, masses, sums = frozen(cascade, paths)
    level = cascade.depth - 1
    metric = level_information(cascade, level, paths, masses)
    objective = frozen_objective(metric, masses, sums)
    x = Point(cascade.levels[level].atoms)
    _, gradient = metric.gradient(objective, x)
    v = Tangent(random_like(x.value, seed=2))
    assert float(metric.inner(x, gradient, v)) == pytest.approx(
        float(directional(objective, x, v)), rel=1e-9
    )
    assert jnp.allclose(metric.sharp(x, metric.flat(x, v)).value, v.value, atol=1e-9)
    assert float(pair(metric.flat(x, v), gradient)) == pytest.approx(
        float(metric.inner(x, v, gradient)), rel=1e-9
    )


@SIZES
def test_the_fisher_metric_is_the_curvature_of_the_frozen_objective(sizes):
    """Where the endpoints are affine in the atoms that move: one level of the affine rule."""
    state, cascade, _ = affine_pair(sizes)
    paths = PathTable.through(cascade.levels).slots
    _, masses, sums = frozen(cascade, paths)
    for level in range(cascade.depth):
        metric = level_information(cascade, level, paths, masses)
        objective = frozen_objective(metric, masses, sums)
        x = Point(cascade.levels[level].atoms)
        u, v = random_like(x.value, seed=3), random_like(x.value, seed=4)
        curved = jax.jvp(jax.grad(objective), (x.value,), (u,))[1]
        assert float(metric.inner(x, Tangent(u), Tangent(v))) == pytest.approx(
            float(-jnp.sum(curved * v)), rel=1e-9
        )


# ----------------------------------------------------------------- the steps of the descent
@SIZES
def test_a_fisher_rao_step_is_the_weight_update(sizes):
    state, cascade, _ = affine_pair(sizes)
    paths = PathTable.through(cascade.levels).slots
    data, _, _ = frozen(cascade, paths)
    updated = descent.weights(state, descent.moments(state, data, cascade.scales, TEMPERATURE))
    metric = FisherRao()
    for index, level in enumerate(cascade.levels):

        def likelihood(weights, index=index, level=level):
            """The mean log-likelihood as a function of one level's weights."""
            reweighted = cascade.with_level(index, level.with_weights(weights))
            joint = jx.vmap(
                lambda datum, reweighted=reweighted: jx.vmap(
                    lambda path: reweighted.log_joint(datum, path)
                )(paths)
            )
            return jnp.mean(jax.nn.logsumexp(joint(data), axis=1))

        x = Point(level.weights)
        _, gradient = metric.gradient(likelihood, x)
        assert jnp.allclose(moved(x, gradient).value, updated.w[index], rtol=1e-10, atol=1e-14)
        tangent = jnp.where(level.support, random_like(x.value, seed=5), 0.0)
        tangent = Tangent(jnp.where(level.support, tangent - jnp.sum(tangent) / level.size, 0.0))
        assert float(metric.inner(x, gradient, tangent)) == pytest.approx(
            float(directional(likelihood, x, tangent)), rel=1e-9, abs=1e-12
        )
        assert jnp.allclose(
            solved_sharp(metric, x, metric.flat(x, tangent)).value, tangent.value, atol=1e-9
        )


@SIZES
def test_fisher_steps_level_by_level_are_the_affine_position_update(sizes):
    state, cascade, _ = affine_pair(sizes)
    paths = PathTable.through(cascade.levels).slots
    data, masses, sums = frozen(cascade, paths)
    moments = descent.moments(state, data, cascade.scales, TEMPERATURE)
    updated, _ = descent.positions(state, moments, cascade.scales, TEMPERATURE)

    def stepped(current, level):
        metric = level_information(current, level, paths, masses)
        x = Point(current.levels[level].atoms)
        _, gradient = metric.gradient(frozen_objective(metric, masses, sums), x)
        return current.with_level(level, current.levels[level].with_atoms(moved(x, gradient).value))

    result = functools.reduce(stepped, range(cascade.depth), cascade)
    for level in range(cascade.depth):
        assert jnp.allclose(result.atoms[level], updated.theta[level], rtol=1e-7, atol=1e-9)
    assert not jnp.allclose(result.atoms[-1], cascade.atoms[-1], atol=1e-4)  # it moved


@SIZES
def test_one_joint_fisher_step_is_the_translation_position_update(sizes):
    state, cascade, _ = translation_pair(sizes)
    paths = PathTable.through(cascade.levels).slots
    data, masses, sums = frozen(cascade, paths)
    moments = shift.moments(state, data, cascade.scales, TEMPERATURE)
    dimension = jnp.asarray(float(DIMENSION))
    updated, _ = shift.positions(state, moments, cascade.scales, TEMPERATURE, dimension)
    metric = joint_information(cascade, paths, masses)
    x = Point(cascade.atoms)
    _, gradient = metric.gradient(frozen_objective(metric, masses, sums), x)
    result = moved(x, gradient).value
    for level in range(cascade.depth):
        assert jnp.allclose(result[level], updated.theta[level][:, :, 0], rtol=1e-7, atol=1e-9)
    assert not jnp.allclose(result[-1], cascade.atoms[-1], atol=1e-4 / math.sqrt(DIMENSION))


@SIZES
def test_the_closed_form_of_the_translation_rule_is_the_fisher_metric(sizes):
    state, cascade, _ = translation_pair(sizes)
    paths = PathTable.through(cascade.levels).slots
    data, masses, sums = frozen(cascade, paths)
    closed = translation_information(cascade, paths, masses)
    reference = joint_information(cascade, paths, masses)
    x = Point(cascade.atoms)
    u, v = Tangent(random_like(x.value, seed=6)), Tangent(random_like(x.value, seed=7))
    assert float(closed.inner(x, u, v)) == pytest.approx(float(reference.inner(x, u, v)), rel=1e-10)
    # the endpoints and their derivative, written out, are those of the cascade by autodiff
    assert jnp.allclose(closed.endpoints.at(x.value), reference.endpoints.at(x.value), atol=1e-13)
    pushed = closed.endpoints.push(x, u)
    assert jnp.allclose(pushed.value, reference.endpoints.push(x, u).value, atol=1e-13)
    covector = Cotangent(jx.normal(jx.key(8), pushed.value.shape))
    for level in range(cascade.depth):
        pulled = closed.endpoints.pull(x, covector).value[level]
        assert jnp.allclose(pulled, reference.endpoints.pull(x, covector).value[level], atol=1e-13)
    for level in range(cascade.depth):
        lowered = closed.flat(x, u).value[level]
        assert jnp.allclose(lowered, reference.flat(x, u).value[level], rtol=1e-9, atol=1e-11)
        raised = closed.sharp(x, Cotangent(u.value)).value[level]
        solved = reference.sharp(x, Cotangent(u.value)).value[level]
        assert jnp.allclose(raised, solved, rtol=1e-7, atol=1e-10)
    moments = shift.moments(state, data, cascade.scales, TEMPERATURE)
    dimension = jnp.asarray(float(DIMENSION))
    updated, _ = shift.positions(state, moments, cascade.scales, TEMPERATURE, dimension)
    _, gradient = closed.gradient(frozen_objective(closed, masses, sums), x)
    # the same step with no autodiff: the score of the data on each path, pulled back
    residuals = sums - masses[:, None] * closed.endpoints.at(x.value)
    score = Cotangent(residuals / VARIANCE)
    differential_of_q = frozen_differential(closed, x, score)
    by_autodiff = differential(frozen_objective(closed, masses, sums), x)[1]
    for level in range(cascade.depth):
        stepped = moved(x, gradient).value[level]
        assert jnp.allclose(stepped, updated.theta[level][:, :, 0], rtol=1e-9, atol=1e-11)
        written = differential_of_q.value[level]
        assert jnp.allclose(written, by_autodiff.value[level], rtol=1e-10, atol=1e-10)
        direct = moved(x, closed.sharp(x, differential_of_q)).value[level]
        assert jnp.allclose(direct, updated.theta[level][:, :, 0], rtol=1e-9, atol=1e-11)


def test_the_score_of_gaussian_noise_is_the_differential_of_its_log_density():
    observation = Gaussian(VARIANCE)
    endpoint, datum = Point(jnp.arange(1.0, 4.0)), jnp.asarray([0.3, -1.0, 2.0])
    written = observation.score(datum, endpoint)
    by_autodiff = Observation.score(observation, datum, endpoint)  # the rule it overrides
    assert jnp.allclose(written.value, by_autodiff.value, rtol=1e-12)
    assert jnp.allclose(written.value, (datum - endpoint.value) / VARIANCE)


def test_the_closed_form_is_refused_to_another_rule():
    state, cascade, _ = affine_pair((2, 2))
    with pytest.raises(TypeError, match="translation rule"):
        paths = PathTable.through(cascade.levels).slots
        translation_information(cascade, paths, jnp.ones(paths.shape[0]))
