"""The M-step, and the step toward it."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float
from scipy.special import logsumexp

from dyadic.model.particles import Particles
from dyadic.numbers import zeros
from dyadic.scene.start import Normal
from dyadic.scene.target import Scene
from dyadic.tests.conftest import log_shares, mean_held, step_of

SETTINGS = [(1.0, 1.0), (0.0, 1.0), (0.3, 2.5), (2.0, 0.6)]
"""``γ`` and ``a``."""


def partials(
    function: Callable[[Array, Array], Array], first: Array, second: Array
) -> tuple[Array, Array]:
    """The partials of ``function`` in its two arguments, by autodiff."""
    slopes = jax.grad(function, argnums=(0, 1))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return slopes(first, second)  # pyright: ignore[reportUnknownVariableType]


def near(scene: Scene, key: int) -> Particles:
    """9 particles about the data, of uneven weights: every one holds some of the data."""
    of_places, of_weights = jax.random.split(jax.random.key(key))
    places = 0.6 * Normal()(of_places, 9, scene).positions
    weights = jax.random.dirichlet(of_weights, zeros(9) + 2.0).astype(jnp.float32)
    return Particles.weighing(places, weights)


def with_one_far(scene: Scene) -> Particles:
    """The particles of the truth and one far from all the data, all of one weight."""
    far = zeros(1, 4).at[0, 0].set(40.0)
    return Particles.even(jnp.concatenate([scene.target.particles.positions, far]))


@pytest.mark.parametrize(("gamma", "a"), SETTINGS)
def test_the_m_step_is_where_the_slope_of_the_potential_says(
    scene: Scene, gamma: float, a: float
) -> None:
    """Against autodiff of ``F`` written out in the positions and the logits:
    ``∂F/∂x_j = (N_j / t + γ)(x_j − x*_j)`` and ``∂F/∂z_j = M (w_j − w*_j)``."""
    step, at = step_of(scene, 1.0, gamma, a), near(scene, 0)
    kernel = scene.target.kernel

    def potential(positions: Float[Array, "Q D"], logits: Float[Array, " Q"]) -> Float[Array, ""]:
        logs = logits - jax.nn.logsumexp(logits)
        scores = logs + kernel.excess(scene.data, positions)
        likelihood = jnp.sum(jax.nn.logsumexp(scores, axis=1))
        return -likelihood + 0.5 * gamma * jnp.sum(positions**2) - (a - 1.0) * jnp.sum(logs)

    of_positions, of_logits = partials(potential, at.positions, at.logits)
    moments = step.expectation(at)
    best = step.objective.best(at, moments)
    stiffness = moments.held / kernel.variance + gamma
    np.testing.assert_allclose(
        stiffness[:, None] * (at.positions - best.positions), of_positions, rtol=2e-3, atol=2e-2
    )
    mass = 400 + 9 * (a - 1.0)
    np.testing.assert_allclose(mass * (at.weights - best.weights), of_logits, rtol=2e-4, atol=2e-3)
    written = potential(at.positions, at.logits)
    np.testing.assert_allclose(step.objective.potential(at, moments), written, rtol=1e-5)
    toward = jnp.sum(of_logits * (best.logits - at.logits))
    apart = jnp.sum((best.weights - at.weights) * (best.logits - at.logits))
    np.testing.assert_allclose(toward, -mass * apart, rtol=1e-3)
    assert float(toward) < 0.0


@pytest.mark.parametrize(("gamma", "a"), SETTINGS)
def test_a_step_of_the_time_one_is_a_step_of_em(scene: Scene, gamma: float, a: float) -> None:
    """Against the M-step written out in double precision."""
    step, at = step_of(scene, 1.0, gamma, a), near(scene, 2)
    after = step(at)[0]
    y, x = np.asarray(scene.data, np.float64), np.asarray(at.positions, np.float64)
    t = float(scene.target.kernel.variance)
    scores = np.asarray(at.log_weights, np.float64) - (
        ((y[:, None, :] - x[None, :, :]) ** 2).sum(-1) / (2.0 * t)
    )
    shares = np.exp(scores - logsumexp(scores, axis=1)[:, None])
    held = shares.sum(0)
    places = (shares.T @ y / t) / (held / t + gamma)[:, None]
    weights = (held + a - 1.0) / (400 + 9 * (a - 1.0))
    np.testing.assert_allclose(after.positions, places, rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(after.weights, weights, rtol=2e-4, atol=1e-7)
    np.testing.assert_allclose(after.logits, np.log(weights), atol=2e-4)


def test_a_step_goes_its_part_of_the_way(scene: Scene) -> None:
    """Along the straight line in the positions and the logits: the weights are multiplied,
    ``w ∝ w^(1 − c) w*^c``."""
    at = near(scene, 3)
    whole, part = step_of(scene, 1.0)(at)[0], step_of(scene, 0.25)(at)[0]
    np.testing.assert_allclose(
        part.positions, at.positions + 0.25 * (whole.positions - at.positions), atol=1e-5
    )
    crossed = np.asarray(at.weights, np.float64) ** 0.75 * np.asarray(whole.weights) ** 0.25
    np.testing.assert_allclose(part.weights, crossed / crossed.sum(), rtol=1e-5)
    added = part.logits - at.logits - 0.25 * (whole.logits - at.logits)
    np.testing.assert_allclose(added, jnp.mean(added) + zeros(9), atol=1e-5)
    assert float(jax.nn.logsumexp(part.logits)) == pytest.approx(0.0, abs=1e-6)


def test_the_way_between_particles_ends_at_them(scene: Scene) -> None:
    """And a particle with no weight at an end has none on the way."""
    here, there = near(scene, 6), near(scene, 7)
    for end, part in ((here, 0.0), (there, 1.0)):
        reached = here.toward(there, part)
        np.testing.assert_allclose(reached.positions, end.positions, atol=1e-6)
        np.testing.assert_allclose(reached.logits, end.logits, atol=1e-6)
    none = Particles(there.positions, there.logits.at[4].set(-jnp.inf))
    for one, other in ((here, none), (none, here)):
        between = one.toward(other, 0.5)
        assert float(between.weights[4]) == 0.0
        assert float(jnp.sum(between.weights)) == pytest.approx(1.0, abs=1e-6)
        assert bool(jnp.all(jnp.isfinite(jnp.delete(between.logits, 4))))
    np.testing.assert_allclose(none.toward(here, 1.0).logits, here.logits, atol=1e-6)


@pytest.mark.parametrize(("pace", "a"), [(1.0, 1.0), (0.3, 1.0), (0.1, 1.0), (0.3, 2.5)])
def test_the_potential_never_rises(scene: Scene, pace: float, a: float) -> None:
    step, at = step_of(scene, pace, 1.0, a), Normal()(jax.random.key(4), 9, scene)
    potentials: list[float] = []
    for _ in range(120):
        at, info = step(at)
        potentials.append(float(info.potential))
    rises = np.diff(np.asarray(potentials))
    assert rises.max() <= 1e-6 * abs(potentials[-1])
    assert potentials[-1] < potentials[0] - 100.0


@pytest.mark.parametrize("a", [1.0, 0.2, 2.5])
def test_the_weights_rest_at_those_of_the_m_step(scene: Scene, a: float) -> None:
    """With the positions held, steps of the logits alone come to
    ``w_j = (N_j + a − 1) / M``."""
    step, at = step_of(scene, 0.5, 1.0, a), Particles.even(scene.target.particles.positions)
    for _ in range(60):
        best = step.objective.best(at, step.expectation(at))
        at = Particles(at.positions, at.toward(best, 0.5).logits)
    held = step.expectation(at).held
    np.testing.assert_allclose(at.weights, (held + a - 1.0) / (400 + 5 * (a - 1.0)), rtol=1e-4)


def test_a_weight_the_prior_outweighs_is_gone_at_once(scene: Scene) -> None:
    """Under ``a < 1`` a particle that holds no more than ``1 − a`` of the data has its
    M-step at no weight, and any part of the way there is all of it; the others keep the
    weight between them."""
    step, at = step_of(scene, 0.1, 1.0, 0.2), with_one_far(scene)
    assert float(step.expectation(at).held[-1]) < 0.8
    for _ in range(30):
        at = step(at)[0]
        assert float(at.weights[-1]) == 0.0 and float(at.logits[-1]) == -np.inf
        assert float(jnp.min(at.weights[:-1])) > 0.0
        assert float(jnp.sum(at.weights)) == pytest.approx(1.0, abs=1e-6)
    assert bool(jnp.all(jnp.isfinite(at.positions)))
    assert bool(jnp.all(jnp.isfinite(at.logits[:-1])))


def test_a_particle_far_from_the_data_is_moved_where_no_prior_holds_it(scene: Scene) -> None:
    """It holds less of the data than a float32 does, and a step of EM takes it to the mean
    of what it holds, with the logit of what it holds; under a prior, which then outweighs
    the data, to the origin."""
    at = with_one_far(scene)
    logs = log_shares(scene, at, float(scene.target.kernel.variance))
    after = step_of(scene, 1.0, gamma=0.0)(at)[0]
    np.testing.assert_allclose(after.positions[-1], mean_held(scene, logs, -1), atol=2e-3)
    assert float(after.weights[-1]) == 0.0
    np.testing.assert_allclose(after.logits[-1], logsumexp(logs[:, -1]) - np.log(400), rtol=1e-4)
    kept = step_of(scene, 1.0, gamma=1.0)(at)[0]
    np.testing.assert_allclose(kept.positions[-1], zeros(4), atol=1e-6)
