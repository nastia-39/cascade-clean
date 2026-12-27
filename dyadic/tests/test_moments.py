"""The data in batches, and the moments summed over them."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from dyadic.data import TABLES, Batches
from dyadic.em.expectation import Direct
from dyadic.model.particles import Particles
from dyadic.numbers import zeros
from dyadic.scene.target import Scene
from dyadic.tests.conftest import log_shares, mean_held


@pytest.mark.parametrize("size", [1, 7, 100, 400, 1000])
def test_batches_hold_every_datum_once(scene: Scene, size: int) -> None:
    batches = Batches.cut(scene.data, size)
    assert batches.count == 400 and batches.dimension == 4
    assert batches.rest.shape[0] < batches.full.shape[1] or batches.full.shape[0] == 0
    held = jnp.concatenate([batches.full.reshape(-1, 4), batches.rest])
    np.testing.assert_array_equal(np.asarray(held), np.asarray(scene.data))


def test_batches_fit_a_budget(scene: Scene) -> None:
    # the tables of a datum against 10 particles, 4 bytes a number
    assert Batches.within(scene.data, 10, TABLES * 4 * 10 * 25).full.shape == (16, 25, 4)
    assert Batches.within(scene.data, 10, 1e12).full.shape == (1, 400, 4)


@pytest.mark.parametrize("size", [1, 7, 64, 399])
def test_moments_are_the_same_in_batches(scene: Scene, size: int) -> None:
    at = Particles.even(jax.random.normal(jax.random.key(0), (9, 4), jnp.float32))
    kernel = scene.target.kernel
    whole = Direct(Batches.cut(scene.data, 400), kernel)(at)
    parts = Direct(Batches.cut(scene.data, size), kernel)(at)
    assert int(parts.count) == 400
    np.testing.assert_allclose(parts.log_held, whole.log_held, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(parts.means, whole.means, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(parts.excess, whole.excess, rtol=1e-5)


def test_moments_are_those_of_the_shares(scene: Scene) -> None:
    """Against the sums written out in double precision."""
    at = Particles.even(jax.random.normal(jax.random.key(1), (9, 4), jnp.float32))
    kernel = scene.target.kernel
    moments = Direct(Batches.cut(scene.data, 150), kernel)(at)
    y, x = np.asarray(scene.data, np.float64), np.asarray(at.positions, np.float64)
    t = float(kernel.variance)
    scores = (
        np.log(np.asarray(at.weights, np.float64))
        + 2.0
        - (((y[:, None, :] - x[None, :, :]) ** 2).sum(-1) / (2.0 * t))
    )
    total = logsumexp(scores, axis=1)
    shares = np.exp(scores - total[:, None])
    np.testing.assert_allclose(moments.held, shares.sum(0), rtol=2e-4, atol=1e-30)
    np.testing.assert_allclose(moments.excess, total.sum(), rtol=1e-5)
    log_held = logsumexp(scores - total[:, None], axis=0)
    np.testing.assert_allclose(moments.log_held, log_held, rtol=1e-4, atol=1e-3)
    means = np.exp(scores - total[:, None] - log_held).T @ y
    np.testing.assert_allclose(moments.means, means, rtol=1e-3, atol=1e-3)
    density = float(moments.excess) / 400 - kernel.entropy(4)
    direct = (total - 2.0 - 2.0 * np.log(2.0 * np.pi * t)).mean()
    assert abs(density - direct) < 1e-4


def test_a_particle_far_from_the_data_has_a_mean(scene: Scene) -> None:
    """It holds less than a float32 does, and its mean is as that of any other."""
    far = zeros(1, 4).at[0, 0].set(40.0)
    at = Particles.even(jnp.concatenate([scene.target.particles.positions, far]))
    kernel = scene.target.kernel
    moments = Direct(Batches.cut(scene.data, 150), kernel)(at)
    logs = log_shares(scene, at, float(kernel.variance))
    assert float(moments.held[-1]) == 0.0 and logs[:, -1].max() < -1000.0
    np.testing.assert_allclose(moments.log_held[-1], logsumexp(logs[:, -1]), rtol=1e-4)
    np.testing.assert_allclose(moments.means[-1], mean_held(scene, logs, -1), atol=2e-3)


def test_a_particle_with_no_weight_holds_nothing(scene: Scene) -> None:
    truth = scene.target.particles
    weights = truth.weights.at[0].set(0.0)
    at = Particles.weighing(truth.positions, weights / jnp.sum(weights))
    moments = Direct(Batches.cut(scene.data, 150), scene.target.kernel)(at)
    assert float(moments.log_held[0]) == -np.inf and float(moments.held[0]) == 0.0
    assert bool(jnp.all(jnp.isfinite(moments.means))) and bool(jnp.isfinite(moments.excess))
    np.testing.assert_allclose(jnp.sum(moments.held), 400.0, rtol=1e-5)
