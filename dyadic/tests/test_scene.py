"""The scene, where the particles begin, and how a fit is judged."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dyadic.data import TABLES
from dyadic.em.expectation import Direct
from dyadic.model.particles import Particles
from dyadic.numbers import zeros
from dyadic.scene.score import Recovery, Score
from dyadic.scene.start import DataPoints, Normal, enough
from dyadic.scene.target import Scene

BUDGET = 1e9


def test_enough_particles() -> None:
    assert [enough(means) for means in (1, 2, 20, 1000, 20000)] == [2, 2, 60, 6908, 198070]


def test_a_scene_is_that_of_its_key(scene: Scene) -> None:
    again = Scene.drawn(jax.random.key(3), 5, 4, 400, 300, 0.3)
    other = Scene.drawn(jax.random.key(4), 5, 4, 400, 300, 0.3)
    np.testing.assert_array_equal(np.asarray(again.data), np.asarray(scene.data))
    assert not np.array_equal(np.asarray(other.data), np.asarray(scene.data))
    assert scene.data.shape == (400, 4) and scene.held.shape == (300, 4)
    assert scene.data.dtype == jnp.float32 and scene.target.particles.count == 5
    np.testing.assert_allclose(scene.target.particles.weights, zeros(5) + 0.2)
    assert float(scene.target.kernel.variance) == np.float32(0.09)


def test_the_data_are_about_the_means(scene: Scene) -> None:
    """Every datum is ``σ √D`` from its mean, give or take: ``|y − μ|² / σ²`` is a χ² of 4."""
    means = scene.target.particles.positions
    apart = jnp.min(jnp.sum((scene.data[:, None, :] - means[None]) ** 2, axis=-1), axis=1) / 0.09
    assert 3.5 < float(jnp.mean(apart)) < 4.3 and float(jnp.max(apart)) < 30.0


def test_where_the_particles_begin(scene: Scene) -> None:
    normal = Normal()(jax.random.key(0), 300, scene)
    assert normal.positions.shape == (300, 4) and abs(float(jnp.std(normal.positions)) - 1.0) < 0.1
    np.testing.assert_allclose(normal.weights, zeros(300) + 1.0 / 300.0, rtol=1e-6)
    at_data = DataPoints()(jax.random.key(0), 300, scene)
    rows = {tuple(row) for row in np.asarray(scene.data).tolist()}
    taken = [tuple(row) for row in np.asarray(at_data.positions).tolist()]
    assert set(taken) <= rows and len(set(taken)) == 300


def test_the_truth_is_no_way_from_itself(scene: Scene) -> None:
    kernel, truth = scene.target.kernel, scene.target.particles
    score = Score.of(scene, kernel, 5, BUDGET)
    assert abs(score.divergence(truth)) < 1e-5
    shifted = Particles(truth.positions + 0.3, truth.logits)
    assert score.divergence(shifted) > 0.5
    in_batches = Score.of(scene, kernel, 5, TABLES * 4 * 5 * 64)
    seen = in_batches.seen
    assert isinstance(seen, Direct) and seen.data.full.shape == (4, 64, 4)
    assert abs(in_batches.divergence(shifted) - score.divergence(shifted)) < 1e-4


def test_the_means_found(scene: Scene) -> None:
    truth = scene.target.particles
    recovery = Recovery.of(scene, 5, BUDGET)
    assert int(recovery.found(truth)) == 5
    assert int(recovery.found(Particles(truth.positions + 5.0, truth.logits))) == 0
    # a particle is to weigh a datum: 1/400
    light = truth.weights.at[0].set(1.0 / 1000.0)
    lighter = Particles.weighing(truth.positions, light / jnp.sum(light))
    assert int(recovery.found(lighter)) == 4
    # and to be within σ √D = 0.6 of the mean
    off = truth.positions.at[1, 0].add(0.7)
    assert int(recovery.found(Particles(off, truth.logits))) == 4
    assert int(Recovery.of(scene, 5, TABLES * 4 * 5 * 2).found(truth)) == 5
