"""A scene and how a fit of it is judged: the truth, its data, the divergence of a cascade
from it, and the endpoints of the truth a cascade has found."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dyadic.data import TABLES
from dyadic.em.paths import Chosen
from dyadic.model.basis import Basis
from dyadic.model.cascade import Cascade
from dyadic.model.kernel import Gaussian
from dyadic.model.level import Level
from dyadic.numbers import zeros
from dyadic.scene.score import Arrived, Score
from dyadic.scene.target import Scene
from dyadic.settings import enough, plenty
from dyadic.tests.conftest import BASIS, FIELD

BUDGET = 1e9
KERNELS = (Gaussian.of(0.5), Gaussian.of(0.2), Gaussian.of(0.09))
FIELDS = Basis.of(2.0, 3, 2)
LOGITS = Basis.of(2.0, 3, 2, 1)


def moved(at: Cascade, by: float) -> Cascade:
    """``at`` with every shift of its level 0 moved by ``by`` in every coordinate."""
    first = at.levels[0]
    shifted = Level(first.logits, first.moves.at[:, 0, :].add(by), first.masses)
    return Cascade((shifted, *at.levels[1:]), at.of_logits, at.of_moves)


def test_how_many_atoms_a_level_of_a_fit_has() -> None:
    assert [enough(atoms) for atoms in (1, 2, 20, 1000, 20000)] == [2, 2, 60, 6908, 198070]
    assert [plenty(atoms) for atoms in (1, 20, 100)] == [2, 600, 4606]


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


def test_the_truth_is_no_way_from_itself(single: Scene) -> None:
    kernels, truth = (single.target.kernel,), single.target.levels
    assert truth is not None
    score = Score.through(single, kernels, 100, 5, FIELD, BASIS, BUDGET)
    assert abs(score.divergence(truth)) < 1e-5
    shifted = moved(truth, 0.3)
    assert score.divergence(shifted) > 0.5
    a_prefix = 5 + 4 * (5 * 4 + 25 + 16 + 16)
    in_batches = Score.through(
        single, kernels, 100, 5, FIELD, BASIS, TABLES * 4 * 100 * a_prefix * 64
    )
    seen = in_batches.seen
    assert isinstance(seen, Chosen) and seen.data.full.shape == (4, 64, 4)
    assert abs(in_batches.divergence(shifted) - score.divergence(shifted)) < 1e-4


def test_a_cascade_is_scored_through_its_prefixes() -> None:
    """Through every prefix the truth of three levels is no way from itself; through fewer
    its ``log q`` is no more, and the divergence told no less."""
    deep = Scene.drawn(jax.random.key(1), 4, 3, 300, 200, 0.3, 3, LOGITS, FIELDS)
    truth = deep.target.levels
    assert truth is not None and deep.target.particles.count == 64
    whole = Score.through(deep, KERNELS, 100, 4, LOGITS, FIELDS, BUDGET)
    assert abs(whole.divergence(truth)) < 1e-4
    few = Score.through(deep, KERNELS, 2, 4, LOGITS, FIELDS, BUDGET)
    assert 0.0 < few.divergence(truth) < 1.0
    assert whole.divergence(moved(truth, 0.5)) > 0.5


def test_the_endpoints_found(single: Scene) -> None:
    kernels, truth = (single.target.kernel,), single.target.levels
    assert truth is not None
    arrived = Arrived.of(single, kernels, 100, 5, FIELD, BASIS, BUDGET)
    assert int(arrived.found(truth)) == 5
    assert int(arrived.found(moved(truth, 5.0))) == 0
    # a path is to weigh a datum, 1/400: an atom whose mass is far below the others does not
    first = truth.levels[0]
    light = Level(first.logits, first.moves, first.masses.at[0].add(-12.0))
    assert int(arrived.found(Cascade((light,), FIELD, BASIS))) == 4
    # and to end within σ √D = 0.6 of the endpoint
    off = Level(first.logits, first.moves.at[1, 0, 0].add(0.7), first.masses)
    assert int(arrived.found(Cascade((off,), FIELD, BASIS))) == 4
    assert (
        int(
            Arrived.of(single, kernels, 100, 5, FIELD, BASIS, TABLES * 4 * 100 * 349 * 2).found(
                truth
            )
        )
        == 5
    )


def test_an_endpoint_too_light_is_not_found() -> None:
    """Of a truth of three levels from the prior, whose paths do not weigh the same: an
    endpoint is found by the truth itself where the endpoints within ``σ √D`` of it weigh a
    datum together, and no other."""
    deep = Scene.drawn(jax.random.key(1), 4, 3, 300, 200, 0.3, 3, LOGITS, FIELDS)
    truth, ends = deep.target.levels, deep.target.particles
    assert truth is not None
    places, weights = np.asarray(ends.positions, np.float64), np.asarray(ends.weights, np.float64)
    apart = ((places[:, None, :] - places[None, :, :]) ** 2).sum(-1)
    together = (weights[None, :] * (apart <= 0.09 * 3)).sum(1)
    heavy = int((together >= 1.0 / 300.0).sum())
    assert 0 < heavy <= 64
    arrived = Arrived.of(deep, KERNELS, 100, 4, LOGITS, FIELDS, BUDGET)
    assert int(arrived.found(truth)) == heavy
