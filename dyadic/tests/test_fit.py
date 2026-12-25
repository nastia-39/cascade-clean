"""When a fit is over, and the loop that takes its steps."""

from __future__ import annotations

import jax
import numpy as np

from dyadic.em.step import StepInfo
from dyadic.fit.loop import Fit
from dyadic.fit.settled import Settled
from dyadic.numbers import real
from dyadic.scene.score import Recovery, Score
from dyadic.scene.start import DataPoints, Normal, enough
from dyadic.scene.target import Scene
from dyadic.tests.conftest import step_of

BUDGET = 1e9


def found(value: float) -> StepInfo:
    """A step that found the log-likelihood ``value`` a datum."""
    return StepInfo(real(0.0), real(value))


def test_settled_once_the_likelihood_rose_little() -> None:
    """Over the last 3 steps by less than 0.1: first after the seventh."""
    rule = Settled(window=3, fall=0.1, most=100)
    progress, flags = rule.begun(), list[bool]()
    for value in [0.0, 1.0, 1.5, 1.8, 1.85, 1.86, 1.87, 1.88]:
        progress = progress.after(found(value))
        flags.append(bool(rule.reached(progress)))
    assert flags == [False, False, False, False, False, False, True, True]
    assert int(progress.taken) == 8 and float(progress.latest) == np.float32(1.88)


def test_over_when_out_of_steps() -> None:
    rule = Settled(window=3, fall=0.1, most=5)
    progress, flags = rule.begun(), list[bool]()
    for step in range(5):
        progress = progress.after(found(float(step)))
        flags.append(bool(rule.over(progress)))
    assert flags == [False, False, False, False, True] and not bool(rule.reached(progress))


def test_the_loop_takes_the_steps_of_the_step(scene: Scene) -> None:
    step, start = step_of(scene, 0.3), Normal()(jax.random.key(0), 9, scene)
    fit = Fit(step, Settled(50, 1e-3, 1000), 7)
    after, progress, info = fit.until_due(start, fit.settled.begun())
    at, last = start, found(0.0)
    for _ in range(7):
        at, last = step(at)
    assert int(progress.taken) == 7
    np.testing.assert_allclose(after.positions, at.positions, atol=1e-5)
    np.testing.assert_allclose(after.weights, at.weights, atol=1e-6)
    np.testing.assert_allclose(info.excess, last.excess, rtol=1e-5)


def test_one_step_in_every_is_kept_and_the_last(scene: Scene) -> None:
    start = Normal()(jax.random.key(0), 9, scene)
    kept = list(Fit(step_of(scene, 0.3), Settled(20, 1e-3, 1000), 15).kept(start))
    steps = [one.step for one in kept]
    assert steps[:-1] == [15 * place for place in range(1, len(kept))]
    assert [one.over for one in kept] == [False] * (len(kept) - 1) + [True]
    assert kept[-1].settled and 20 < steps[-1] < 1000
    assert not any(one.settled for one in kept[:-1])

    short = Fit(step_of(scene, 0.3), Settled(20, 1e-3, 12), 5).run(start)
    assert short.step == 12 and short.over and not short.settled


def test_a_fit_begun_at_the_truth_stays(scene: Scene) -> None:
    kernel, truth = scene.target.kernel, scene.target.particles
    last = Fit(step_of(scene, 1.0), Settled(20, 1e-4, 500), 50).run(truth)
    assert last.settled
    assert Score.of(scene, kernel, 5, BUDGET).divergence(last.particles) < 0.05
    assert int(Recovery.of(scene, 5, BUDGET).found(last.particles)) == 5


def test_a_fit_finds_the_means(scene: Scene) -> None:
    """Of this scene from this start: nothing is claimed of others."""
    kernel, count = scene.target.kernel, enough(5)
    start = DataPoints()(jax.random.key(1), count, scene)
    score, recovery = Score.of(scene, kernel, count, BUDGET), Recovery.of(scene, count, BUDGET)
    assert count == 9 and score.divergence(start) > 1.0
    last = Fit(step_of(scene, 0.3), Settled(50, 1e-3, 3000), 100).run(start)
    assert last.settled and int(recovery.found(last.particles)) == 5
    assert score.divergence(last.particles) < 0.1
