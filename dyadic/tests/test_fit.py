"""When a fit is over, and the loop that takes its steps."""

from __future__ import annotations

import numpy as np

from dyadic.em.step import StepInfo
from dyadic.fit.loop import Fit
from dyadic.fit.settled import Settled
from dyadic.numbers import real
from dyadic.scene.score import Arrived, Score
from dyadic.scene.target import Scene
from dyadic.settings import enough
from dyadic.tests.conftest import BASIS, FIELD, begun, step_on

BUDGET = 1e9


def found(value: float, moved: float = 0.0) -> StepInfo:
    """A step that found the log-likelihood ``value`` a datum and moved the mass ``moved``."""
    return StepInfo(real(0.0), real(value), real(moved))


def test_settled_once_the_likelihood_rose_little() -> None:
    """Over the last 3 steps by less than 0.1: first after the seventh."""
    rule = Settled(window=3, fall=0.1, most=100)
    progress, flags = rule.begun(), list[bool]()
    for value in [0.0, 1.0, 1.5, 1.8, 1.85, 1.86, 1.87, 1.88]:
        progress = progress.after(found(value))
        flags.append(bool(rule.reached(progress)))
    assert flags == [False, False, False, False, False, False, True, True]
    assert int(progress.taken) == 8 and float(progress.latest) == np.float32(1.88)


def test_not_settled_while_mass_goes_from_atom_to_atom() -> None:
    """The log-likelihood is still, and over the last 3 steps a datum of mass and more was
    moved until the sixth step: settled once the steps that moved it are out of the window."""
    rule = Settled(window=3, fall=0.1, most=100)
    progress, flags = rule.begun(), list[bool]()
    for moved in [0.5, 0.5, 0.5, 0.5, 0.4, 0.1, 0.0, 0.0, 0.0]:
        progress = progress.after(found(1.0, moved))
        flags.append(bool(rule.reached(progress)))
    assert flags == [False, False, False, False, False, False, False, True, True]


def test_over_when_out_of_steps() -> None:
    rule = Settled(window=3, fall=0.1, most=5)
    progress, flags = rule.begun(), list[bool]()
    for step in range(5):
        progress = progress.after(found(float(step)))
        flags.append(bool(rule.over(progress)))
    assert flags == [False, False, False, False, True] and not bool(rule.reached(progress))


def test_the_loop_takes_the_steps_of_the_step(single: Scene) -> None:
    step, start = step_on(single, 0.3), begun()
    fit = Fit(step, Settled(50, 1e-3, 1000), 7)
    after, progress, info = fit.until_due(start, fit.settled.begun())
    at, last = start, found(0.0)
    for _ in range(7):
        at, last = step(at)
    assert int(progress.taken) == 7
    np.testing.assert_allclose(after.levels[0].moves, at.levels[0].moves, atol=1e-4)
    np.testing.assert_allclose(after.levels[0].logits, at.levels[0].logits, atol=1e-4)
    np.testing.assert_allclose(info.excess, last.excess, rtol=1e-5)


def test_the_start_is_told_as_its_first_step_finds_it(single: Scene) -> None:
    step, start = step_on(single, 0.3), begun()
    told, (_, first) = step.found(start), step(start)
    np.testing.assert_allclose(told.excess, first.excess, rtol=1e-5)
    np.testing.assert_allclose(told.potential, first.potential, rtol=1e-5)


def test_one_step_in_every_is_kept_and_the_last(single: Scene) -> None:
    start = begun()
    kept = list(Fit(step_on(single, 0.3), Settled(20, 1e-3, 1000), 15).kept(start))
    steps = [one.step for one in kept]
    assert steps[:-1] == [15 * place for place in range(1, len(kept))]
    assert [one.over for one in kept] == [False] * (len(kept) - 1) + [True]
    assert kept[-1].settled and 20 < steps[-1] < 1000
    assert not any(one.settled for one in kept[:-1])
    short = Fit(step_on(single, 0.3), Settled(20, 1e-3, 12), 5).run(start)
    assert short.step == 12 and short.over and not short.settled


def test_a_fit_begun_at_the_truth_stays(single: Scene) -> None:
    """At whole steps: a cascade of one level is a mixture, and a whole step one of EM in
    its moves."""
    kernels, truth = (single.target.kernel,), single.target.levels
    assert truth is not None
    last = Fit(step_on(single, 1.0), Settled(20, 1e-4, 500), 50).run(truth)
    assert last.settled
    score = Score.through(single, kernels, 100, 5, FIELD, BASIS, BUDGET)
    assert score.divergence(last.particles) < 0.06
    arrived = Arrived.of(single, kernels, 100, 5, FIELD, BASIS, BUDGET)
    assert int(arrived.found(last.particles)) == 5


def test_a_fit_finds_the_endpoints(single: Scene) -> None:
    """Of this scene from this draw of the prior: nothing is claimed of others."""
    kernels, count = (single.target.kernel,), enough(5)
    start = begun(count, 1)
    score = Score.through(single, kernels, 100, count, FIELD, BASIS, BUDGET)
    arrived = Arrived.of(single, kernels, 100, count, FIELD, BASIS, BUDGET)
    assert count == 9 and score.divergence(start) > 1.0
    last = Fit(step_on(single, 0.3), Settled(50, 1e-3, 3000), 100).run(start)
    assert last.settled and int(arrived.found(last.particles)) == 5
    assert score.divergence(last.particles) < 0.1
