"""The rows kept of a fit as it is made (``cascade.log``): a step in plain numbers, and which
steps the store is given.
Run: python -m pytest cascade/tests/test_log.py -q"""

from cascade.base import jx

jx.double_precision()

import dataclasses  # noqa: E402
from pathlib import Path  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from cascade.base.geometry import Point  # noqa: E402
from cascade.density.euclidean import Coordinates, Shifts  # noqa: E402
from cascade.density.evaluation import EvalInfo, Evaluation  # noqa: E402
from cascade.density.model import Model  # noqa: E402
from cascade.density.objective import Objective  # noqa: E402
from cascade.density.search import Whole  # noqa: E402
from cascade.dynamics.annealing import Annealing, Cooling, Rest  # noqa: E402
from cascade.dynamics.em_step import EMStep, Pace  # noqa: E402
from cascade.dynamics.metric import Diagonal  # noqa: E402
from cascade.laws.data import RealData  # noqa: E402
from cascade.log import Log, StepInfo  # noqa: E402
from cascade.loop import Loop  # noqa: E402
from cascade.record.store import Store  # noqa: E402
from cascade.scene import Scene  # noqa: E402
from cascade.settings import Settings  # noqa: E402
from cascade.tests.test_walk import DIMENSION, leaves, scene  # noqa: E402


def stepped(affine: bool, scored: bool) -> StepInfo:
    """One step of a fit of two levels of three atoms, from its start."""
    model, x, data = scene(2, 3, affine)
    annealing = Annealing.begun(x, jx.key(0), Cooling(1.0, 0.05), Rest(), 0)
    step = EMStep(Objective(), Diagonal(), Whole(), Pace())
    point, em = step(x, model.at(annealing.t), data, annealing.key)
    evaluate = Evaluation(Whole(), (x, model))
    evaluated = evaluate(point, model, RealData(data)) if scored else EvalInfo.none()
    return StepInfo(annealing, point, em, evaluated)


@pytest.mark.parametrize("affine", [False, True])
def test_a_step_in_plain_numbers_is_the_step(affine: bool) -> None:
    info = stepped(affine, scored=True)
    row = info.to_numpy()
    assert (row.step, row.t) == (1, 1.0)
    np.testing.assert_allclose(row.nll, -float(info.em.log_likelihood), rtol=1e-12)
    np.testing.assert_allclose(row.potential, float(info.em.potential), rtol=1e-12)
    assert row.score is not None and row.unrest > 0.0
    np.testing.assert_allclose(row.score, float(info.evaluated.score), rtol=1e-12)
    assert row.reference is not None
    np.testing.assert_allclose(row.reference, float(info.evaluated.reference), rtol=1e-12)
    wide = DIMENSION * (DIMENSION + 1) if affine else DIMENSION
    assert [atoms.shape for atoms in row.fit.atoms] == [(3, wide)] * 2
    for weights, logged in zip(row.fit.weights, info.point.value.log_weights(), strict=True):
        assert isinstance(weights, np.ndarray)
        np.testing.assert_allclose(weights, jnp.exp(logged), rtol=1e-12)
    first = info.point.value.levels.first.atoms
    assert isinstance(first, Shifts)
    np.testing.assert_allclose(row.fit.atoms[0][:, :DIMENSION], first.value, rtol=1e-12)
    unscored = stepped(affine, scored=False).to_numpy()
    assert unscored.score is None and unscored.reference is None


def test_a_step_that_is_no_number_is_not_made_a_row() -> None:
    info = stepped(False, scored=False)
    broken = dataclasses.replace(
        info, em=dataclasses.replace(info.em, potential=jx.asarray(np.nan))
    )
    with pytest.raises(FloatingPointError):
        broken.to_numpy()


def after(info: StepInfo, taken: int) -> StepInfo:
    """``info`` as the step after ``taken`` steps."""
    annealing = dataclasses.replace(info.annealing, taken=jx.asarray(taken))
    return dataclasses.replace(info, annealing=annealing)


def test_a_step_is_due_one_in_so_many_and_whenever_it_was_scored() -> None:
    plain, scored = stepped(False, scored=False), stepped(False, scored=True)
    assert [bool(after(plain, taken).due(3)) for taken in range(6)] == [False, False, True] * 2
    assert bool(after(scored, 0).due(3))


def test_a_log_keeps_the_steps_it_is_told(tmp_path: Path) -> None:
    store = Store(tmp_path)
    log = Log(store, store.begin("a fit", {}, {"data": np.zeros((1, 1))}), 0.0)
    plain, scored = stepped(False, scored=False), stepped(False, scored=True)
    for info in (after(plain, 2), after(plain, 5), after(scored, 6)):
        log.record(info)
    rows = store.steps(log.run_id)
    assert [row["seq"] for row in rows] == [3, 6, 7]
    assert [row["eval_nll"] is None for row in rows] == [True, True, False]
    assert [row["eval_target_nll"] is None for row in rows] == [True, True, False]
    np.testing.assert_allclose(rows[0]["nll"], -float(plain.em.log_likelihood), rtol=1e-12)
    assert rows[0]["alive"] == [3, 3]
    kept = np.load(store.folder(log.run_id) / "000003.npz")
    assert sorted(kept.files) == ["atoms_0", "atoms_1", "weights_0", "weights_1"]


def loop_of(every: int, least: int) -> tuple[Loop, Annealing, Point[Coordinates]]:
    """The loop of a fit of two levels of three atoms, cooled in three temperatures."""
    model, x, data = scene(2, 3, False)
    observed = RealData(data)
    step = EMStep(Objective(), Diagonal(), Whole(), Pace())
    loop = Loop(model, observed, observed, step, Evaluation(Whole(), (x, model)), jx.key(7), every)
    cooling = Cooling(4.0 * float(model.temperature), float(model.temperature), 0.5)
    return loop, Annealing.begun(x, jx.key(0), cooling, Rest(block=least, most=1), 0), x


def test_passes_until_one_is_due_are_the_passes_one_by_one() -> None:
    """With five steps a temperature and a row every three: the loop comes back at the third
    pass, the fifth (scored), the sixth, the ninth, ...; and where it is then is where the
    passes taken one by one are."""
    loop, annealing, theta = loop_of(every=3, least=5)
    single, point, came, scored = annealing, theta, list[int](), list[int]()
    traced, potentials, alone = list[int](), list[float](), list[float]()
    while bool(annealing.unfinished):
        annealing, theta, info, trace = loop.until_due(annealing, theta)
        passes = trace.to_numpy()
        traced.extend(int(step) for step in passes.step)
        potentials.extend(float(value) for value in passes.potential)
        assert bool(info.due(3))
        came.append(int(info.annealing.taken) + 1)
        scored.extend([came[-1]] if bool(info.evaluated.made) else [])
        singly = list[StepInfo]()
        while int(single.taken) < int(annealing.taken):
            single, point, last = loop.passed(single, point)
            singly.append(last)
            alone.append(float(last.em.potential))
        np.testing.assert_allclose(leaves(theta), leaves(point), rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(info.em.potential, singly[-1].em.potential, rtol=1e-9)
    assert came == [3, 5, 6, 9, 10, 12, 15] and scored == [5, 10, 15]
    assert traced == list(range(1, 16))  # every pass is told, once
    np.testing.assert_allclose(potentials, alone, rtol=1e-6)
    assert int(annealing.taken) == 15 and not bool(single.unfinished)


def test_a_pass_sees_the_data_at_the_temperature_of_the_annealing() -> None:
    loop, annealing, theta = loop_of(every=3, least=5)
    _, after_one, info = loop.passed(annealing, theta)
    model = loop.cascade.at(annealing.t)
    data_noised = model.noised(loop.data, loop.noise)
    alone, em = loop.em_step(theta, model, data_noised, annealing.key)
    np.testing.assert_allclose(leaves(after_one), leaves(alone), rtol=1e-12)
    np.testing.assert_allclose(info.em.potential, em.potential, rtol=1e-12)
    assert not bool(info.evaluated.made)


def test_a_fit_of_fewer_levels_than_the_truth_is_finished(tmp_path: Path) -> None:
    settings = Settings(name="a flat fit", ks=(3, 3), d=4, n=50, sigma=0.05, levels=1, atoms=5)
    drawn, store = Scene.drawn(settings), Store(tmp_path)
    flat = Model.geometric(settings.fitted, drawn.cascade.law, dtype=jnp.float32)
    x = Point(Coordinates.centred(settings.fitted, settings.atoms, settings.d, jnp.float32))
    evaluate = Evaluation(Whole(), (drawn.truth, drawn.cascade))
    annealing = Annealing.begun(x, jx.key(0), Cooling(1.0, 0.05), Rest(), 0)
    with Log.opened(store, settings, drawn) as log:
        log.finished(x, flat, drawn, evaluate, annealing)
    assert settings.fitted == 1 and dataclasses.replace(settings, levels=0).fitted == 2
    kept = np.load(store.folder(log.run_id) / "final.npz")
    assert sorted(kept.files) == ["atoms_0", "weights_0"]
    (run,) = store.runs()
    assert run["status"] == "done"


def test_a_bare_pass_sees_the_data_as_they_are() -> None:
    loop, annealing, theta = loop_of(every=3, least=5)
    bare = dataclasses.replace(loop, bare=True)
    _, after_one, info = bare.passed(annealing, theta)
    model = loop.cascade.at(annealing.t)
    alone, em = loop.em_step(theta, model, loop.data.values, annealing.key)
    np.testing.assert_allclose(leaves(after_one), leaves(alone), rtol=1e-12)
    np.testing.assert_allclose(info.em.potential, em.potential, rtol=1e-12)
    assert not np.allclose(leaves(after_one), leaves(loop.passed(annealing, theta)[1]))


def test_an_exact_truth_has_every_level_at_its_budget():
    """With ``--exact`` the mean of every level of the truth is the origin and its mean
    square one, under its weights; without, the scene is the one the seed gave before."""
    told = Settings(name="exact budgets", ks=(4, 3), d=6, n=40, sigma=0.01)
    exact = Scene.drawn(dataclasses.replace(told, exact=True))
    for level in exact.truth.value.levels:
        weights = np.exp(np.asarray(level.logits.log_weights()))[:, None]
        shifts = np.asarray(level.atoms.rows())[:, :, 0]
        np.testing.assert_allclose(np.sum(weights * shifts, axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(np.sum(weights * shifts**2), 1.0, rtol=1e-5)
    alone = Scene.drawn(dataclasses.replace(told, ks=(1, 4), exact=True)).truth.value.levels
    np.testing.assert_array_equal(np.asarray(alone.first.atoms.rows()), 0.0)
    with pytest.raises(SystemExit):
        dataclasses.replace(told, exact=True, affine=True, equal_weights=True).checked()
    with pytest.raises(SystemExit):
        dataclasses.replace(told, no_scales=True, budget=True).checked()
