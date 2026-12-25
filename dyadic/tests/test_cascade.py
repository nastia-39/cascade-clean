"""A cascade of several levels: its lengths, its E-step through prefixes, the block of every
atom, how its paths are judged, and a run of three levels from its command line."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float

from cascade.record.frames import Frames, Law, Tree
from cascade.record.store import Store
from dyadic.__main__ import main
from dyadic.data import Batches
from dyadic.em.blocks import Blocks
from dyadic.em.expectation import Direct
from dyadic.em.paths import Chosen, PathMoments
from dyadic.em.step import Step
from dyadic.given import Given
from dyadic.model.cascade import Cascade, scale
from dyadic.model.kernel import Gaussian
from dyadic.model.lengths import Lengths
from dyadic.model.maps import Maps
from dyadic.model.particles import Particles
from dyadic.model.prior import Prior
from dyadic.numbers import identity, product, real, reals, zeros
from dyadic.record import Lines, Row, Stored
from dyadic.scene.score import Arrived, Score
from dyadic.scene.start import plenty
from dyadic.scene.target import Scene
from dyadic.settings import Settings

BUDGET = 1e9
WIDE = 3
KERNELS = (Gaussian.of(0.5), Gaussian.of(0.2), Gaussian.of(0.09))
GAMMA, LAMBDA, A = 1.3, 3.0, 1.7


@pytest.fixture(scope="module")
def deep() -> Scene:
    """A truth of three levels, 4 atoms in each, in 3 dimensions: 64 endpoints."""
    return Scene.drawn(jax.random.key(1), 4, WIDE, 300, 200, 0.3, 3)


@pytest.fixture(scope="module")
def point(deep: Scene) -> Cascade:
    """A cascade near the truth of ``deep``: 5 shifts, 3 maps and 4 maps, of uneven weights."""
    truth, keys = deep.target.levels, jax.random.split(jax.random.key(5), 4)
    assert truth is not None
    near = truth.shifts.positions[:1] + 0.3 * jax.random.normal(keys[0], (1, WIDE), jnp.float32)
    shifts = jnp.concatenate([truth.shifts.positions, near])
    first = (
        truth.maps[0].matrices + 0.2 * jax.random.normal(keys[1], (4, WIDE, WIDE), jnp.float32)
    )[:3]
    second = truth.maps[1].matrices + 0.2 * jax.random.normal(keys[2], (4, WIDE, WIDE), jnp.float32)
    weights = jax.random.dirichlet(keys[3], zeros(5) + 3.0).astype(jnp.float32)
    return Cascade(
        Particles.weighing(shifts, weights),
        (
            Maps(first, jnp.log(reals(0.5, 0.2, 0.3))),
            Maps(second, jnp.log(reals(0.3, 0.2, 0.4, 0.1))),
        ),
    )


def every(deep: Scene, prefixes: int = 100) -> Chosen:
    """The E-step on the data of ``deep``, through every prefix unless fewer are asked."""
    return Chosen(Batches.cut(deep.data, 128), KERNELS, prefixes)


def aim() -> Blocks:
    return Blocks(KERNELS[-1], Prior.of(GAMMA, A), Prior.of(LAMBDA, A))


def test_the_lengths_of_the_data() -> None:
    data = jnp.stack([reals(3.0, 0.0), reals(-3.0, 0.0), reals(0.0, 4.0), reals(0.0, -4.0)])
    lengths = Lengths.of(data, 20, 1.0 / 3.0)
    assert lengths.square == pytest.approx(12.5) and lengths.dimension == 2
    assert lengths.variance(0) == pytest.approx(12.5 / (6.0 * math.log(20.0)))
    assert lengths.variance(2) == pytest.approx(lengths.variance(0) / 16.0)
    assert lengths.spread == pytest.approx(2.5) and lengths.of_shifts == pytest.approx(0.16)
    assert lengths.of_maps == 2.0 and plenty(20) == 600 and plenty(100) == 4606


def test_a_truth_of_three_levels(deep: Scene) -> None:
    truth = deep.target.levels
    assert truth is not None and truth.depth == 2 and deep.target.particles.count == 64
    shift, first, second = (
        truth.shifts.positions[2],
        truth.maps[0].matrices[1],
        truth.maps[1].matrices[3],
    )
    state = shift + scale(1) * first @ shift
    end = state + scale(2) * second @ state
    np.testing.assert_allclose(deep.target.particles.positions[(2 * 4 + 1) * 4 + 3], end, atol=1e-5)
    np.testing.assert_allclose(deep.target.particles.weights, 1.0 / 64.0, rtol=1e-5)
    flat = Scene.drawn(jax.random.key(3), 5, 4, 400, 300, 0.3)
    assert flat.target.levels is None and flat.target.particles.count == 5


def test_every_path_is_the_mixture_of_the_endpoints(deep: Scene, point: Cascade) -> None:
    """Through every prefix the E-step is that of the flat mixture of the endpoints."""
    moments = every(deep)(point)
    flat = Direct(Batches.cut(deep.data, 128), KERNELS[-1])(point.endpoints)
    assert float(moments.excess) == pytest.approx(float(flat.excess), rel=1e-5)
    held = flat.held.reshape(5, 3, 4)
    np.testing.assert_allclose(moments.held, held.sum((1, 2)), atol=1e-3)
    np.testing.assert_allclose(moments.maps[0].held, held.sum((0, 2)), atol=1e-3)
    np.testing.assert_allclose(moments.maps[1].held, held.sum((0, 1)), atol=1e-3)
    assert int(moments.count) == 300
    two = Cascade(point.shifts, point.maps[:1])
    shallow = Chosen(Batches.cut(deep.data, 128), KERNELS[:2], 100)(two)
    level = Direct(Batches.cut(deep.data, 128), KERNELS[1])(two.endpoints)
    assert float(shallow.excess) == pytest.approx(float(level.excess), rel=1e-5)


def test_fewer_prefixes_hold_no_more(deep: Scene, point: Cascade) -> None:
    whole, few = every(deep)(point), every(deep, 2)(point)
    assert float(few.excess) < float(whole.excess) - 1.0
    assert float(jnp.sum(few.held)) == pytest.approx(300.0, rel=1e-4)


def written(
    deep: Scene,
    shifts: Float[Array, "Q D"],
    first: Float[Array, "R D D"],
    second: Float[Array, "S D D"],
    logits: tuple[Float[Array, " Q"], Float[Array, " R"], Float[Array, " S"]],
) -> Float[Array, ""]:
    """``F`` written out over every path, less ``N H``."""
    logs = [one - jax.nn.logsumexp(one) for one in logits]
    ends = shifts[:, None, :] + scale(1) * product("kab,jb->jka", first, shifts)
    ends = ends[:, :, None, :] + scale(2) * product("mab,jkb->jkma", second, ends)
    away = jnp.sum((deep.data[:, None, None, None, :] - ends[None]) ** 2, axis=-1)
    weights = logs[0][:, None, None] + logs[1][None, :, None] + logs[2][None, None, :]
    scores = weights[None] + 0.5 * WIDE - away / (2.0 * float(KERNELS[-1].variance))
    like = jnp.sum(jax.nn.logsumexp(scores.reshape(scores.shape[0], -1), axis=1))
    priors = 0.5 * GAMMA * jnp.sum(shifts**2) + 0.5 * LAMBDA * (
        jnp.sum(first**2) + jnp.sum(second**2)
    )
    return -like + priors - (A - 1.0) * (jnp.sum(logs[0]) + jnp.sum(logs[1]) + jnp.sum(logs[2]))


type Logits = tuple[Float[Array, " Q"], Float[Array, " R"], Float[Array, " S"]]
type Slopes = tuple[Float[Array, "Q D"], Float[Array, "R D D"], Float[Array, "S D D"], Logits]


def sloped(
    deep: Scene,
    shifts: Float[Array, "Q D"],
    first: Float[Array, "R D D"],
    second: Float[Array, "S D D"],
    logits: Logits,
) -> Slopes:
    """The slope of ``written`` in every atom and in the logits of every level."""
    slopes = jax.grad(written, argnums=(1, 2, 3, 4))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return slopes(deep, shifts, first, second, logits)  # pyright: ignore[reportUnknownVariableType]


def test_the_slope_is_the_block_times_the_way_to_the_best(deep: Scene, point: Cascade) -> None:
    """For a shift, a map before the last level and a map of the last: the slope of ``F``
    in the atom is its block times how far the atom is from its best, and the slope in the
    logits of a level is that of its M-step."""
    moments: PathMoments = every(deep)(point)
    best, variance = aim().best(point, moments), float(KERNELS[-1].variance)
    shifts, first, second = point.shifts.positions, point.maps[0].matrices, point.maps[1].matrices
    logits = (point.shifts.logits, point.maps[0].logits, point.maps[1].logits)
    value = written(deep, shifts, first, second, logits)
    assert float(value) == pytest.approx(float(aim().potential(point, moments)), rel=1e-5)
    slopes = sloped(deep, shifts, first, second, logits)
    eye = identity(WIDE)
    of_shift = moments.block / variance + GAMMA * eye
    np.testing.assert_allclose(
        slopes[0], product("jab,jb->ja", of_shift, shifts - best.shifts.positions), atol=2e-2
    )
    inner = (scale(1) ** 2 / variance) * moments.maps[0].block + LAMBDA * identity(WIDE**2)
    way = (first - best.maps[0].matrices).reshape(3, WIDE**2)
    np.testing.assert_allclose(
        slopes[1], product("kij,kj->ki", inner, way).reshape(3, WIDE, WIDE), atol=2e-2
    )
    last = (scale(2) ** 2 / variance) * moments.maps[1].block + LAMBDA * eye
    np.testing.assert_allclose(
        slopes[2], product("kab,kbc->kac", second - best.maps[1].matrices, last), atol=2e-2
    )
    assert float(jnp.max(jnp.abs(slopes[0]))) > 50.0 and float(jnp.max(jnp.abs(slopes[1]))) > 50.0
    levels = (
        (point.shifts, best.shifts),
        (point.maps[0], best.maps[0]),
        (point.maps[1], best.maps[1]),
    )
    for slope, (here, there) in zip(slopes[3], levels, strict=True):
        mass = 300.0 + here.count * (A - 1.0)
        np.testing.assert_allclose(slope, mass * (here.weights - there.weights), atol=2e-3)


def test_an_atom_that_holds_nothing_goes_to_its_prior(deep: Scene, point: Cascade) -> None:
    logits = point.maps[0].logits.at[1].set(-jnp.inf)
    without = Cascade(point.shifts, (Maps(point.maps[0].matrices, logits), point.maps[1]))
    best = aim().best(without, every(deep)(without))
    np.testing.assert_allclose(best.maps[0].matrices[1], 0.0, atol=1e-6)
    assert float(jnp.max(jnp.abs(best.maps[0].matrices[0]))) > 0.05


def test_steps_at_half_the_way_go_down(deep: Scene, point: Cascade) -> None:
    """From this point on this scene; at the whole way the potential of three levels moved
    together does rise, which is why nothing is claimed of it."""
    step, at, values = Step(every(deep), aim(), real(0.5)), point, list[float]()
    for _ in range(60):
        at, info = step(at)
        values.append(float(info.potential))
    rises = np.diff(np.asarray(values))
    assert values[-1] < values[0] - 100.0 and float(rises.max()) < 1e-4 * abs(values[-1])


def test_the_paths_that_arrive(deep: Scene) -> None:
    truth = deep.target.levels
    assert truth is not None
    arrived = Arrived.of(deep, KERNELS, 100, 4, BUDGET)
    assert int(arrived.found(truth)) == 64
    away = Cascade(Particles(truth.shifts.positions + 5.0, truth.shifts.logits), truth.maps)
    assert int(arrived.found(away)) == 0
    # two shifts at one place make two paths of one endpoint: their weights count together
    twice = jnp.concatenate([truth.shifts.positions, truth.shifts.positions[:1]])
    shared = reals(0.125, 0.25, 0.25, 0.25, 0.125)
    assert int(arrived.found(Cascade(Particles.weighing(twice, shared), truth.maps))) == 64
    # a path is to weigh a datum, 1/300, with those that end where it does: the 16 of a
    # shift too light are found only where a path of another shift ends as near
    light = Particles.weighing(truth.shifts.positions, reals(0.001, 0.333, 0.333, 0.333))
    assert 48 <= int(arrived.found(Cascade(light, truth.maps))) < 64
    score = Score.through(deep, KERNELS[:2] + (deep.target.kernel,), 100, 4, BUDGET)
    assert abs(score.divergence(truth)) < 1e-4


def test_the_maps_of_a_cascade_are_kept(tmp_path: Path, point: Cascade) -> None:
    row = Row(73, 0.09, 3.25, 90.0, 2.125, 2.0, 5, 5.5, 2, 3.5)
    with Lines.opened(tmp_path / "fit", {}) as lines:
        lines.row(row, point)
        lines.finished(row, point, True)
    final = np.load(tmp_path / "fit" / "final.npz")
    assert final["positions"].shape == (5, 3) and final["maps_1"].shape == (3, 3, 3)
    assert final["maps_2"].shape == (4, 3, 3) and final["map_weights_2"].sum() == pytest.approx(1.0)


def test_every_level_of_a_cascade_is_kept_for_the_board(
    tmp_path: Path, deep: Scene, point: Cascade
) -> None:
    """In the store a fit of three levels has every level as affine rules, a level not yet
    opened as the one atom that moves nothing; and the board's own tree of what is kept
    ends where the cascade does."""
    store = Store(tmp_path)
    told = "--name why --k 4 --d 3 --n 300 --held 200 --sigma 0.3 --seed 1 --levels 3 --stages 3"
    settings = Settings.parsed([*told.split(), "--particles", "5", "--theta2", "0.3333"])
    rows = [
        Row(10, 0.5, 3.5, 100.0, 2.5, 2.0, 3, 4.5),
        Row(20, 0.2, 3.25, 90.0, 2.25, 2.0, 9, 4.5, 1, 2.5),
        Row(30, 0.09, 3.0, 80.0, 2.125, 2.0, 40, 4.5, 2, 3.5),
    ]
    with Stored.opened(store, settings, deep, Given.of(settings, deep)) as stored:
        stored.row(rows[0], point.shifts)
        stored.row(rows[1], Cascade(point.shifts, point.maps[:1]))
        stored.row(rows[2], point)
        stored.finished(rows[2], point, True)
    run = store.run(stored.run_id)
    assert run is not None and run["status"] == "done"
    params = run["params"]
    assert (params["L"], params["levels"], params["scales"]) == (3, 3, [1.0, 0.5, 0.25])
    assert params["affine"] is True and params["ks"] == [4, 4, 4]
    assert params["temperature"] == pytest.approx(Given.of(settings, deep).variances[2])
    steps = store.steps(stored.run_id)
    assert [step["alive"] for step in steps] == [[5, 1, 1], [5, 3, 1], [5, 3, 4]]
    assert [step["t"] for step in steps] == [0.5, 0.2, 0.09]
    results = {row["level"]: row for row in store.results(stored.run_id)}
    assert [(results[at]["alive"], results[at]["truth_atoms"]) for at in (0, 1, 2)] == [
        (5, 4),
        (3, 4),
        (4, 4),
    ]
    folder = store.folder(stored.run_id)
    seen = np.load(folder / "scene.npz")
    assert str(seen["group"]) == "affine" and seen["scales"].tolist() == [1.0, 0.5, 0.25]
    assert seen["atoms_0"].shape == (4, 12) and seen["atoms_2"].shape == (4, 12)
    early = np.load(folder / "000010.npz")
    assert early["atoms_1"].shape == (1, 12) and not early["atoms_1"].any()
    assert early["weights_2"].tolist() == [1.0]
    assert np.load(folder / "final.npz")["maps_2"].shape == (4, 3, 3)
    # the board reads it: three levels in every frame, and a tree that ends at the endpoints
    board = Frames(store)
    assert board.scene(stored.run_id)["levels"] == 3
    frames = board.frames(stored.run_id)
    assert len(frames) == 4 and all(len(frame["levels"]) == 3 for frame in frames)
    assert [len(level["p"]) for level in frames[0]["tree"]["levels"]] == [5, 5, 5]
    assert [len(level["p"]) for level in frames[2]["tree"]["levels"]] == [5, 15, 60]
    tree = Tree.of(Law.read(folder / "000030.npz"), [1.0, 0.5, 0.25], np.zeros(3), 10_000)
    ends, held = tree.levels[-1]["x"], tree.levels[-1]["w"]
    truly = np.asarray(point.endpoints.positions, float)
    away = np.linalg.norm(truly[:, None, :] - ends[None, :, :], axis=-1)
    nearest = away.argmin(axis=1)
    assert sorted(nearest.tolist()) == list(range(60)) and away.min(axis=1).max() < 1e-5
    np.testing.assert_allclose(held[nearest], np.asarray(point.endpoints.weights), rtol=1e-4)
    # a slot of no weight is kept, and is not alive
    logits = point.maps[1].logits.at[2].set(-jnp.inf)
    fewer = Cascade(point.shifts, (point.maps[0], Maps(point.maps[1].matrices, logits)))
    with Stored.opened(store, settings, deep, Given.of(settings, deep)) as again:
        again.row(rows[2], fewer)
    assert store.steps(again.run_id)[0]["alive"] == [5, 3, 3]
    assert np.load(store.folder(again.run_id) / "000030.npz")["atoms_2"].shape == (4, 12)


def test_a_truth_of_fewer_levels_than_the_fit_is_kept_with_as_many(tmp_path: Path) -> None:
    flat = Scene.drawn(jax.random.key(3), 5, 4, 400, 300, 0.3)
    told = "--name why --k 5 --d 4 --n 400 --held 300 --sigma 0.3 --seed 3 --stages 2"
    settings = Settings.parsed([*told.split(), "--particles", "6", "--theta2", "0.3333"])
    store = Store(tmp_path)
    with Stored.opened(store, settings, flat, Given.of(settings, flat)) as stored:
        pass
    seen = np.load(store.folder(stored.run_id) / "scene.npz")
    assert seen["atoms_0"].shape == (5, 20) and seen["atoms_1"].shape == (1, 20)
    assert seen["weights_1"].tolist() == [1.0] and seen["scales"].tolist() == [1.0, 0.5]
    assert Frames(store).scene(stored.run_id)["levels"] == 2


def test_three_levels_from_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "run"
    told = "--name why --k 3 --d 3 --levels 3 --stages 3 --theta2 0.333 --n 600 --held 200"
    more = "--sigma 0.05 --pace 0.5 --every 20 --most 200 --record lines --out"
    monkeypatch.setattr(sys, "argv", ["dyadic", *told.split(), *more.split(), str(folder)])
    main()
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    assert sorted({row["level"] for row in rows}) == [0, 1, 2]
    kernels = [next(row["variance"] for row in rows if row["level"] == level) for level in range(3)]
    assert kernels[1] == pytest.approx(kernels[0] / 4.0) and kernels[2] == pytest.approx(
        kernels[0] / 16.0
    )
    assert [row["step"] for row in rows] == sorted(row["step"] for row in rows)
    assert all(math.isfinite(row["nll"]) and math.isfinite(row["held"]) for row in rows)
    final = np.load(folder / "final.npz")
    assert final["positions"].shape == (33, 3) and final["maps_2"].shape == (33, 3, 3)
    settings = json.loads((folder / "settings.json").read_text())
    assert settings["particles"] == 33 and len(settings["t"]) == 3
    assert json.loads((folder / "ended.json").read_text())["status"] == "done"
