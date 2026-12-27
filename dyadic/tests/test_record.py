"""What is kept of a fit, the settings, and a run from its command line."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from cascade.record.frames import Frames
from cascade.record.store import Store
from dyadic.__main__ import main
from dyadic.given import Given
from dyadic.model.cascade import Cascade
from dyadic.model.level import Level
from dyadic.record import Lines, Row, Stored
from dyadic.scene.target import Scene
from dyadic.settings import Settings
from dyadic.tests.conftest import BASIS, FIELD, begun

AT = begun()
"""A cascade of one level, 9 atoms in 4 dimensions on two orders."""

ROWS = [Row(50, 0.09, 3.5, 100.0, 2.5, 2.0, 3), Row(73, 0.09, 3.25, 90.0, 2.125, 2.0, 5)]


def read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def test_a_fit_is_kept_in_its_folder(tmp_path: Path) -> None:
    folder = tmp_path / "a" / "fit"
    with Lines.opened(folder, {"k": 5}) as lines:
        for row in ROWS:
            lines.row(row, AT)
        lines.finished(ROWS[-1], AT, True)
    assert read(folder / "settings.json") == {"k": 5}
    kept = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    assert kept == [row.told for row in ROWS] and kept[1]["divergence"] == 0.125
    final = np.load(folder / "final.npz")
    assert final["logits_0"].shape == (9, 4) and final["moves_0"].shape == (9, 5, 4)
    np.testing.assert_array_equal(final["moves_0"], np.asarray(AT.levels[0].moves))
    ended = read(folder / "ended.json")
    assert ended["status"] == "done" and ended["settled"] is True and ended["step"] == 73
    with pytest.raises(FileExistsError):
        Lines.opened(folder, {})


def test_a_fit_left_by_an_error_is_kept_as_failed(tmp_path: Path) -> None:
    with pytest.raises(FloatingPointError), Lines.opened(tmp_path / "fit", {}) as lines:
        lines.row(ROWS[0], AT)
        raise FloatingPointError("no number")
    ended = read(tmp_path / "fit" / "ended.json")
    assert ended["status"] == "failed" and "no number" in str(ended["error"])


def test_the_settings_of_a_command_line() -> None:
    plain = Settings.parsed(["--name", "why"])
    assert (plain.k, plain.d, plain.n, plain.sigma) == (20, 10, 2000, 0.2)
    assert plain.count == 600
    assert (plain.pace, plain.orders, plain.logit_orders, plain.length) == (0.1, 2, 0, 0.0)
    assert plain.reach == pytest.approx(2.0 * 10.0**0.5)
    assert (plain.of_moves.count, plain.of_logits.count) == (11, 10)
    assert float(plain.of_moves.length) == pytest.approx(plain.reach)
    assert (plain.record, plain.experiment, plain.label) == ("store", "", "")
    told = Settings.parsed(["--name", "why", "--k", "7", "--particles", "30", "--start-seed", "4"])
    assert (told.count, told.start_seed) == (30, 4) and told.told["particles"] == 30
    assert told.told["logit_orders"] == 2 and told.told["length"] == pytest.approx(plain.reach)
    assert told.budget == 8.0 * 2**30
    fields = Settings.parsed(
        ["--name", "why", "--orders", "3", "--logit-orders", "1", "--length", "5"]
    )
    assert (fields.of_moves.count, fields.of_logits.count, fields.reach) == (66, 0, 5.0)
    staged = Settings.parsed(["--name", "why", "--stages", "3"])
    assert staged.count == 600 and (staged.levels, staged.stages) == (1, 3)
    given = Given.of(staged)
    middle = 10.0 / (4.0 * math.log(20.0))
    assert given.variances[0] == pytest.approx(middle) and given.variances[1] < middle / 4.0
    assert given.spreads == pytest.approx([0.3038, 0.0750, 0.0187], abs=2e-4)
    assert given.told == {"t": given.variances, "below": list(given.spreads)}
    low = Given.of(Settings.parsed(["--name", "why", "--d", "2"]))
    assert low.variances == pytest.approx(list(low.spreads))


@pytest.mark.parametrize(
    "given",
    [
        [],
        ["--name", "why", "--record", "nowhere"],
        ["--name", "why", "--experiment", "Not A Slug"],
        ["--name", "why", "--pace", "0"],
        ["--name", "why", "--pace", "1.5"],
        ["--name", "why", "--k", "1"],
        ["--name", "why", "--stages", "0"],
        ["--name", "why", "--orders", "0"],
        ["--name", "why", "--length", "-1"],
        ["--name", "why", "--stages", "3", "--d", "50", "--k", "100"],
    ],
)
def test_settings_that_do_not_go_together_are_refused(given: list[str]) -> None:
    with pytest.raises(SystemExit):
        Settings.parsed(given)


def test_a_run_from_its_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "run"
    told = "--name why --k 4 --d 3 --n 300 --held 200 --sigma 0.1 --pace 0.5"
    kept = ["--record", "lines", "--out", str(folder)]
    monkeypatch.setattr(sys, "argv", ["dyadic", *told.split(), *kept])
    main()
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    ended = read(folder / "ended.json")
    assert ended["status"] == "done" and ended["step"] == rows[-1]["step"]
    assert [row["step"] for row in rows[:-1]] == [50 * place for place in range(len(rows) - 1)]
    assert rows[-1]["nll"] < rows[0]["nll"] and all(row["level"] == 0 for row in rows)
    final = np.load(folder / "final.npz")
    assert final["moves_0"].shape == (56, 4, 3) and final["logits_0"].shape == (56, 3)
    settings = read(folder / "settings.json")
    assert settings["particles"] == 56 and settings["length"] == pytest.approx(2.0 * 3.0**0.5)


def test_two_levels_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A truth of two levels fitted a level at a time, each under the kernel of what lies
    below it."""
    folder = tmp_path / "run"
    told = (
        "--name why --k 3 --d 3 --n 300 --held 200 --sigma 0.05 --levels 2 --stages 2 "
        "--pace 0.3 --particles 12 --most 150"
    )
    kept = ["--record", "lines", "--out", str(folder)]
    monkeypatch.setattr(sys, "argv", ["dyadic", *told.split(), *kept])
    main()
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    levels = [row["level"] for row in rows]
    assert levels == sorted(levels) and set(levels) == {0, 1}
    steps = [row["step"] for row in rows]
    first = [row for row in rows if row["level"] == 0]
    second = [row for row in rows if row["level"] == 1]
    assert steps == sorted(steps) and len(set(steps)) == len(steps) - 1
    assert first[0]["step"] == 0 and second[0]["step"] == first[-1]["step"]
    assert second[0]["variance"] == pytest.approx(first[0]["variance"] / 4.0, rel=0.05)
    assert first[-1]["nll"] < first[0]["nll"] and second[-1]["nll"] < second[0]["nll"]
    assert all(np.isfinite(row["held"]) for row in rows)
    final = np.load(folder / "final.npz")
    assert final["moves_0"].shape == (12, 4, 3) and final["moves_1"].shape == (12, 4, 3)
    assert read(folder / "ended.json")["status"] == "done"


def test_a_fit_goes_on_after_its_last_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``--after`` no level is opened once the last is settled: the fit goes on from
    where it is, under a kernel a quarter of the one before or near it."""
    folder = tmp_path / "run"
    told = (
        "--name why --k 3 --d 3 --n 300 --held 200 --sigma 0.05 --levels 2 --stages 2 "
        "--after 2 --pace 0.3 --particles 12 --most 100"
    )
    kept = ["--record", "lines", "--out", str(folder)]
    monkeypatch.setattr(sys, "argv", ["dyadic", *told.split(), *kept])
    main()
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    assert {row["level"] for row in rows} == {0, 1}
    kernels = sorted({row["variance"] for row in rows}, reverse=True)
    assert len(kernels) == 4
    assert kernels[2] == pytest.approx(kernels[1] / 4.0, rel=0.1)
    assert kernels[3] == pytest.approx(kernels[2] / 4.0, rel=0.1)
    given = Given.of(Settings.parsed(told.split()))
    assert kernels == pytest.approx(given.variances) and len(given.spreads) == 4
    later = [row for row in rows if row["variance"] == kernels[2]]
    before = [row for row in rows if row["variance"] == kernels[1]]
    assert later[0]["step"] == before[-1]["step"]
    final = np.load(folder / "final.npz")
    assert set(final.files) == {
        f"{part}_{place}" for part in ("logits", "masses", "moves") for place in (0, 1)
    }
    assert read(folder / "ended.json")["status"] == "done"


def stored_scene(settings: Settings) -> Scene:
    """The scene of ``settings``, as a run draws it."""
    return Scene.drawn(
        jax.random.key(settings.seed),
        settings.k,
        settings.d,
        settings.n,
        settings.held,
        settings.sigma,
        settings.levels,
        settings.of_logits,
        settings.of_moves,
    )


def test_a_fit_is_kept_in_the_store(tmp_path: Path) -> None:
    """The truth with the scene, the cascade with every row: an atom as the coefficients of
    its logit and then of its move, and the atoms of a level as weighing the same."""
    store = Store(tmp_path)
    given = "--name why --k 5 --d 4 --n 400 --held 300 --sigma 0.3 --seed 3 --particles 9"
    settings = Settings.parsed([*given.split(), "--experiment", "a-test", "--label", "one"])
    scene = stored_scene(settings)
    with Stored.opened(store, settings, scene, Given.of(settings)) as stored:
        for row in ROWS:
            stored.row(row, AT)
        stored.finished(ROWS[-1], AT, True)
    run = store.run(stored.run_id)
    assert run is not None and run["status"] == "done" and run["name"] == "why"
    told = run["params"]
    assert (told["ks"], told["d"], told["n"], told["atoms"], told["L"]) == ([5], 4, 400, 9, 1)
    assert told["temperature"] == pytest.approx(4.0 / (4.0 * math.log(5.0))) and told["scales"] == [
        1.0
    ]
    assert (told["orders"], told["logit_orders"], told["length"]) == (2, 2, 4.0)
    assert told["fields"] is True and told["affine"] is False
    steps = store.steps(stored.run_id)
    assert [step["seq"] for step in steps] == [50, 73]
    assert (steps[1]["nll"], steps[1]["eval_nll"], steps[1]["eval_target_nll"]) == (
        3.25,
        2.125,
        2.0,
    )
    assert steps[0]["t"] == pytest.approx(0.09) and steps[0]["alive"] == [9]
    end = [row for row in store.results(stored.run_id) if row["level"] == -1][0]
    assert end["kl"] == pytest.approx(0.125) and end["kl_se"] is None
    assert (end["alive"], end["truth_atoms"]) == (9, 5)
    folder = store.folder(stored.run_id)
    seen = np.load(folder / "scene.npz")
    truth = scene.target.levels
    assert truth is not None
    assert seen["data"].shape == (400, 4) and seen["atoms_0"].shape == (5, 5 + 5 * 4)
    assert str(seen["group"]) == "fields" and float(seen["length"]) == 4.0
    assert (int(seen["orders"]), int(seen["logit_orders"])) == (2, 2)
    np.testing.assert_allclose(seen["weights_0"], 0.2)
    assert not seen["atoms_0"][:, 0].any()
    np.testing.assert_array_equal(seen["atoms_0"][:, 1:5], np.asarray(truth.levels[0].logits))
    np.testing.assert_array_equal(
        seen["atoms_0"][:, 5:], np.asarray(truth.levels[0].moves).reshape(5, 20)
    )
    for file in ("000050.npz", "000073.npz", "final.npz"):
        held = np.load(folder / file)
        assert held["atoms_0"].shape == (9, 25)
        np.testing.assert_allclose(held["weights_0"], 1.0 / 9.0)
        np.testing.assert_array_equal(held["atoms_0"][:, 1:5], np.asarray(AT.levels[0].logits))
        np.testing.assert_array_equal(
            held["atoms_0"][:, 5:], np.asarray(AT.levels[0].moves).reshape(9, 20)
        )
    assert np.load(folder / "final.npz")["moves_0"].shape == (9, 5, 4)
    assert [run["id"] for run in store.experiment_runs("a-test")] == [stored.run_id]


def test_a_level_not_yet_opened_is_kept_as_one_atom(tmp_path: Path) -> None:
    """A fit of three levels and a truth of two: every row and the truth are kept with
    three levels, a level one of them has not as the one atom of no coefficient."""
    store = Store(tmp_path)
    given = "--name why --k 5 --d 4 --n 400 --held 300 --sigma 0.3 --particles 9"
    settings = Settings.parsed([*given.split(), "--levels", "2", "--stages", "3"])
    scene = stored_scene(settings)
    two = AT.opened(Level.drawn(jax.random.key(8), 9, FIELD, BASIS))
    with Stored.opened(store, settings, scene, Given.of(settings)) as stored:
        stored.row(ROWS[0], AT)
        stored.row(ROWS[1], two)
        stored.finished(ROWS[1], two, False)
    assert isinstance(two, Cascade) and stored.levels == 3 and stored.means == (5, 5, 1)
    assert [step["alive"] for step in store.steps(stored.run_id)] == [[9, 1, 1], [9, 9, 1]]
    folder = store.folder(stored.run_id)
    seen = np.load(folder / "scene.npz")
    np.testing.assert_allclose(seen["scales"], [1.0, 0.5, 0.25])
    assert seen["atoms_1"].shape == (5, 25) and seen["atoms_2"].shape == (1, 25)
    assert not seen["atoms_2"].any() and seen["weights_2"].tolist() == [1.0]
    first = np.load(folder / "000050.npz")
    assert first["atoms_1"].shape == (1, 25) and not first["atoms_1"].any()
    second = np.load(folder / "000073.npz")
    assert second["atoms_1"].shape == (9, 25) and second["atoms_2"].shape == (1, 25)


def test_a_stored_fit_left_by_an_error_is_kept_as_failed(tmp_path: Path) -> None:
    store, settings = Store(tmp_path), Settings.parsed(["--name", "why", "--k", "5", "--d", "4"])
    scene = stored_scene(settings)
    given = Given.of(settings)
    with pytest.raises(FloatingPointError), Stored.opened(store, settings, scene, given) as stored:
        raise FloatingPointError("no number")
    run = store.run(stored.run_id)
    assert run is not None and run["status"] == "failed" and "no number" in run["error"]


def test_the_board_draws_a_stored_fit(tmp_path: Path) -> None:
    """The frames of the board for a fit of fields: an atom is one point of its coordinates,
    matched to the truth's in the plane of its level, and the tree is the endpoints of the
    cascade with the weights of their paths."""
    store = Store(tmp_path)
    given = "--name why --k 5 --d 4 --n 400 --held 300 --sigma 0.3 --particles 9"
    settings = Settings.parsed([*given.split(), "--levels", "2", "--stages", "2"])
    scene = stored_scene(settings)
    truth = scene.target.levels
    assert truth is not None
    two = AT.opened(Level.drawn(jax.random.key(8), 9, FIELD, BASIS))
    with Stored.opened(store, settings, scene, Given.of(settings)) as stored:
        stored.row(ROWS[0], AT)
        stored.row(ROWS[1], two)
        stored.finished(ROWS[1], two, True)
    frames = Frames(store)
    seen = frames.scene(stored.run_id)
    assert (seen["group"], seen["levels"], seen["projected"]) == ("fields", 2, 4)
    first = seen["truth"][0]
    assert len(first["o"]) == 5 and first["n"] == [0, 1, 2, 3, 4] and max(first["e"]) == 0.0
    np.testing.assert_allclose(first["w"], 0.2)
    kept = frames._truth(stored.run_id)  # pyright: ignore[reportPrivateUsage]
    ends = truth.endpoints
    last = kept["tree"].levels[-1]
    order = np.lexsort(np.asarray(ends.positions).T)
    theirs = np.lexsort(last["x"].T)
    np.testing.assert_allclose(last["x"][theirs], np.asarray(ends.positions)[order], atol=1e-5)
    np.testing.assert_allclose(last["w"][theirs], np.asarray(ends.weights)[order], atol=1e-6)
    shown = frames.frames(stored.run_id)
    assert [frame["seq"] for frame in shown] == [50, 73, 74] and shown[-1]["final"]
    assert [len(level["w"]) for level in shown[0]["levels"]] == [9, 1]
    assert [len(level["w"]) for level in shown[1]["levels"]] == [9, 9]
    assert len(shown[1]["levels"][1]["o"]) == 9 and len(shown[1]["tree"]["levels"][1]["w"]) == 81
    again = np.asarray(two.endpoints.weights)
    np.testing.assert_allclose(sorted(shown[1]["tree"]["levels"][1]["w"]), sorted(again), atol=1e-4)
