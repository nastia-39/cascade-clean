"""What is kept of a fit, the settings, and a run from its command line."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cascade.record.store import Store
from dyadic.__main__ import main
from dyadic.given import Given
from dyadic.model.particles import Particles
from dyadic.numbers import zeros
from dyadic.record import Lines, Row, Stored
from dyadic.scene.target import Scene
from dyadic.settings import Settings

PARTICLES = Particles.even(zeros(9, 4) + 2.0)


def read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def test_a_fit_is_kept_in_its_folder(tmp_path: Path) -> None:
    folder = tmp_path / "a" / "fit"
    rows = [
        Row(50, 0.09, 3.5, 100.0, 2.5, 2.0, 3, 6.5),
        Row(73, 0.09, 3.25, 90.0, 2.125, 2.0, 5, 5.5),
    ]
    with Lines.opened(folder, {"k": 5}) as lines:
        for row in rows:
            lines.row(row, PARTICLES)
        lines.finished(rows[-1], PARTICLES, True)
    assert read(folder / "settings.json") == {"k": 5}
    kept = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    assert kept == [row.told for row in rows] and kept[1]["divergence"] == 0.125
    final = np.load(folder / "final.npz")
    assert final["positions"].shape == (9, 4) and final["weights"].sum() == pytest.approx(1.0)
    ended = read(folder / "ended.json")
    assert ended["status"] == "done" and ended["settled"] is True and ended["step"] == 73
    with pytest.raises(FileExistsError):
        Lines.opened(folder, {})


def test_a_fit_left_by_an_error_is_kept_as_failed(tmp_path: Path) -> None:
    with pytest.raises(FloatingPointError), Lines.opened(tmp_path / "fit", {}) as lines:
        lines.row(Row(50, 0.09, 3.5, 100.0, 2.5, 2.0, 3, 6.5), PARTICLES)
        raise FloatingPointError("no number")
    ended = read(tmp_path / "fit" / "ended.json")
    assert ended["status"] == "failed" and "no number" in str(ended["error"])


def test_the_settings_of_a_command_line() -> None:
    plain = Settings.parsed(["--name", "why"])
    assert (plain.k, plain.d, plain.n, plain.sigma) == (20, 10, 2000, 0.2)
    assert plain.count == 60 and plain.variance == pytest.approx(0.04)
    assert (plain.pace, plain.gamma, plain.a, plain.start) == (0.1, 1.0, 1.0, "normal")
    assert (plain.record, plain.experiment, plain.label) == ("store", "", "")
    told = Settings.parsed(
        ["--name", "why", "--k", "7", "--particles", "30", "--width", "2", "--start-seed", "4"]
    )
    assert (told.count, told.start_seed) == (30, 4) and told.variance == pytest.approx(0.16)
    assert told.told["particles"] == 30 and told.told["t"] == pytest.approx(0.16)
    assert told.budget == 8.0 * 2**30
    by_lengths = Settings.parsed(["--name", "why", "--theta2", "0.3", "--stages", "3"])
    assert by_lengths.count == 600 and (by_lengths.levels, by_lengths.stages) == (1, 3)


@pytest.mark.parametrize(
    "given",
    [
        [],
        ["--name", "why", "--start", "elsewhere"],
        ["--name", "why", "--record", "nowhere"],
        ["--name", "why", "--experiment", "Not A Slug"],
        ["--name", "why", "--pace", "0"],
        ["--name", "why", "--k", "1"],
        ["--name", "why", "--start", "data", "--n", "50"],
        ["--name", "why", "--a", "0", "--n", "60"],
        ["--name", "why", "--stages", "0"],
        ["--name", "why", "--theta2", "-1"],
        ["--name", "why", "--stages", "2", "--gamma", "0"],
        ["--name", "why", "--stages", "3", "--d", "50", "--k", "100", "--theta2", "0.3"],
    ],
)
def test_settings_that_do_not_go_together_are_refused(given: list[str]) -> None:
    with pytest.raises(SystemExit):
        Settings.parsed(given)


def test_a_run_from_its_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "run"
    told = "--name why --k 4 --d 3 --n 300 --held 200 --sigma 0.1 --start data --pace 0.5"
    kept = ["--record", "lines", "--out", str(folder)]
    monkeypatch.setattr(sys, "argv", ["dyadic", *told.split(), *kept])
    main()
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    ended = read(folder / "ended.json")
    assert ended["status"] == "done" and ended["step"] == rows[-1]["step"]
    assert [row["step"] for row in rows[:-1]] == [50 * place for place in range(1, len(rows))]
    assert rows[-1]["nll"] < rows[0]["nll"] and np.load(folder / "final.npz")[
        "positions"
    ].shape == (6, 3)
    assert read(folder / "settings.json")["particles"] == 6


def test_a_fit_is_kept_in_the_store(tmp_path: Path, scene: Scene) -> None:
    """As a cascade of one level: the truth with the scene, the particles with every row."""
    store = Store(tmp_path)
    given = "--name why --k 5 --d 4 --n 400 --held 300 --sigma 0.3 --seed 3 --particles 9"
    settings = Settings.parsed([*given.split(), "--experiment", "a-test", "--label", "one"])
    rows = [
        Row(50, 0.09, 3.5, 100.0, 2.5, 2.0, 3, 6.5),
        Row(73, 0.09, 3.25, 90.0, 2.125, 2.0, 5, 5.5),
    ]
    with Stored.opened(store, settings, scene, Given.of(settings, scene)) as stored:
        for row in rows:
            stored.row(row, PARTICLES)
        stored.finished(rows[-1], PARTICLES, True)
    run = store.run(stored.run_id)
    assert run is not None and run["status"] == "done" and run["name"] == "why"
    told = run["params"]
    assert (told["ks"], told["d"], told["n"], told["atoms"], told["L"]) == ([5], 4, 400, 9, 1)
    assert told["temperature"] == pytest.approx(0.09) and told["scales"] == [1.0]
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
    assert seen["data"].shape == (400, 4) and seen["atoms_0"].shape == (5, 4)
    assert str(seen["group"]) == "translation"
    for file in ("000050.npz", "000073.npz", "final.npz"):
        held = np.load(folder / file)
        assert held["atoms_0"].shape == (9, 4) and held["weights_0"].sum() == pytest.approx(1.0)
    assert [run["id"] for run in store.experiment_runs("a-test")] == [stored.run_id]


def test_a_stored_fit_left_by_an_error_is_kept_as_failed(tmp_path: Path, scene: Scene) -> None:
    store, settings = Store(tmp_path), Settings.parsed(["--name", "why", "--k", "5", "--d", "4"])
    given = Given.of(settings, scene)
    with pytest.raises(FloatingPointError), Stored.opened(store, settings, scene, given) as stored:
        raise FloatingPointError("no number")
    run = store.run(stored.run_id)
    assert run is not None and run["status"] == "failed" and "no number" in run["error"]
