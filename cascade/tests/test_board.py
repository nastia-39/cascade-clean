"""The server of the board (``cascade.board.server``): what the Elm app is told of the runs.
Run: python -m pytest cascade/tests/test_board.py -q"""

import json
import sqlite3
from pathlib import Path

import numpy as np

from cascade.board.server import Board
from cascade.record.store import Store

PARAMS = {
    "ks": [3, 3],
    "d": 4,
    "n": 50,
    "sigma": 0.05,
    "seed": 1,
    "atoms": 5,
    "defaults": {"atoms": 8},
}


def test_a_run_is_told_with_its_data_its_params_and_its_metrics(tmp_path: Path) -> None:
    store = Store(tmp_path)
    run_id = store.begin("a fit", PARAMS, {"data": np.zeros((1, 1))})
    store.step(run_id, 200, 0.5, 1.25, [5, 5], None, None, {})
    store.step(run_id, 400, 0.25, 1.0, [5, 4], 1.5, 0.75, {}, 0.125)
    board = Board(store)
    (run,) = json.loads(board.get("/api/runs").body)
    assert (run["id"], run["status"], run["elapsed"]) == (run_id, "running", None)
    assert run["data"] == {
        "ks": [3, 3],
        "d": 4,
        "n": 50,
        "law": "gaussian",
        "noise": 0.05,
        "affine": False,
        "equal_weights": False,
        "seed": 1,
    }
    assert run["params"] == ["Q5"]
    assert run["metrics"] == {
        "kl": None,
        "kl_se": None,
        "nll": 1.0,
        "held_out": 1.5,
        "truth": 0.75,
        "d_t": 0.125,
        "t": 0.25,
        "steps": 400,
    }
    one = json.loads(board.get(f"/api/run/{run_id}").body)
    assert one["run"] == run and one["levels"] == []
    assert [step["seq"] for step in one["steps"]] == [200, 400]
    assert one["steps"][1]["alive"] == [5, 4]
    assert [step["d_t"] for step in one["steps"]] == [None, 0.125]


def test_a_store_made_before_d_t_was_kept_is_read(tmp_path: Path) -> None:
    store = Store(tmp_path)
    run_id = store.begin("a fit", PARAMS, {"data": np.zeros((1, 1))})
    with sqlite3.connect(store.path) as db:
        db.execute("ALTER TABLE steps DROP COLUMN d_t")
    again = Store(tmp_path)
    again.step(run_id, 200, 0.5, 1.25, [5, 5], 1.5, 0.75, {}, 0.25)
    assert again.steps(run_id)[0]["d_t"] == 0.25 and again.ends()[run_id]["d_t"] == 0.25


def test_what_is_not_there_is_refused(tmp_path: Path) -> None:
    board = Board(Store(tmp_path))
    assert board.get("/api/run/nothing").status == 404
    assert board.get("/api/nothing").status == 404
    assert json.loads(board.get("/api/runs").body) == []
    assert board.get("/run/anything").kind.startswith("text/html")


def test_the_particles_of_a_run_are_its_endpoints_in_the_plane_of_the_data(tmp_path: Path) -> None:
    store = Store(tmp_path)
    data = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 2.0, 0.0], [4.0, 2.0, 0.0]])
    scene = {
        "data": data,
        "scales": np.array([0.5, 0.25]),
        "weights_0": np.array([0.5, 0.5]),
        "atoms_0": np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]]),
        "weights_1": np.array([0.5, 0.5]),
        "atoms_1": np.array([[0.0, 0.0, 0.0], [0.0, 8.0, 0.0]]),
    }
    run_id = store.begin("a fit", PARAMS, scene)
    fit = {"weights_0": np.array([0.75, 0.25, 0.0]), "atoms_0": np.array([[4.0, 2.0, 0.0]] * 3)}
    store.step(run_id, 200, 0.5, 1.25, [3], None, None, fit)
    moved = json.loads(Board(store).get(f"/api/motion/{run_id}").body)
    assert sorted(np.abs(moved["data"]).tolist()) == [[2.0, 1.0]] * 4
    truth = np.array(moved["truth"])
    assert sorted(np.abs(truth[:, :2]).tolist()) == [[2.0, 1.0]] * 4
    np.testing.assert_allclose(truth[:, 2], 0.25)
    (frame,) = moved["frames"]
    assert (frame["seq"], frame["t"]) == (200, 0.5)
    assert sorted(frame["dots"]) == [[0.0, 0.0, 0.25], [0.0, 0.0, 0.75]]
    assert Board(store).get("/api/motion/nothing").status == 404
