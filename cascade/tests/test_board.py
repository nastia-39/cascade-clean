"""The server of the board (``cascade.board.server``): what the Elm app is told of the runs.
Run: python -m pytest cascade/tests/test_board.py -q"""

import json
import sqlite3
from pathlib import Path
from typing import Any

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
    # a fit with no scales moves a state by its atoms as they are, whatever the scene's scales
    assert store.fitted_scales(run_id) is None
    told = {**PARAMS, "scales": [0.5, 0.25], "no_scales": True}
    bare = store.begin("a fit with no scales", told, scene)
    assert store.fitted_scales(bare) == [1.0, 1.0]
    assert store.fitted_scales(store.begin("one with", {**told, "no_scales": False}, scene)) == [
        0.5,
        0.25,
    ]
    unscaled = {"weights_0": fit["weights_0"], "atoms_0": np.array([[2.0, 1.0, 0.0]] * 3)}
    store.step(bare, 200, 0.5, 1.25, [3], None, None, unscaled)
    (frame,) = json.loads(Board(store).get(f"/api/motion/{bare}").body)["frames"]
    assert sorted(frame["dots"]) == [[0.0, 0.0, 0.25], [0.0, 0.0, 0.75]]


def test_a_chain_is_told_with_its_fits_and_where_each_was_begun(tmp_path: Path) -> None:
    store = Store(tmp_path)
    first = store.begin("a chain · link 0", PARAMS, {})
    store.step(first, 100, 0.5, 1.5, [5], 1.6, 1.4, {}, 0.3)
    store.step(first, 200, 0.25, 1.2, [5], 1.3, 1.1, {}, 0.1)
    second = store.begin("a chain · link 1", PARAMS, {})
    chain_id = store.chain_begun("a chain", PARAMS)
    store.link(chain_id, 0, first, 1.0)
    store.link(chain_id, 1, second, 0.25, (first, 200), [5], [3])
    third = store.begin("a chain · another at level 1", PARAMS, {})
    store.link(chain_id, 1, third, 0.5, (first, 100), [5], [4])  # a tree: two fits from one
    store.chain_ended(chain_id)
    board = Board(store)
    (chain,) = json.loads(board.get("/api/chains").body)
    assert (chain["id"], chain["name"], chain["status"]) == (chain_id, "a chain", "done")
    one, two, three = chain["links"]
    assert (two["from_run"], three["from_run"], three["position"]) == (first, first, 1)
    assert (one["run"]["id"], one["from_seq"], one["curve"]) == (
        first,
        None,
        [[0.5, 0.3], [0.25, 0.1]],
    )
    assert (one["alive"], two["alive"], two["curve"]) == ([5], [], [])
    assert (two["t_start"], two["from_seq"], two["before"], two["after"]) == (0.25, 200, [5], [3])
    told = json.loads(board.get(f"/api/run/{second}").body)
    assert told["link"] == {"chain_id": chain_id, "position": 1}
    assert json.loads(board.get(f"/api/run/{first}").body)["link"]["position"] == 0


def test_every_step_of_a_run_is_kept_in_batches_and_told_thinned(tmp_path: Path) -> None:
    store = Store(tmp_path)
    run_id = store.begin("a fit", PARAMS, {})
    steps = np.arange(1, 11)
    store.traced(run_id, steps[:6], 1.0 / steps[:6], -steps[:6] * 1.0, steps[:6] * 2.0)
    store.traced(
        run_id, steps[6:], 1.0 / steps[6:], np.array([np.nan, -8, -9, -10]), steps[6:] * 2.0
    )
    assert [row["seq"] for row in store.trace(run_id)] == list(range(1, 11))
    assert store.trace(run_id)[6] == {"seq": 7, "t": 1 / 7, "nll": None, "potential": 14.0}
    assert [row["seq"] for row in store.trace(run_id, most=4)] == [3, 6, 9, 10]
    told = json.loads(Board(store).get(f"/api/run/{run_id}").body)
    assert told["trace"][0] == [1, 1.0, -1.0] and len(told["trace"]) == 10
    part = json.loads(Board(store).get(f"/api/run/{run_id}?from=4&to=6").body)
    assert [step for step, _, _ in part["trace"]] == [4, 5, 6, 7]  # the steps looked at, and one
    assert [row["seq"] for row in store.trace(run_id, 2, (3, 8))] == [3, 6, 8]
    store.delete(run_id)
    assert store.trace(run_id) == []


def test_the_atoms_apart_of_a_run_are_told_at_the_steps_kept(tmp_path: Path) -> None:
    """Atoms nearer than ``merge · √t`` in what they move a state by are one, an atom that
    holds nothing is none, and a chain tells those of the last level of every fit."""
    store = Store(tmp_path)
    scene = {"data": np.zeros((4, 2)), "scales": np.array([1.0, 0.5])}
    run_id = store.begin("a fit", {**PARAMS, "merge": 0.1}, scene)
    together = {
        "weights_0": np.array([0.5, 0.25, 0.25, np.exp(-80.0)]),
        "atoms_0": np.array([[0.0, 0.0], [0.01, 0.0], [1.0, 0.0], [5.0, 5.0]]),
        "weights_1": np.array([0.5, 0.5]),
        "atoms_1": np.array([[0.0, 0.0], [0.0, 0.03]]),
    }
    store.step(run_id, 100, 1.0, 1.5, [4, 2], None, None, together)  # reach 0.1
    store.step(run_id, 200, 0.0001, 1.2, [4, 2], None, None, together)  # reach 0.001
    store.step(run_id, 300, 0.00005, 1.1, [4, 2], None, None, {})  # no fit kept
    board = Board(store)
    steps = json.loads(board.get(f"/api/run/{run_id}").body)["steps"]
    assert [step["distinct"] for step in steps] == [[2, 1], [3, 2], []]
    chain_id = store.chain_begun("a chain", PARAMS)
    store.link(chain_id, 0, run_id, 1.0)
    (chain,) = json.loads(board.get("/api/chains").body)
    assert chain["links"][0]["distinct"] == [[1.0, 1, 100], [0.0001, 2, 200]]


def test_a_fit_is_scheduled_from_a_point_kept_and_dropped(tmp_path: Path) -> None:
    store = Store(tmp_path)
    fit = {"weights_0": np.array([1.0]), "atoms_0": np.zeros((1, 2))}
    run_id = store.begin("a fit", PARAMS, {})
    store.step(run_id, 100, 0.5, 1.5, [1], None, None, fit)
    board = Board(store)
    asked = json.dumps({"run": run_id, "seq": 100})
    assert board.post("/api/schedule", asked).status == 400  # no fit of a chain
    chain_id = store.chain_begun("a chain", PARAMS)
    store.link(chain_id, 0, run_id, 1.0)
    assert board.post("/api/schedule", json.dumps({"run": run_id, "seq": 7})).status == 400
    assert board.post("/api/schedule", "{}").status == 400
    made = json.loads(board.post("/api/schedule", asked).body)["id"]
    (chain,) = json.loads(board.get("/api/chains").body)
    (waiting,) = chain["scheduled"]
    assert (waiting["id"], waiting["from_run"], waiting["from_seq"]) == (made, run_id, 100)
    assert (waiting["position"], waiting["t"]) == (1, 0.5)
    assert board.post("/api/unschedule", json.dumps({"id": made})).status == 200
    assert store.scheduled() == []


def test_the_fits_scheduled_are_made_the_oldest_first(tmp_path: Path, monkeypatch: Any) -> None:
    import subprocess

    from cascade.scheduled import Scheduled

    store = Store(tmp_path)
    fit = {"weights_0": np.array([1.0]), "atoms_0": np.zeros((1, 2))}
    run_id = store.begin("a fit", PARAMS, {})
    store.step(run_id, 100, 0.5, 1.5, [1], None, None, fit)
    store.step(run_id, 200, 0.25, 1.5, [1], None, None, fit)
    store.link(store.chain_begun("a chain", PARAMS), 0, run_id, 1.0)
    store.schedule(run_id, 200)
    store.schedule(run_id, 100)
    ran: list[list[str]] = []
    busy = [True]
    monkeypatch.setattr(Scheduled, "free", staticmethod(lambda: not busy[0]))

    def run(command: list[str], **_: Any) -> None:
        ran.append(command)

    monkeypatch.setattr(subprocess, "run", run)
    maker = Scheduled(store)
    assert not maker.next() and len(store.scheduled()) == 2  # the GPU is taken
    busy[0] = False
    assert maker.next() and maker.next() and not maker.next()
    assert [command[-1] for command in ran] == [f"{run_id}:200", f"{run_id}:100"]
