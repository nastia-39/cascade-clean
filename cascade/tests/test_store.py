"""The store, the frames and the dashboard: what is written is read back, the frames are the
recursion's, and every page is served."""

import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cascade.record.dashboard import Dashboard, Serving
from cascade.record.frames import Frames, Law, Level, Plane, Tree
from cascade.record.labels import method_label, scene_label, varying
from cascade.record.store import Store

SCALES = [0.5, 0.25]
D = 3


def law(seed: int, affine: bool, count: int = 3) -> dict[str, np.ndarray]:
    """Two levels of ``count`` atoms as the store keeps them."""
    rng = np.random.default_rng(seed)
    held: dict[str, np.ndarray] = {}
    for level in range(2):
        held[f"weights_{level}"] = rng.dirichlet(np.ones(count))
        held[f"atoms_{level}"] = rng.normal(size=(count, D * (1 + D) if affine else D))
    return held


def params(affine: bool, **changed: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = {"atoms": 8, "paths": 16, "stiff": 0.0, "noised": False}
    return {
        "ks": [3, 3], "d": D, "n": 40, "sigma": 0.1, "observation": "gaussian", "amount": None,
        "affine": affine, "equal_weights": False, "seed": 0, "temperature": 0.01,
        "defaults": defaults, **defaults, **changed,
    }  # fmt: skip


def sure[T](found: T | None) -> T:
    """What the store found, which is there."""
    assert found is not None
    return found


def kept(root: Path, affine: bool = False) -> tuple[Store, str, str]:
    """A store with one fit ended, in an experiment, and one begun."""
    store = Store(root)
    rng = np.random.default_rng(1)
    scene = {
        "data": rng.normal(size=(40, D)),
        "eval_data": rng.normal(size=(10, D)),
        "scales": np.asarray(SCALES),
        "group": np.asarray("affine" if affine else "translation"),
        **law(0, affine),
    }
    first = store.begin("why <first>", params(affine, stiff=0.5), scene, "trial", "a label")
    for seq, t in enumerate((1.0, 0.1), start=1):
        store.step(first, seq, t, 3.0 - seq, [4, 4], 2.0 + seq, 1.5, law(seq, affine, 4))
    store.finish(first, 12.0, [(4, 3), (4, 3)], 0.5, 0.1, (0.2, 0.1), law(3, affine, 4))
    second = store.begin("second", params(affine, noised=True, seed=1), scene)
    return store, first, second


# ------------------------------------------------------------------------------- the store
def test_a_fit_is_read_back_as_it_was_written(tmp_path: Path) -> None:
    store, first, second = kept(tmp_path)
    assert [run["id"] for run in store.runs()] == [second, first]
    run = sure(store.run(first))
    assert run["status"] == "done" and run["elapsed"] == 12.0 and run["name"] == "why <first>"
    assert run["params"]["ks"] == [3, 3] and sure(store.run(second))["status"] == "running"
    steps = store.steps(first)
    assert [(step["seq"], step["t"], step["alive"]) for step in steps] == [
        (1, 1.0, [4, 4]),
        (2, 0.1, [4, 4]),
    ]
    assert [step["seq"] for step in store.steps(first, after=1)] == [2]
    results = store.results(first)
    assert [row["level"] for row in results] == [-1, 0, 1]
    assert results[0]["alive"] == 16 and results[0]["truth_atoms"] == 9
    assert results[0]["kl"] == 0.5 and results[0]["w2"] == 0.2 and results[1]["kl"] is None
    summary = sure(store.nll_summary(first))
    assert summary["t"] == 1.0 and summary["eval"] == 3.0 and summary["last_eval"] == 4.0
    assert store.nll_summary(second) is None and store.coldest(first) == 0.1
    assert [row["seq"] for row in store.snapshots(first)] == [1, 2, -1]
    np.testing.assert_array_equal(
        Law.read(store.snapshots(first)[1]["path"])[1][1], law(2, False, 4)["atoms_1"]
    )
    assert store.run("none") is None and store.snapshots(second) == []


def test_the_runs_are_paged_in_the_order_of_a_column(tmp_path: Path) -> None:
    store, first, second = kept(tmp_path)
    assert [run["id"] for run in store.runs_page("added")[0]] == [second, first]
    assert [run["id"] for run in store.runs_page("added", False)[0]] == [first, second]
    for column in ("endpoint", "transport", "eval", "train", "elapsed"):  # blanks last
        assert [run["id"] for run in store.runs_page(column, False)[0]] == [first, second]
        assert [run["id"] for run in store.runs_page(column, True)[0]] == [first, second]
    assert [run["id"] for run in store.runs_page("scene", False)[0]] == [first, second]
    assert [run["id"] for run in store.runs_page("method", False)[0]] == [second, first]
    page, total = store.runs_page("added", True, 1, 1)
    assert [run["id"] for run in page] == [first] and total == 2


def test_a_failure_is_kept_and_a_run_deleted_is_gone(tmp_path: Path) -> None:
    store, first, second = kept(tmp_path)
    store.failed(second, 3.0, "it broke")
    failure = sure(store.run(second))
    assert failure["status"] == "failed" and failure["error"] == "it broke"
    assert store.delete(first) and not store.delete(first)
    assert store.run(first) is None and not store.folder(first).exists()
    assert store.steps(first) == [] and store.results(first) == []
    assert sure(store.experiment("trial"))["runs"] == 0


def test_experiments_hold_runs_under_labels(tmp_path: Path) -> None:
    store, first, second = kept(tmp_path)
    trial = sure(store.experiment("trial"))
    assert trial["title"] == "trial" and trial["runs"] == 1
    assert store.experiments_of(first)[0]["label"] == "a label"
    assert store.add_to_experiment("trial", second) and not store.add_to_experiment("none", second)
    assert [run["id"] for run in store.experiment_runs("trial")] == [first, second]
    assert store.label_in_experiment("trial", second, "other")
    assert store.experiment_runs("trial")[1]["label"] == "other"
    assert store.update_experiment("trial", title="A trial", question="does it?")
    assert store.experiments()[0]["question"] == "does it?"
    with pytest.raises(ValueError):
        store.create_experiment("Not A Slug", "x")
    with pytest.raises(ValueError):
        store.create_experiment("trial", "x")
    assert store.remove_from_experiment("trial", first)
    assert [run["id"] for run in store.experiment_runs("trial")] == [second]
    assert store.delete_experiment("trial") and store.experiments() == []
    assert store.run(second) is not None
    store.ui_set("index.columns", {"order": ["id"], "widths": {}})
    assert store.ui_get("index.columns")["order"] == ["id"] and store.ui_get("other") is None


def test_the_labels_say_the_scene_and_what_differs_from_the_defaults() -> None:
    one, other = params(False, stiff=0.5), params(True, noised=True, seed=1)
    assert scene_label(one) == "L2·k3·d3·N40·σ0.1·seed 0"
    assert scene_label(other) == "L2·k3·d3·N40·σ0.1·affine·seed 1"
    assert method_label(one) == "Q8 · κ 0.5" and method_label(other) == "Q8 · noised"
    assert scene_label({}) == "" and method_label({}) == ""
    assert varying([one, other]) == ["affine", "seed", "stiff", "noised"]


# ------------------------------------------------------------------------------ the frames
def endpoints(levels: list[Level], affine: bool) -> np.ndarray:
    """Every endpoint of two levels, by the recursion from the origin."""
    out: list[np.ndarray] = []
    for first in levels[0][1]:
        for second in levels[1][1]:
            state = np.zeros(D)
            for scale, atom in zip(SCALES, (first, second), strict=True):
                move = atom[:D] + atom[D:].reshape(D, D) @ state if affine else atom
                state = state + scale * move
            out.append(state)
    return np.array(out)


def test_the_gauge_keeps_every_endpoint_and_centres_the_fine_level() -> None:
    held = law(4, False)
    levels = [(held[f"weights_{i}"], held[f"atoms_{i}"]) for i in range(2)]
    fixed = Law.fixed(levels, SCALES)
    np.testing.assert_allclose(endpoints(fixed, False), endpoints(levels, False), atol=1e-12)
    np.testing.assert_allclose(fixed[1][0] @ fixed[1][1], 0.0, atol=1e-12)


def test_a_plane_holds_its_truth_and_measures_in_the_full_space() -> None:
    rng = np.random.default_rng(0)
    atoms, w = rng.normal(size=(4, 6)), np.full(4, 0.25)
    plane = Plane.of(w, atoms)
    np.testing.assert_allclose(plane.basis.T @ plane.basis, np.eye(2), atol=1e-12)
    assert 0.0 < plane.cover <= 1.0 and plane.sep > 0.0
    moved = atoms[[2, 0]] + np.array([[0.0] * 6, [0.5 * plane.sep] + [0.0] * 5])
    matched = plane.matched(np.array([0.5, 0.5]), moved)
    assert matched["n"] == [2, 0]
    np.testing.assert_allclose(matched["e"], [0.0, 0.5], atol=1e-12)
    assert plane.matched(np.array([0.0, 1.0]), moved)["n"][0] == -1


def test_the_tree_of_affine_rules_is_the_recursion() -> None:
    held = law(5, True)
    levels = [(held[f"weights_{i}"], held[f"atoms_{i}"]) for i in range(2)]
    tree = Tree.of(levels, SCALES, np.zeros(D), 1000)
    every = endpoints(levels, True)
    apart = np.linalg.norm(tree.levels[1]["x"][:, None] - every[None], axis=-1).min(axis=1)
    assert tree.levels[1]["x"].shape == (9, D) and apart.max() < 1e-12
    np.testing.assert_allclose(tree.levels[1]["w"].sum(), 1.0)
    assert len(Tree.of(levels, SCALES, np.zeros(D), 4).levels[1]["w"]) == 4


def test_the_tree_goes_through_the_atoms_that_carry_weight() -> None:
    """Of a level, the heaviest atoms that hold all but 1% of its mass, those of one weight
    together; the weights of the paths are shared among them."""
    np.testing.assert_array_equal(Tree.carrying(np.full(6, 1.0 / 6.0)), np.arange(6))
    w = np.array([0.5, 1e-4, 0.3, 0.0, 0.196, 3.9e-3])
    np.testing.assert_array_equal(Tree.carrying(w), [0, 2, 4])
    np.testing.assert_array_equal(Tree.carrying(np.zeros(3)), [])
    rng = np.random.default_rng(1)
    atoms = rng.normal(size=(6, D * (1 + D)))
    tree = Tree.of([(w, atoms), (w, atoms)], SCALES, np.zeros(D), 1000)
    assert sorted(set(tree.levels[0]["slot"].tolist())) == [0, 2, 4]
    assert tree.levels[1]["x"].shape == (9, D)
    np.testing.assert_allclose(tree.levels[1]["w"].sum(), 1.0)
    np.testing.assert_allclose(tree.levels[0]["w"], np.array([0.5, 0.3, 0.196]) / 0.996)


@pytest.mark.parametrize("affine", [False, True])
def test_the_frames_of_a_run(tmp_path: Path, affine: bool) -> None:
    store, first, second = kept(tmp_path, affine)
    frames = Frames(store)
    scene = frames.scene(first)
    assert scene["d"] == 2 and scene["projected"] == D and scene["levels"] == 2
    assert np.asarray(scene["data"]).shape == (40, 2) and len(scene["truth"]) == 2
    assert scene["group"] == ("affine" if affine else "translation")
    assert scene["truth"][0]["e"] == [0.0, 0.0, 0.0] and scene["truth"][0]["n"] == [0, 1, 2]
    assert ("tree" in scene) == affine and frames.scene(second)["levels"] == 2
    shown = frames.frames(first)
    assert [frame["seq"] for frame in shown] == [1, 2, 3] and shown[-1]["final"]
    assert [frame["seq"] for frame in frames.frames(first, stride=2)] == [1, 3]
    assert [frame["seq"] for frame in frames.frames(first, after=1)] == [2]
    level = shown[0]["levels"][1]
    assert np.asarray(level["a"]).shape == (4, 2) and np.asarray(level["o"]).shape == (4, 2)
    assert len(level["w"]) == 4 and all(0 <= near < 3 for near in level["n"])
    assert ("tree" in shown[0]) == affine and frames.frames(second) == []
    json.dumps(shown, allow_nan=False)


# --------------------------------------------------------------------------- the dashboard
def test_the_pages_of_a_store(tmp_path: Path) -> None:
    store, first, second = kept(tmp_path)
    board = Dashboard(store)
    index = board.get("/")
    assert (
        index.status == 200 and f"/run/{first}" in index.body and "why &lt;first&gt;" in index.body
    )
    assert (
        "Q8 · κ 0.5" in index.body
        and "trial" in index.body
        and "born" not in index.body.split("<main>")[1]
    )
    page = board.get(f"/run/{first}")
    assert page.status == 200 and "Dynamics" in page.body and "Recovery" in page.body
    assert (
        f'RUNS["{first}"]' in page.body and "4 / 3" in page.body and "ratio <b>2.000" in page.body
    )
    assert board.get(f"/run/{second}").status == 200
    assert (
        "A trial" not in board.get("/experiments").body
        and "trial" in board.get("/experiments").body
    )
    assert f"/run/{first}" in board.get("/experiment/trial").body
    table = board.get("/api/table?sort=eval&dir=asc&page=1&size=1")
    assert "data-total='2'" in table.body and first in table.body and second not in table.body
    assert json.loads(board.get(f"/api/run/{first}").body)["status"] == "done"
    assert len(json.loads(board.get(f"/api/steps/{first}?after=1").body)) == 1
    assert len(json.loads(board.get(f"/api/frames/{first}?stride=1").body)) == 3
    assert json.loads(board.get(f"/api/scene/{first}").body)["levels"] == 2
    assert json.loads(board.get("/api/experiment/trial/data").body)[0]["floor"] == 0.01
    assert "label-edit" in board.get("/api/experiment/trial/members").body
    for missing in ("/run/none", "/experiment/none", "/api/steps/none", "/api/other", "/other/x"):
        assert board.get(missing).status == 404


def test_the_edits_of_the_dashboard(tmp_path: Path) -> None:
    store, first, second = kept(tmp_path)
    board = Dashboard(store)
    made = board.post("/api/experiments/new", {"slug": "next", "title": "Next"})
    assert made.status == 200 and sure(store.experiment("next"))["title"] == "Next"
    assert board.post("/api/experiments/new", {"slug": "Bad slug"}).status == 400
    added = board.post("/api/experiment/next/add", {"runs": [first, second, "none"]})
    assert json.loads(added.body) == {"added": 2, "missing": ["none"]}
    assert board.post("/api/experiment/next/label", {"run": first, "label": "a"}).status == 200
    assert board.post("/api/experiment/next/label", {"run": "none", "label": "a"}).status == 404
    assert board.post("/api/experiment/next/update", {"notes": "seen"}).status == 200
    assert sure(store.experiment("next"))["notes"] == "seen"
    assert json.loads(board.post("/api/experiment/next/remove", {"runs": [first]}).body) == {
        "removed": 1
    }
    assert board.post("/api/experiment/none/add", {"runs": [first]}).status == 404
    assert board.post("/api/experiment/next/delete", {}).status == 200
    layout = {"order": ["name", "id"], "widths": {"name": 200.4, "bad": -1}}
    assert board.post("/api/layout", layout).status == 200
    assert store.ui_get("index.columns") == {"order": ["name", "id"], "widths": {"name": 200}}
    assert board.post("/api/layout", {"order": 3}).status == 400
    assert board.post(f"/api/delete/{second}", {}).status == 200 and store.run(second) is None
    assert board.post(f"/api/delete/{second}", {}).status == 404


def test_the_pages_are_served_from_other_threads(tmp_path: Path) -> None:
    store, first, _ = kept(tmp_path)
    server = Serving.at(Dashboard(store), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    at = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        for path in ("/", f"/run/{first}", f"/api/frames/{first}", "/experiments"):
            with urllib.request.urlopen(at + path, timeout=10) as got:
                assert got.status == 200 and len(got.read()) > 100
        asked = urllib.request.Request(
            at + "/api/experiments/new", json.dumps({"slug": "posted"}).encode(), method="POST"
        )
        with urllib.request.urlopen(asked, timeout=10) as got:
            assert json.loads(got.read())["slug"] == "posted"
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(at + "/run/none", timeout=10)
        assert refused.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_nothing_reaches_outside_this_package() -> None:
    """No import of the earlier project and no path into it."""
    outside = re.compile(
        r"^\s*(from|import)\s+(anneal|langevin|clear|clean|record_db|affine_rules)\b"
        r"|cascade/cascade\b|cascade-clean/src|cascade-runs",
        re.MULTILINE,
    )
    here = Path(__file__).resolve().parents[1]
    found = [
        str(path.relative_to(here))
        for path in here.rglob("*.py")
        if path.name != "test_store.py" and outside.search(path.read_text())
    ]
    assert found == []


def test_the_record_imports_nothing_of_the_numerical_code() -> None:
    """The store and the dashboard start without JAX: no file of ``cascade.record`` imports
    another folder of the package, JAX or NumPy's users of it."""
    outside = re.compile(
        r"^\s*(from|import)\s+(cascade\.(base|laws|density|dynamics|studies|run|transport)|jax|equinox)\b",
        re.MULTILINE,
    )
    here = Path(__file__).resolve().parents[1] / "record"
    found = [path.name for path in here.glob("*.py") if outside.search(path.read_text())]
    assert found == []
