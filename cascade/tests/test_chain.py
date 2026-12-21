"""The chain of fits: the point chosen, the atoms made one, the level added, what is kept."""

from collections.abc import Iterator
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from cascade.annealed import Annealed, Ended, Stable
from cascade.base import jx
from cascade.base.geometry import Point
from cascade.chain import Chain, Choice, Rising
from cascade.density.euclidean import LEAST_LOGIT, Coordinates, Level, Logits, Shifts
from cascade.density.merged import Merge
from cascade.record.store import Store
from cascade.scene import Scene
from cascade.settings import Settings


@pytest.fixture(autouse=True)
def single_precision() -> Iterator[None]:
    """A fit is float32: the float64 other tests ask for is off while these run."""
    before = jx.doubled(False)
    yield
    jx.doubled(before)


def point(atoms: list[list[float]], weights: list[float]) -> Point[Coordinates]:
    logits = np.log(np.maximum(np.asarray(weights), np.exp(LEAST_LOGIT)))
    level = Level(Shifts(jx.asarray(atoms, jnp.float32)), Logits(jx.asarray(logits, jnp.float32)))
    return Point(Coordinates((level,)))


def test_atoms_that_are_one_are_made_one_with_their_weight_and_their_mean() -> None:
    x = point([[0.0, 0.0], [0.02, 0.0], [4.0, 0.0], [9.0, 9.0]], [0.3, 0.1, 0.6, 0.0])
    (level,) = Merge(0.1)(x, [0.5], 1.0).value.levels  # one within 0.1: 0.5 · 0.02 = 0.01
    atoms = np.asarray(jx.tree_leaves(level.atoms)[0])
    weights = np.exp(np.asarray(level.logits.value))
    order = np.argsort(atoms[:, 0])
    np.testing.assert_allclose(atoms[order], [[0.005, 0.0], [4.0, 0.0]], atol=1e-6)
    np.testing.assert_allclose(weights[order], [0.4, 0.6], atol=1e-6)
    (apart,) = Merge(0.1)(x, [0.5], 1e-4).value.levels  # colder: 0.01 > 0.1 · 0.01
    assert apart.atoms.count == 3


def test_the_point_chosen_is_that_of_the_first_dip_of_d_t() -> None:
    x = point([[0.0, 0.0]], [1.0])

    def chosen(*values: float | None) -> int:
        stable = tuple(Stable(step, 1.0, 0.0, value, x) for step, value in enumerate(values))
        return Choice()(Ended("a run", stable)).step

    assert chosen(0.19, 0.64, 0.24, 0.26, 0.16, 0.20, 0.12, 0.5) == 2  # the first, not the least
    assert chosen(0.5, 0.4, 0.3, -0.1, -0.9) == 2  # falling until it is below nothing
    assert chosen(0.3, 0.4, 0.35, 0.6) == 2  # though it is above the first
    assert chosen(0.3, 0.4, 0.5, 0.6) == 0  # no dip: the least
    assert chosen(0.3, 0.2, None, 0.25, -1.0) == 1
    assert chosen(None, None) == 1


def test_a_fit_is_over_once_the_held_out_score_has_risen_in_a_row() -> None:
    x = point([[0.0, 0.0]], [1.0])

    def scored(*values: float) -> tuple[Stable, ...]:
        return tuple(Stable(step, 1.0, value, None, x) for step, value in enumerate(values))

    assert Rising(2)(scored(-1.0, -3.0, -2.5, -2.0))
    assert not Rising(2)(scored(-1.0, -3.0, -2.5, -2.6, -2.0))  # not in a row
    assert not Rising(2)(scored(-3.0, -2.0))
    assert not Rising(0)(scored(-3.0, -2.0, -1.0))


def test_a_chain_is_fits_of_a_level_more_each_from_a_point_of_the_one_before(
    tmp_path: Path,
) -> None:
    settings = Settings(
        name="a chain", ks=(2, 2), d=3, n=40, sigma=0.05, atoms=4, held=True, bare=True,
        prior=1e-6, dirichlet=1e-3, steps=3, most=2, step=0.5, every=100,
    )  # fmt: skip
    store = Store(tmp_path)
    chain = Chain(Annealed(settings, Scene.drawn(settings), store), Choice(), Merge(), Rising(0))
    assert [
        level.atoms.count for level in chain.grown(point([[1.0, 0, 0]], [1.0])).value.levels
    ] == [1, 4]  # noqa: E501
    chain()
    (kept,) = store.chains()
    first, second = store.links(kept["id"])
    assert kept["status"] == "done" and kept["name"] == "a chain"
    assert (first["from_run"], first["before"]) == (None, [])
    assert second["from_run"] == first["run_id"] and second["before"] == [4]
    assert second["t_start"] < first["t_start"]
    stable = {row["seq"]: row["t"] for row in store.steps(first["run_id"])}
    assert abs(stable[second["from_seq"]] - second["t_start"]) < 1e-6
    final = np.load(store.folder(second["run_id"]) / "final.npz")
    assert final["atoms_0"].shape[0] == second["after"][0] and final["atoms_1"].shape[0] == 4
    assert store.link_of(second["run_id"]) == {"chain_id": kept["id"], "position": 1}
    names = [run["name"] for run in store.runs()][::-1]
    assert names == [
        "a chain · level 0",
        f"a chain · level 1 from {first['run_id']} at {second['from_seq']}",
    ]


def test_a_chain_that_is_over_is_given_a_level_from_the_points_kept(tmp_path: Path) -> None:
    settings = Settings(
        name="a chain", ks=(2, 2, 2), d=3, n=40, sigma=0.05, atoms=4, held=True, bare=True,
        prior=1e-6, dirichlet=1e-3, steps=3, most=2, step=0.5, every=100, links=1,
    )  # fmt: skip
    store = Store(tmp_path)
    chain = Chain(Annealed(settings, Scene.drawn(settings), store), Choice(), Merge(), Rising(0))
    chain()
    (kept,) = store.chains()
    (first,) = store.links(kept["id"])
    chain.extended(kept["id"])
    chain.extended(kept["id"])
    one, two, three = store.links(kept["id"])
    assert [chain["status"] for chain in store.chains()] == ["done"]
    assert (two["from_run"], three["from_run"]) == (first["run_id"], two["run_id"])
    assert (one["position"], two["position"], three["position"]) == (0, 1, 2)
    start = np.load(store.folder(first["run_id"]) / f"{two['from_seq']:06d}.npz")
    assert two["before"] == [start["atoms_0"].shape[0]]
    final = np.load(store.folder(three["run_id"]) / "final.npz")
    assert (
        final["atoms_2"].shape[0] == 4 and [run["status"] for run in store.runs()] == ["done"] * 3
    )


def test_a_fit_is_begun_by_hand_from_a_step_kept_of_a_fit_of_a_chain(tmp_path: Path) -> None:
    settings = Settings(
        name="a chain", ks=(2, 2, 2), d=3, n=40, sigma=0.05, atoms=4, held=True, bare=True,
        prior=1e-6, dirichlet=1e-3, steps=3, most=2, step=0.5, every=100, links=1,
    )  # fmt: skip
    store = Store(tmp_path)
    chain = Chain(Annealed(settings, Scene.drawn(settings), store), Choice(), Merge(), Rising(0))
    chain()
    (kept,) = store.chains()
    (first,) = store.links(kept["id"])
    steps = store.steps(first["run_id"])
    chosen = steps[1]
    chain.branched(first["run_id"], chosen["seq"])
    chain.branched(first["run_id"], steps[2]["seq"])
    _, two, three = store.links(kept["id"])
    assert (two["from_run"], two["from_seq"], two["position"]) == (
        first["run_id"],
        chosen["seq"],
        1,
    )
    assert (two["t_start"], three["from_seq"]) == (chosen["t"], steps[2]["seq"])
    assert [chain["status"] for chain in store.chains()] == ["done"]
    final = np.load(store.folder(two["run_id"]) / "final.npz")
    assert final["atoms_1"].shape[0] == 4 and len(store.runs()) == 3
    with pytest.raises(ValueError, match="kept no point at step 7"):
        chain.branched(first["run_id"], 7)
    with pytest.raises(ValueError, match="no fit of a chain"):
        chain.branched("nothing", 0)


def test_a_tree_has_a_fit_for_every_dip_of_the_fit_before() -> None:
    x = point([[0.0, 0.0]], [1.0])
    values = (0.19, 0.64, 0.24, 0.26, 0.16, 0.20, -0.1, -0.5)
    stable = tuple(Stable(step, 1.0, 0.0, value, x) for step, value in enumerate(values))
    assert [dip.step for dip in Choice().dips(Ended("a run", stable))] == [2, 4]


def test_the_rule_the_store_counts_atoms_by_is_that_of_the_merge():
    """``cascade.record.joined`` has no JAX: its empty weight is the least logit, and what
    it counts apart is what a merge leaves."""
    from cascade.density.euclidean import LEAST_LOGIT
    from cascade.record.joined import EMPTY, Joined

    assert EMPTY == LEAST_LOGIT
    atoms = np.array([[0.0, 0.0], [0.02, 0.0], [1.0, 0.0], [1.0, 0.03], [3.0, 3.0]])
    weights = np.array([0.3, 0.2, 0.2, 0.3, np.exp(LEAST_LOGIT)])
    level = Level(
        Shifts(jx.asarray(atoms, jnp.float32)),
        Logits(jx.asarray(np.log(weights), jnp.float32)),
    )
    merged = Merge(0.1).of_level(level, 0.5, 0.04)
    assert merged.atoms.count == Joined(0.1).count(atoms, weights, 0.5, 0.04) == 2
