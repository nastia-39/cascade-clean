"""The Langevin walk (``cascade``): the types, and the closed forms against automatic
differentiation of the whole sum over paths and the recursion of the model written out.
Run: python -m pytest cascade/tests/test_walk.py -q"""

import dataclasses
import importlib
from collections.abc import Callable
from typing import NamedTuple, is_protocol

from cascade.base import jx

jx.double_precision()

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax import Array  # noqa: E402
from jaxtyping import PRNGKeyArray  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from cascade.base.geometry import Cotangent, Frozen, Point, Tangent  # noqa: E402
from cascade.base.index import AtomIdx, LevelIdx, Paths, PerLevel  # noqa: E402
from cascade.base.riemannian import (  # noqa: E402
    BlockMetric,
    DiagonalForm,
    DiagonalMetric,
    differential,
    pair,
)
from cascade.density.ahead import Ahead  # noqa: E402
from cascade.density.budget import Budget  # noqa: E402
from cascade.density.current import Current  # noqa: E402
from cascade.density.drawn import Drawn  # noqa: E402
from cascade.density.euclidean import (  # noqa: E402
    LEAST_LOGIT,
    AffineMaps,
    Coordinates,
    Level,
    Logits,
    Shifts,
)
from cascade.density.evaluation import EvalInfo, Evaluation  # noqa: E402
from cascade.density.expectation import Expected, expected  # noqa: E402
from cascade.density.factorized import Factorized  # noqa: E402
from cascade.density.model import Model  # noqa: E402
from cascade.density.objective import Objective, PriorTerms  # noqa: E402
from cascade.density.opened import Opened  # noqa: E402
from cascade.density.paired import Paired  # noqa: E402
from cascade.density.resolved import Resolved  # noqa: E402
from cascade.density.search import Beam, Fan, Whole  # noqa: E402
from cascade.dynamics.annealing import Annealing, Cooling, Rest, Sway  # noqa: E402
from cascade.dynamics.budgeted_step import BudgetedStep  # noqa: E402
from cascade.dynamics.current_step import CurrentStep  # noqa: E402
from cascade.dynamics.drawn_step import DrawnStep  # noqa: E402
from cascade.dynamics.em_step import EMStep, EMStepInfo, Pace, retracted  # noqa: E402
from cascade.dynamics.factorized_step import FactorizedStep  # noqa: E402
from cascade.dynamics.held import Held  # noqa: E402
from cascade.dynamics.metric import (  # noqa: E402
    Blocks,
    Diagonal,
    Fisher,
    empirical_fisher,
    seen_by_levels,
)
from cascade.dynamics.paired_step import PairedStep  # noqa: E402
from cascade.dynamics.stiffness import stiffest  # noqa: E402
from cascade.dynamics.tangled import Tangled  # noqa: E402
from cascade.laws.data import RealData  # noqa: E402
from cascade.laws.gaussian import Gaussian  # noqa: E402

DIMENSION, VARIANCE, COUNT = 3, 0.05, 40
RULES = pytest.mark.parametrize("affine", [False, True])

type Vector = NDArray[np.float64]
"""A state written out with NumPy."""
type Path = NDArray[np.int_] | Array
"""The atom a path takes on every level."""


class Exact(NamedTuple):
    """What ``exactly`` finds, for every coordinate in the order of ``leaves``."""

    flat: Array
    shaped: Callable[[Array], Coordinates]
    value: jx.Scalar
    differential: Array
    sums: Array
    slopes: Array
    weight: Array
    slope: Array


def scattered(key: PRNGKeyArray, depth: int, atoms: int, affine: bool) -> Point[Coordinates]:
    """A point with every coordinate of every atom ``N(0, 1/d)`` and equal weights."""
    still = Coordinates.centred(depth, atoms, DIMENSION, jnp.float64, affine)
    keys = jx.split_key(key, depth)
    return Point(
        Coordinates(
            tuple(
                Level(DIMENSION**-0.5 * level.atoms.normal(keys[index]), level.logits)
                for index, level in enumerate(still.levels)
            )
        )
    )


def scene(
    depth: int, atoms: int, affine: bool, seed: int = 0
) -> tuple[Model, Point[Coordinates], Array]:
    """A model, a point with scattered atoms and unequal weights, and data drawn from them."""
    model = Model.geometric(depth, Gaussian(VARIANCE), dtype=jnp.float64)
    drawn = scattered(jx.key(seed), depth, atoms, affine)
    rising = jx.asarray(np.linspace(1.0, 2.0, atoms))
    uneven = jnp.log(rising / jnp.sum(rising))
    levels = drawn.value.levels.map(lambda level: Level(level.atoms, Logits(uneven)))
    x = Point(Coordinates(levels))
    chosen, noise = jx.split_key(jx.key(seed + 1), 2)
    spread = jnp.broadcast_to(uneven, (COUNT, atoms))
    paths = Paths(
        jnp.stack(
            [jx.categorical_logits(key, spread) for key in jx.split_key(chosen, depth)], axis=-1
        )
    )
    ends = model.reached(x.value, paths).endpoint
    return model, x, ends + VARIANCE**0.5 * jx.normal(noise, ends.shape, ends.dtype)


def written_out(model: Model, x: Point[Coordinates], path: Path) -> tuple[Vector, ...]:
    """``x_0, …, x_L`` along one path, by the recursion of CLAUDE.md §1 as it is written."""
    state: Vector = np.zeros(DIMENSION)
    states: list[Vector] = []
    for index, level in enumerate(x.value.levels):
        states.append(state)
        parts: list[Vector] = [
            np.asarray(leaf, np.float64)[int(path[index])] for leaf in jx.tree_leaves(level.atoms)
        ]
        move = parts[0] + (parts[1] @ state if len(parts) == 2 else 0.0)
        state = state + float(model.scales[LevelIdx(index)]) * move
    return (*states, state)


def leaves(tree: object) -> Array:
    return jnp.concatenate([leaf.reshape(-1) for leaf in jx.tree_leaves(tree)])


def logits(coordinates: Coordinates) -> tuple[Array, ...]:
    return tuple(level.logits.value for level in coordinates.levels)


def exactly(x: Point[Coordinates], model: Model, data: Array, terms: PriorTerms) -> Exact:
    """By automatic differentiation of the whole sum over paths, for every coordinate in the
    order of ``leaves``: ``F`` and ``dF``; ``Σ_n (∂ log p_n)²`` and its partial in the
    coordinate, ``Σ_n 2 ∂ log p_n ∂² log p_n``; and with the prior's part written out,
    ``G`` and its partial (the top of ``cascade.dynamics.metric``)."""
    flat, shaped = jx.ravel(x.value)
    paths = Whole().found(x.value, model, data[:1])

    def log_p(place: Array, datum: Array) -> jx.Scalar:
        return jx.logsumexp(model.log_joint(shaped(place), paths, datum[None])[0])

    def log_prior(place: Array) -> Array:
        levels = shaped(place).levels
        none = jx.zeros(())
        squares = sum(
            (jnp.sum(leaf**2) for level in levels for leaf in jx.tree_leaves(level.atoms)), none
        )
        logs = sum(
            (jnp.sum(level.logits.value - jx.logsumexp(level.logits.value)) for level in levels),
            none,
        )
        return -0.5 * terms.prior * DIMENSION * squares + terms.dirichlet * logs

    def potential_at(place: Array) -> jx.Scalar:
        def of(datum: Array) -> jx.Scalar:
            return log_p(place, datum)

        return -jnp.sum(jx.vmap(of)(data)) - log_prior(place)

    def slope(datum: Array) -> Array:
        def of(place: Array) -> jx.Scalar:
            return log_p(place, datum)

        return jx.value_and_grad(of)(flat)[1]

    def bend(datum: Array) -> Array:
        def of(place: Array) -> jx.Scalar:
            return log_p(place, datum)

        return jx.diagonal(jx.hessian(of, flat))

    first, second = jx.vmap(slope)(data), jx.vmap(bend)(data)
    sums, slopes = jnp.sum(first**2, axis=0), jnp.sum(2.0 * first * second, axis=0)
    firm: list[Level] = []
    lean: list[Level] = []
    for level in x.value.levels:
        has, room = jnp.exp(level.logits.log_weights()), level.logits.count
        stiff = jx.tree_map(lambda held: terms.prior * DIMENSION + 0.0 * held, level.atoms)
        firm.append(Level(stiff, Logits(terms.dirichlet * (1.0 + room * has))))
        lean.append(Level(level.atoms.zeros(), Logits(terms.dirichlet * room * has * (1 - has))))
    return Exact(
        flat=flat,
        shaped=shaped,
        value=potential_at(flat),
        differential=jx.value_and_grad(potential_at)(flat)[1],
        sums=sums,
        slopes=slopes,
        weight=leaves(Coordinates(tuple(firm))) + sums,
        slope=leaves(Coordinates(tuple(lean))) + slopes,
    )


# ------------------------------------------------------------------------------- the types
def test_the_sums_of_the_coordinates_and_of_the_types():
    """Elements of one space add coordinate by coordinate; a point and a tangent make a
    point, tangents and covectors each make a vector space, and no other sum is written."""
    a = Coordinates(
        (
            Level(Shifts(jx.ones((2, 3))), Logits(jx.zeros((2,)))),
            Level(AffineMaps(jx.ones((4, 3)), jx.ones((4, 3, 3))), Logits(jx.ones((4,)))),
        )
    )
    b = 2.0 * a
    assert isinstance(a + b, Coordinates) and isinstance(
        (a + b).levels[LevelIdx(1)].atoms, AffineMaps
    )
    np.testing.assert_allclose(leaves(a + b), 3.0 * leaves(a))
    np.testing.assert_allclose(leaves(b - a), leaves(a))
    np.testing.assert_allclose(leaves(-a), -leaves(a))
    np.testing.assert_allclose(leaves(a.zeros()), 0.0)
    np.testing.assert_allclose(a.dot(b), 2.0 * jnp.sum(leaves(a) ** 2))
    np.testing.assert_allclose(a.norm2(), jnp.sum(leaves(a) ** 2))
    drawn = a.normal(jx.key(0))
    maps = drawn.levels[LevelIdx(1)].atoms
    assert isinstance(maps, AffineMaps)
    assert maps.matrix.shape == (4, 3, 3)
    assert (a.depth, a.dimension) == (2, 3)
    there = Point(a) + Tangent(b)
    assert isinstance(there, Point) and not isinstance(there, Tangent)
    np.testing.assert_allclose(leaves(there), 3.0 * leaves(a))
    step = jx.asarray(0.5) * Tangent(b) - Tangent(a)
    assert isinstance(step, Tangent)
    np.testing.assert_allclose(leaves(step), 0.0)
    assert isinstance(Cotangent(a) + Cotangent(b), Cotangent)
    np.testing.assert_allclose(pair(Cotangent(a), Tangent(b)), a.dot(b))
    assert not hasattr(Point(a), "__sub__") and not hasattr(Point(a), "__rmul__")
    with pytest.raises(TypeError):
        Tangent(a) + Point(b)  # pyright: ignore[reportOperatorIssue, reportUnusedExpression]
    with pytest.raises(TypeError):
        Tangent(a) + Cotangent(b)  # pyright: ignore[reportOperatorIssue, reportUnusedExpression]


def test_the_sizes_of_a_space_are_in_its_elements():
    """The sizes are read from the arrays and are part of what the element is: elements of
    spaces of different sizes do not add, and an element of the wrong shape is not made."""
    shifts = Shifts(jx.ones((4, 3)))
    assert (shifts.count, shifts.dimension) == (4, 3)
    maps = AffineMaps(jx.ones((4, 3)), jx.ones((4, 3, 3)))
    assert (maps.count, maps.dimension) == (4, 3)
    assert Logits(jx.ones((4,))).count == 4
    with pytest.raises(ValueError):
        _ = shifts + Shifts(jx.ones((1, 3)))
    with pytest.raises(ValueError):
        _ = shifts + Shifts(jx.ones((4, 1)))
    with pytest.raises((ValueError, TypeError)):
        _ = Level(shifts, Logits(jx.ones((4,)))) + Level(maps, Logits(jx.ones((4,))))
    with pytest.raises(ValueError):
        AffineMaps(jx.ones((4, 3)), jx.ones((4, 3, 2)))
    with pytest.raises(ValueError):
        Shifts(jx.ones((3,)))
    with pytest.raises(ValueError):
        Level(shifts, Logits(jx.ones((5,))))
    with pytest.raises(ValueError):
        Coordinates(
            (
                Level(shifts, Logits(jx.ones((4,)))),
                Level(Shifts(jx.ones((4, 2))), Logits(jx.ones((4,)))),
            )
        )


def test_nothing_can_be_changed_once_made():
    """No field is set, added or deleted, on the coordinates, the three types, the model or
    the walk; and an array of NumPy given to an element is copied, so that changing it later
    changes nothing."""
    names = (
        "dynamics.annealing density.euclidean density.expectation base.index dynamics.metric "
        "density.model density.objective density.search dynamics.em_step density.evaluation loop"
    )
    for part in (importlib.import_module(f"cascade.{name}") for name in names.split()):
        for name in part.__all__:
            held = getattr(part, name)
            if isinstance(held, type) and not is_protocol(held):  # a protocol is never made
                assert issubclass(held, eqx.Module) and issubclass(held, Frozen), name
    given = np.ones((2, 3))
    shifts = Shifts(given)  # pyright: ignore[reportArgumentType]
    given[0, 0] = 7.0
    assert float(shifts.value[0, 0]) == 1.0
    model = Model.geometric(2, Gaussian(VARIANCE))
    x = Point(Coordinates.centred(2, 3, DIMENSION, affine=True))
    start = Sway.none(x)
    level = x.value.levels[LevelIdx(1)]
    for held, field in (
        (shifts, "value"),
        (shifts, "count"),
        (level, "atoms"),
        (level.atoms, "matrix"),
        (level.logits, "value"),
        (x.value, "levels"),
        (x, "value"),
        (Tangent(x.value), "value"),
        (Cotangent(x.value), "value"),
        (model, "scales"),
        (start, "drift"),
        (Pace(), "caution"),
        (PriorTerms(), "prior"),
        (Objective(), "priors"),
        (Beam(4, 8), "size"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(held, field, getattr(held, field))
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(held, field)
        with pytest.raises(dataclasses.FrozenInstanceError):
            held.other = 1  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(TypeError):
        shifts.value[0, 0] = 5.0
    with pytest.raises(TypeError):
        x.value.levels[LevelIdx(0)] = level  # pyright: ignore[reportIndexIssue]


# ----------------------------------------------------------------------------- the indices
def test_what_is_numbered_by_level():
    """A ``PerLevel`` gives every level its index, the coarsest first or the finest first;
    the level after the last is none; nothing in it can be set."""
    held = PerLevel[str].of(("a", "b", "c"))
    assert PerLevel[str].of(held) is held
    assert len(held) == 3 and tuple(held) == ("a", "b", "c") and held.first == "a"
    levels = [level for level, _ in held.items()]
    assert levels == [0, 1, 2]
    assert [held[level] for level in levels] == ["a", "b", "c"]
    assert [item for _, item in held.reversed_items()] == ["c", "b", "a"]
    assert [held.after(level) for level in levels] == ["b", "c", None]
    assert [held.is_first(level) for level in levels] == [True, False, False]
    assert tuple(held.map(str.upper)) == ("A", "B", "C")
    with pytest.raises(TypeError):
        held[LevelIdx(0)] = "z"  # pyright: ignore[reportIndexIssue]
    with pytest.raises(dataclasses.FrozenInstanceError):
        held.each = ()


def test_paths_are_read_by_level_and_atoms_by_atom():
    """``paths[level]`` is the atom every path takes on the level, and the atoms read with it
    are those: ``φ`` of a shift is its ``b`` and of an affine map ``b + A x``."""
    taken = jx.asarray([[[0, 2], [1, 0]], [[2, 2], [0, 1]]])
    paths = Paths(taken)
    assert paths.shape == (2, 2)
    last = paths[LevelIdx(1)]
    assert isinstance(last, AtomIdx) and last.shape == (2, 2)
    np.testing.assert_array_equal(last.value, taken[..., 1])
    b = jx.asarray(np.arange(6.0).reshape(3, 2))
    np.testing.assert_array_equal(last.take(b), b[taken[..., 1]])
    states = jx.ones((2, 2, 2))
    np.testing.assert_array_equal(Shifts(b).moves(last, states), b[taken[..., 1]])
    A = jx.asarray(np.arange(12.0).reshape(3, 2, 2))
    moved = AffineMaps(b, A).moves(last, states)
    np.testing.assert_allclose(moved, b[taken[..., 1]] + jnp.sum(A[taken[..., 1]], axis=-1))
    with pytest.raises(dataclasses.FrozenInstanceError):
        paths.value = taken


def test_the_scales_of_a_model_are_told_apart_by_level():
    """Given as an array the scales are one for every level; ``finer`` is the sum of the
    squares of those of the finer levels, none after the last."""
    model = Model(jx.asarray([0.5, 0.25, 0.125]), Gaussian(VARIANCE), VARIANCE)
    assert isinstance(model.scales, PerLevel) and len(model.scales) == 3
    np.testing.assert_allclose(jnp.stack(tuple(model.scales)), [0.5, 0.25, 0.125])
    np.testing.assert_allclose(
        jnp.stack(tuple(model.finer())), [0.25**2 + 0.125**2, 0.125**2, 0.0], rtol=1e-12
    )
    assert model.at(2.0).scales is model.scales


# ------------------------------------------------------------------------------- the model
def test_a_model_at_another_temperature_keeps_its_scales():
    model = Model.geometric(3, Gaussian(VARIANCE), dtype=jnp.float64)
    assert float(model.at(2.0).seen.temperature) == 2.0
    np.testing.assert_allclose(jnp.stack(tuple(model.at(2.0).scales)), [0.5, 0.25, 0.125])


@RULES
def test_a_walk_starts_with_every_atom_at_zero_and_equal_weights(affine: bool):
    x = Coordinates.centred(3, 400, 5, jnp.float64, affine)
    kinds = [type(level.atoms) for level in x.levels]
    assert kinds == ([Shifts, AffineMaps, AffineMaps] if affine else [Shifts] * 3)
    assert (x.depth, x.dimension) == (3, 5)
    for level in x.levels:
        np.testing.assert_allclose(jnp.exp(level.logits.value), 1.0 / 400, rtol=1e-12)
        for leaf in jx.tree_leaves(level.atoms):
            assert leaf.dtype == jnp.float64 and not jnp.any(leaf)


def test_the_scales_of_the_page():
    model = Model.geometric(3, Gaussian(VARIANCE), dtype=jnp.float64)
    np.testing.assert_allclose(jnp.stack(tuple(model.scales)), [0.5, 0.25, 0.125])


@RULES
def test_the_states_along_a_path_are_those_of_the_recursion_written_out(affine: bool):
    model, x, _ = scene(3, 3, affine)
    paths = Whole().found(x.value, model, jx.zeros((2, DIMENSION))).value
    states = model.reached(x.value, Paths(paths))
    along = (*states.inputs, states.endpoint)
    assert len(states.inputs) == 3
    for place, path in enumerate(paths[0]):
        own = written_out(model, x, path)
        for step in range(4):
            np.testing.assert_allclose(along[step][0, place], own[step], atol=1e-12)
    for level, entered in states.inputs.items():
        np.testing.assert_array_equal(states.into(level), entered)


# ------------------------------------------------------------------------------ the E-step
@RULES
def test_a_fan_lists_every_atom_of_the_last_level_after_its_prefixes(affine: bool):
    """With every prefix a fan is every path.  With fewer it lists whole prefixes: each with
    every atom of the last level, so that atoms of it that are one take no share from other
    prefixes, as they do from the heaviest paths."""
    model, x, data = scene(3, 3, affine)
    whole = expected(x, model, data, Whole())
    every = expected(x, model, data, Fan(9))
    assert every.paths.value.shape == (COUNT, 27, 3)
    np.testing.assert_allclose(every.log_likelihood, whole.log_likelihood, rtol=1e-9)

    def narrow(point: Point[Coordinates]) -> Expected:
        return expected(point, model, data, Fan(2))

    found = jx.compiled(narrow)(x)
    assert found.paths.value.shape == (COUNT, 6, 3)
    for paths in np.asarray(found.paths.value):
        prefixes = {(int(path[0]), int(path[1])) for path in paths}
        assert len(prefixes) == 2
        assert sorted(tuple(int(atom) for atom in path) for path in paths) == sorted(
            (*prefix, atom) for prefix in prefixes for atom in range(3)
        )
    np.testing.assert_allclose(jnp.sum(found.shares, axis=1), 1.0, rtol=1e-9)
    assert bool(jnp.all(found.log_likelihood <= whole.log_likelihood + 1e-9))
    shallow, start, seen = scene(1, 3, affine)
    assert expected(start, shallow, seen, Fan(2)).paths.value.shape == (COUNT, 3, 1)


@RULES
def test_the_e_step_finds_the_paths_anew(affine: bool):
    """With every path the likelihood is the whole sum.  A beam that keeps every prefix finds
    the heaviest paths, the heaviest first; a narrower one finds distinct paths, with shares
    that sum to one, and cold it holds almost all of the mass."""
    model, x, data = scene(3, 3, affine)
    whole = expected(x, model, data, Whole())
    assert whole.paths.value.shape == (COUNT, 27, 3)
    assert whole.paths.shape == (COUNT, 27)
    paths = np.asarray(whole.paths.value[0])
    ends = np.stack([written_out(model, x, path)[-1] for path in paths])
    masses = sum(
        np.asarray(level.logits.value)[paths[:, index]]
        for index, level in enumerate(x.value.levels)
    )
    gaps = np.sum((np.asarray(data)[:, None, :] - ends) ** 2, axis=-1)
    scores = masses - gaps / (2 * VARIANCE) - 0.5 * DIMENSION * np.log(2 * np.pi * VARIANCE)
    exact = np.logaddexp.reduce(scores, axis=1)
    np.testing.assert_allclose(whole.log_likelihood, exact, rtol=1e-9)

    def narrow(point: Point[Coordinates]) -> Expected:
        return expected(point, model, data, Beam(4, 12))

    found = jx.compiled(narrow)(x)
    assert found.paths.value.shape == (COUNT, 4, 3)
    heaviest = jnp.argsort(-model.log_joint(x.value, whole.paths, data), axis=1)[:, :4]
    wide = expected(x, model, data, Beam(4, 27))
    np.testing.assert_array_equal(wide.paths.value, whole.paths.value[0][heaviest])
    for paths in np.asarray(found.paths.value):
        assert len({tuple(path) for path in paths}) == 4
    np.testing.assert_allclose(jnp.sum(found.shares, axis=1), 1.0, rtol=1e-9)
    assert bool(jnp.all(found.log_likelihood <= whole.log_likelihood + 1e-9))
    cold = model.at(1e-4)
    np.testing.assert_allclose(
        expected(x, cold, data, Beam(4, 12)).log_likelihood,
        expected(x, cold, data, Whole()).log_likelihood,
        atol=1e-3,
    )


def test_a_beam_wider_than_the_paths_there_are():
    """Nine paths and a beam of twelve: the nine are found, each once, and no entry that is
    not a path; they hold the whole sum."""
    model, x, data = scene(2, 3, False)
    found = expected(x, model, data, Beam(12, 12))
    assert found.paths.value.shape == (COUNT, 9, 2)
    assert found.shares.shape == (COUNT, 9)
    for paths in np.asarray(found.paths.value):
        assert len({tuple(path) for path in paths}) == 9
    assert bool(jnp.all(jnp.isfinite(jnp.log(found.shares))))
    whole = expected(x, model, data, Whole())
    np.testing.assert_allclose(found.log_likelihood, whole.log_likelihood, rtol=1e-10)


# --------------------------------------------------------------------------- the objective
@RULES
def test_the_differential_of_the_objective_is_that_of_the_listed_likelihood(affine: bool):
    """At the point the shares were found at, ``dF`` with the shares held is the differential
    of the potential on the same paths with the shares its own; and with every path the
    potential is ``F`` written out."""
    model, x, data = scene(2, 3, affine)
    terms = PriorTerms(prior=0.7, dirichlet=1.3)
    found = expected(x, model, data, Beam(4, 8))

    def own(coordinates: Coordinates) -> jx.Scalar:
        scores = model.log_joint(coordinates, found.paths, data)
        again = Expected(found.paths, found.shares, jx.logsumexp_last(scores))
        return Objective(terms).potential(Point(coordinates), model, again)

    value, exact = differential(own, x)
    held = differential(lambda place: Objective(terms)(place, model, found, data), x)[1]
    np.testing.assert_allclose(leaves(held), leaves(exact), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(Objective(terms).potential(x, model, found), value, rtol=1e-10)
    whole = expected(x, model, data, Whole())
    exact = exactly(x, model, data, terms)
    np.testing.assert_allclose(Objective(terms).potential(x, model, whole), exact.value, rtol=1e-10)


# ------------------------------------------------------------------------------ the metric
@pytest.mark.parametrize("affine,depth", [(False, 2), (True, 2), (True, 3)])
def test_the_sums_of_the_metric_against_automatic_differentiation(affine: bool, depth: int):
    """For every coordinate, ``Σ_n (∂ log p(y_n))²`` and its partial in the coordinate, with
    the shares each datum's own: three levels deep under the affine rule, so that the later
    levels turn the move of an atom twice."""
    model, x, data = scene(depth, 2 if depth == 3 else 3, affine)
    found = expected(x, model, data, Whole())
    exact = exactly(x, model, data, PriorTerms())
    fisher = empirical_fisher(x, model, found, data)
    seen, turned = fisher.weight, fisher.derivative
    np.testing.assert_allclose(leaves(seen), exact.sums, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(leaves(turned), exact.slopes, rtol=1e-7, atol=1e-10)


@RULES
def test_forms_add_and_a_positive_one_is_a_metric(affine: bool):
    """The form of the priors and that of the data are forms of the coordinates of the point,
    each with its partial; they add coordinate by coordinate, a form does not add to what is
    not one, and the sum, positive, is a metric.  The form of the data is not: an atom no
    path of the data takes has none."""
    model, x, data = scene(2, 3, affine)
    found = expected(x, model, data, Beam(2, 4))
    prior, fisher = PriorTerms().form(x), empirical_fisher(x, model, found, data)
    for form in (prior, fisher):
        assert type(form) is DiagonalForm
        assert isinstance(form.weight, Coordinates) and isinstance(form.derivative, Coordinates)
        assert leaves(form.weight).shape == leaves(x).shape == leaves(form.derivative).shape
    both = prior + fisher
    assert type(both) is DiagonalForm
    np.testing.assert_array_equal(leaves(both.weight), leaves(prior.weight) + leaves(fisher.weight))
    np.testing.assert_array_equal(
        leaves(both.derivative), leaves(prior.derivative) + leaves(fisher.derivative)
    )
    with pytest.raises(TypeError):
        prior + Tangent(x.value)  # pyright: ignore[reportOperatorIssue, reportUnusedExpression]
    assert bool(jnp.all(leaves(fisher.weight) >= 0)) and bool(jnp.all(leaves(prior.weight) > 0))
    metric = DiagonalMetric[Coordinates].of(both)
    assert isinstance(metric, DiagonalMetric) and bool(jnp.all(leaves(metric.weight) > 0))
    with pytest.raises(dataclasses.FrozenInstanceError):
        metric.weight = both.weight


@RULES
def test_the_metric_takes_covectors_to_tangents_and_back(affine: bool):
    model, x, data = scene(2, 3, affine)
    terms = PriorTerms(prior=0.7, dirichlet=1.3)
    found = expected(x, model, data, Whole())
    metric = DiagonalMetric[Coordinates].of(terms.form(x) + empirical_fisher(x, model, found, data))
    fisher = empirical_fisher(x, model, found, data)
    seen, turned = fisher.weight, fisher.derivative
    for index, level in enumerate(metric.weight.levels):
        np.testing.assert_allclose(
            leaves(level.atoms),
            0.7 * DIMENSION + leaves(seen.levels[LevelIdx(index)].atoms),
            rtol=1e-12,
        )
        has = jnp.exp(x.value.levels[LevelIdx(index)].logits.value)
        np.testing.assert_allclose(
            level.logits.value,
            1.3 * (1.0 + 3 * has) + seen.levels[LevelIdx(index)].logits.value,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            metric.derivative.levels[LevelIdx(index)].logits.value,
            1.3 * 3 * has * (1.0 - has) + turned.levels[LevelIdx(index)].logits.value,
            rtol=1e-12,
        )
    assert bool(jnp.all(leaves(metric.weight) > 0))
    xi = differential(lambda place: Objective(terms)(place, model, found, data), x)[1]
    u = metric.sharp(xi)
    assert isinstance(u, Tangent)
    back = metric.flat(u)
    assert isinstance(back, Cotangent)
    np.testing.assert_allclose(leaves(back), leaves(xi), rtol=1e-10, atol=1e-12)
    assert float(pair(back, u)) > 0.0
    np.testing.assert_allclose(
        leaves(metric.divergence()),
        -leaves(metric.derivative) * leaves(metric.cometric()) ** 2,
        rtol=1e-12,
    )
    shaken = jx.vmap(metric.noise)(jx.split_key(jx.key(5), 4000))
    np.testing.assert_allclose(
        jnp.var(jx.vmap(leaves)(shaken), axis=0), leaves(metric.cometric()), rtol=0.15
    )
    np.testing.assert_allclose(jnp.mean(jx.vmap(leaves)(shaken), axis=0), 0.0, atol=0.05)
    if affine:  # the A of level 0 is no parameter: it is no coordinate
        assert isinstance(u.value.levels[LevelIdx(0)].atoms, Shifts)
        assert leaves(u).shape[0] == 3 * DIMENSION + 3 + 3 * DIMENSION * (DIMENSION + 1) + 3


# -------------------------------------------------------------------------------- the step
def unrest(x: Point[Coordinates], info: EMStepInfo) -> float:
    """``Sway.unrest`` of the one step from ``x`` that did ``info``."""
    return float(Sway.none(x).after(info).unrest)


@RULES
def test_with_every_path_a_step_is_the_step_written_out(affine: bool):
    """One step without noise, with every path kept: ``x ← R(x − c dF / G)`` with ``dF`` and
    ``G`` those of automatic differentiation, and the potential is ``F`` at the point."""
    model, x, data = scene(2, 3, affine)
    terms, pace = PriorTerms(prior=0.7, dirichlet=1.3), Pace(caution=0.2, noise=0.0)
    exact = exactly(x, model, data, terms)
    new, info = EMStep(Objective(terms), Diagonal(), Whole(), pace)(x, model, data, jx.key(0))
    moved = retracted(Point(exact.shaped(exact.flat - 0.2 * exact.differential / exact.weight)))
    np.testing.assert_allclose(leaves(new), leaves(moved), rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(info.potential, exact.value, rtol=1e-10)
    assert unrest(x, info) == 0.0


@RULES
def test_with_every_path_the_drift_and_the_noise_are_those_written_out(affine: bool):
    """One step with noise: the drift is ``−c dF / G + ε c ∂(1/G)`` and the variance of the
    noise of every coordinate ``2 ε c / G``, with ``dF``, ``G`` and its partial those of
    automatic differentiation."""
    model, x, data = scene(2, 3, affine)
    terms, pace = PriorTerms(prior=0.7, dirichlet=1.3), Pace(caution=jx.asarray(0.2), noise=1.0)
    exact = exactly(x, model, data, terms)
    new, info = EMStep(Objective(terms), Diagonal(), Whole(), pace)(x, model, data, jx.key(0))
    drift = -0.2 * exact.differential / exact.weight - 0.2 * exact.slope / exact.weight**2
    np.testing.assert_allclose(leaves(info.drift), drift, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(leaves(info.variance), 0.4 / exact.weight, rtol=1e-9)
    assert unrest(x, info) > 0.0
    assert not np.allclose(leaves(new), leaves(x))


type Swayed = tuple[Point[Coordinates], Sway]
"""A point, and what the steps to it have done."""


def steps_of(step: EMStep, model: Model, data: Array) -> Callable[[Swayed, PRNGKeyArray], Swayed]:
    """The steps of ``step`` on ``data``, compiled: from a point over keys, one step a key;
    the point and the sway after the last."""

    def stepped(present: Swayed, key: PRNGKeyArray) -> tuple[Swayed, jx.Scalar]:
        point, info = step(present[0], model, data, key)
        return (point, present[1].after(info)), info.potential

    def taken(first: Swayed, keys: PRNGKeyArray) -> Swayed:
        return jx.scan(stepped, first, keys)[0]

    return jx.compiled(taken)


@RULES
def test_steps_on_paths_found_anew(affine: bool):
    """Steps with a beam, in compiled code: the logits stay ``log w``, without noise the
    potential falls, and with it the steps are numbers and have swayed the point."""
    model, x, data = scene(3, 3, affine)
    objective, search, keys = Objective(PriorTerms()), Beam(4, 8), jx.split_key(jx.key(0), 50)

    def potential(point: Point[Coordinates]) -> float:
        return float(objective.potential(point, model, expected(point, model, data, search)))

    still = EMStep(objective, Diagonal(), search, Pace(noise=0.0))
    ended, sway = steps_of(still, model, data)((x, Sway.none(x)), keys)
    assert potential(ended) < potential(x) and float(sway.unrest) == 0.0
    for given in logits(ended.value):
        np.testing.assert_allclose(jx.logsumexp(given), 0.0, atol=1e-10)
    shaken, sway = steps_of(dataclasses.replace(still, pace=Pace()), model, data)(
        (x, Sway.none(x)), keys
    )
    assert bool(jnp.all(jnp.isfinite(leaves(shaken))))
    assert float(sway.unrest) > 0.0


@RULES
@pytest.mark.parametrize("noise,dirichlet", [(1.0, 1.0), (0.5, 2.0)])
def test_the_steps_keep_the_priors(affine: bool, noise: float, dirichlet: float):
    """At a ``t`` so high that the data say nothing the steps keep ``exp(−F / ε)``: the
    weights of a level ``Dirichlet(α / ε)`` and every coordinate of every atom the prior's
    Gaussian, of the variance ``ε / d`` over ``1 − c / 2`` for the Euler step."""
    model, x, data = scene(2, 3, affine)
    hot, terms, pace = (
        model.at(1e9),
        PriorTerms(dirichlet=dirichlet),
        Pace(caution=0.1, noise=noise),
    )
    step = EMStep(Objective(terms), Diagonal(), Whole(), pace)

    def advanced(
        present: Point[Coordinates], key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], Point[Coordinates]]:
        after = step(present, hot, data, key)[0]
        return after, after

    def visited(first: Point[Coordinates], keys: PRNGKeyArray) -> Point[Coordinates]:
        return jx.scan(advanced, first, keys)[1]

    start = steps_of(step, hot, data)((x, Sway.none(x)), jx.split_key(jx.key(3), 5000))[0]
    seen = jx.compiled(visited)(start, jx.split_key(jx.key(4), 200000))
    rooms = 3
    exact = (rooms - 1) / (rooms**2 * (rooms * dirichlet / noise + 1))
    for level in seen.value.levels:
        weights = jnp.exp(level.logits.value)
        np.testing.assert_allclose(jnp.mean(weights, axis=0), 1.0 / rooms, atol=0.02)
        np.testing.assert_allclose(jnp.var(weights, axis=0), exact, rtol=0.15)
        for leaf in jx.tree_leaves(level.atoms):
            np.testing.assert_allclose(jnp.mean(leaf, axis=0), 0.0, atol=0.04)
            np.testing.assert_allclose(jnp.var(leaf, axis=0), noise / DIMENSION / 0.95, rtol=0.12)


def test_the_logits_are_brought_back_to_the_logarithms_of_the_weights():
    given = jx.asarray([5.0, 4.0, -500.0])
    place = Coordinates((Level(Shifts(jx.ones((3, 2))), Logits(given)),))
    back = retracted(Point(place)).value.levels[LevelIdx(0)]
    np.testing.assert_allclose(
        jnp.exp(back.logits.value[:2]), jnp.exp(given - jx.logsumexp(given))[:2]
    )
    assert float(back.logits.value[2]) == LEAST_LOGIT
    assert isinstance(back.atoms, Shifts)
    np.testing.assert_array_equal(back.atoms.value, jx.ones((3, 2)))


# ----------------------------------------------------------------------------- a fit
def test_the_temperatures_of_a_cooling_fall_by_a_fixed_factor_and_end_at_the_cold_one():
    cooling = Cooling(hot=10.0, cold=1.0, step=0.5)
    assert int(cooling.last) == 4
    np.testing.assert_allclose(
        [cooling.at(jx.asarray(index)) for index in range(6)], [10.0, 5.0, 2.5, 1.25, 1.0, 1.0]
    )
    below = Cooling(hot=0.5, cold=1.0)
    assert int(below.last) == 0 and float(below.at(jx.asarray(0))) == 1.0


def test_a_model_sees_data_with_noise_of_the_variance_t_less_their_own():
    law, values, key = Gaussian(0.25), jx.ones((4, 2)), jx.key(5)
    data, blur = law.observed(values), law.drawn(key, values)
    model = Model.geometric(2, law)
    np.testing.assert_allclose(model.at(1.25).noised(data, key), values + blur)
    np.testing.assert_array_equal(model.noised(data, key), values)
    exact = Model.geometric(2, Gaussian(0.0))
    np.testing.assert_allclose(exact.at(4.0).noised(data, key), values + 2.0 * blur)


# ------------------------------------------------------------------- the rule of a cooling
def did(
    x: Point[Coordinates], drift: float, variance: float = 1.0, potential: float = 0.0
) -> EMStepInfo:
    """A step from ``potential`` that moved every coordinate by ``drift`` with noise of
    ``variance``."""

    def filled(value: float) -> Coordinates:
        return jx.tree_pair(lambda given, _: 0.0 * given + value, x.value, x.value)

    return EMStepInfo(
        jx.asarray(potential), jx.asarray(0.0), Tangent(filled(drift)), filled(variance)
    )


def scored_at(score: float) -> EvalInfo:
    """A score with no reference beside it."""
    return EvalInfo(jx.asarray(score), jx.asarray(np.inf), jx.asarray(np.inf))


def cooling_of(
    x: Point[Coordinates],
    hot: float = 10.0,
    block: int = 200,
    most: int = 200,
    patience: int = 0,
) -> Annealing:
    rest = Rest(block=block, most=most)
    return Annealing.begun(x, jx.key(0), Cooling(hot, 1.0, 0.5), rest, patience)


def test_an_annealing_passes_the_temperatures_of_a_cooling_and_is_then_over():
    """With one block of one step a temperature: hot to cold, and no step after."""
    x, score = scattered(jx.key(0), 2, 2, False), scored_at(0.0)
    annealing, passed = cooling_of(x, block=1, most=1), list[float]()
    while bool(annealing.unfinished):
        passed.append(float(annealing.t))
        annealing = annealing.next(did(x, 0.0), score)
    np.testing.assert_allclose(passed, [10.0, 5.0, 2.5, 1.25, 1.0], rtol=1e-12)
    assert int(annealing.taken) == len(passed)
    assert float(cooling_of(x, hot=0.5).t) == 1.0 and int(cooling_of(x, hot=0.5).cooling.last) == 0


def test_an_annealing_is_at_rest_at_the_end_of_a_block_that_fell_and_swayed_little():
    """Blocks of two steps.  The first at a temperature is never the last; one whose mean
    potential fell by more than ``fall``, or over which the drift was more than ``within``
    deviations of the noise, is not; and after ``most`` it is whatever they are.  At rest the
    sums start again and the temperature falls."""
    x, score = scattered(jx.key(0), 2, 2, False), scored_at(0.0)

    def taken(annealing: Annealing, *steps: EMStepInfo) -> Annealing:
        for step in steps:
            annealing = annealing.next(step, score)
        return annealing

    def at(potential: float, drift: float = 1.0) -> EMStepInfo:
        return did(x, drift, potential=potential)

    begun = cooling_of(x, block=2, most=4)
    one = taken(begun, at(10.0))
    np.testing.assert_allclose(one.stay.sway.unrest, 1.0, rtol=1e-12)
    assert not bool(one.evaluates(at(8.0)))  # the first block
    first = taken(one, at(8.0))
    assert int(first.stay.index) == 0 and int(first.stay.since) == 2
    assert float(first.stay.before) == 9.0 and float(first.stay.sway.unrest) == 0.0
    fallen = taken(first, at(8.0))
    assert not bool(fallen.evaluates(at(6.0)))  # fell by 2
    assert bool(fallen.evaluates(at(9.9)))  # fell by 0.05, swayed √2
    assert not bool(fallen.evaluates(at(9.9, drift=20.0)))
    cooled = taken(fallen, at(9.9))
    assert int(cooled.stay.index) == 1 and int(cooled.stay.since) == 0 and int(cooled.taken) == 4
    assert float(cooled.t) == 5.0 and not np.isfinite(float(cooled.stay.before))
    restless = taken(first, *(at(9.0, drift=20.0) for _ in range(5)))
    assert int(restless.stay.index) == 0 and int(restless.stay.since) == 7
    assert bool(restless.evaluates(at(9.0, drift=20.0)))  # the fourth block


def test_an_annealing_is_over_when_the_score_has_not_bettered_its_best():
    x = scattered(jx.key(0), 2, 2, False)
    annealing = cooling_of(x, hot=1e6, block=1, most=1, patience=2)
    for score in (3.0, 2.0, 2.5):
        annealing = annealing.next(did(x, 0.0), scored_at(score))
    assert float(annealing.scored.best) == 2.0 and int(annealing.scored.worse) == 1
    assert bool(annealing.unfinished)
    assert not bool(annealing.next(did(x, 0.0), scored_at(2.0)).unfinished)
    assert int(annealing.next(did(x, 0.0), scored_at(1.0)).scored.worse) == 0
    moving = cooling_of(x, block=1).next(did(x, 20.0), scored_at(-100.0))
    assert not np.isfinite(float(moving.scored.best)) and int(moving.scored.worse) == 0


def test_an_annealing_gives_every_step_its_key():
    x, score = scattered(jx.key(0), 2, 2, False), scored_at(0.0)
    annealing = cooling_of(x)
    after = jx.compiled(Annealing.next)(annealing, did(x, 1.0), score)
    assert not np.array_equal(jax.random.key_data(annealing.key), jax.random.key_data(after.key))
    np.testing.assert_array_equal(
        jax.random.key_data(after.key), jax.random.key_data(annealing.next(did(x, 1.0), score).key)
    )


def test_an_evaluation_is_the_mean_of_what_the_e_step_finds_and_moves_nothing():
    model, x, data = scene(2, 3, False)
    found = expected(x, model, data, Whole())
    alone = Evaluation[RealData](Whole(), None)
    evaluated = jx.compiled(alone)(x, model, RealData(data))
    np.testing.assert_allclose(evaluated.score, -jnp.mean(found.log_likelihood), rtol=1e-12)
    assert bool(evaluated.made) and not bool(EvalInfo.none().made)
    assert not np.isfinite(float(evaluated.reference))
    assert float(alone(x, model.at(2.0), RealData(data)).score) != float(evaluated.score)


def test_an_evaluation_scores_its_reference_at_the_temperature_of_the_point():
    """The reference has a model of its own, here of another depth; it is scored on the same
    data at the temperature the point is scored at."""
    model, x, data = scene(2, 3, False)
    deeper, truth, _ = scene(3, 2, False, seed=4)
    beside = Evaluation(Whole(), (truth, deeper))
    evaluated = beside(x, model.at(2.0), RealData(data))
    alone = Evaluation[RealData](Whole(), None)
    np.testing.assert_allclose(
        evaluated.score, alone(x, model.at(2.0), RealData(data)).score, rtol=1e-12
    )
    np.testing.assert_allclose(
        evaluated.reference, alone(truth, deeper.at(2.0), RealData(data)).score, rtol=1e-12
    )
    same = Evaluation(Whole(), (x, model))(x, model, RealData(data))
    np.testing.assert_allclose(same.score, same.reference, rtol=1e-12)


def test_a_step_that_is_no_number_is_refused():
    x = scattered(jx.key(0), 2, 2, False)
    sound = did(x, 1.0)
    assert sound.checked() is sound
    with pytest.raises(FloatingPointError):
        dataclasses.replace(sound, potential=jx.asarray(np.nan)).checked()
    with pytest.raises(FloatingPointError):
        dataclasses.replace(sound, potential=jx.asarray(np.inf)).checked()
    with pytest.raises(FloatingPointError):
        did(x, float("nan")).checked()


# ---------------------------------------------------------------------- the metric in blocks
def both_metrics(affine: bool, terms: PriorTerms | None = None):
    terms = terms or PriorTerms(prior=0.7, dirichlet=1.3)
    model, x, data = scene(2, 3, affine)
    found = expected(x, model, data, Whole())
    return (
        (model, x, data, terms),
        Diagonal().at(x, model, found, data, terms),
        Blocks().at(x, model, found, data, terms),
    )


def test_for_shifts_the_blocks_are_the_diagonal_metric():
    """A row of a shift is one coordinate: the two metrics are the same."""
    _, diagonal, blocks = both_metrics(False)
    xi = Cotangent(scattered(jx.key(9), 2, 3, False).value)
    np.testing.assert_allclose(leaves(blocks.sharp(xi)), leaves(diagonal.sharp(xi)), rtol=1e-10)
    np.testing.assert_allclose(leaves(blocks.cometric()), leaves(diagonal.cometric()), rtol=1e-10)
    np.testing.assert_allclose(
        leaves(blocks.divergence()), leaves(diagonal.divergence()), rtol=1e-8, atol=1e-14
    )


def blocks_of(
    model: Model, x: Point[Coordinates], data: Array, terms: PriorTerms, level: LevelIdx
) -> Array:
    """``G`` of every row of the atoms of ``level``, from the shares of every path."""
    found = expected(x, model, data, Whole())
    seen = seen_by_levels(x, model, found, data)[level]
    atoms = x.value.levels[level].atoms
    held = seen.through.of_rows(seen.along, atoms.factors(seen.inputs))
    return held + terms.prior * DIMENSION * jx.eye(held.shape[-1])


def test_the_diagonal_of_a_block_is_the_diagonal_metric():
    (model, x, data, terms), diagonal, _ = both_metrics(True)
    for level, its in x.value.levels.items():
        held = jx.einsum("...pp->...p", blocks_of(model, x, data, terms, level))
        np.testing.assert_allclose(
            leaves(its.atoms.of_rows(held)), leaves(diagonal.weight.levels[level].atoms), rtol=1e-10
        )


def test_the_maps_of_the_blocks_are_those_of_their_matrices():
    """``sharp`` is the product by ``G⁻¹``, ``cometric`` its diagonal, and ``noise`` has its
    covariance; the logits are as in the diagonal metric."""
    (model, x, data, terms), diagonal, blocks = both_metrics(True)
    xi = Cotangent(scattered(jx.key(9), 2, 3, True).value)
    risen = blocks.sharp(xi).value
    for level in (LevelIdx(0), LevelIdx(1)):
        exact = jx.inverse(blocks_of(model, x, data, terms, level))
        np.testing.assert_allclose(
            risen.levels[level].atoms.rows(),
            jx.einsum("qipr,qir->qip", exact, xi.value.levels[level].atoms.rows()),
            rtol=1e-8,
        )
        np.testing.assert_allclose(
            blocks.cometric().levels[level].atoms.rows(),
            jx.einsum("...pp->...p", exact),
            rtol=1e-8,
        )
        root = blocks.levels[level].rows.root
        np.testing.assert_allclose(root @ jnp.swapaxes(root, -1, -2), exact, rtol=1e-7, atol=1e-12)
        np.testing.assert_allclose(
            risen.levels[level].logits.value,
            diagonal.sharp(xi).value.levels[level].logits.value,
            rtol=1e-10,
        )


@RULES
def test_the_divergence_of_the_blocks_is_that_of_their_inverse(affine: bool):
    """``div G⁻¹`` in closed form against the partials of ``G⁻¹`` by automatic
    differentiation, the shares of every path moving with the atoms."""
    (model, x, data, terms), _, blocks = both_metrics(affine)
    for level, its in x.value.levels.items():
        rows = its.atoms.rows()

        def inverse(moved: Array, level: LevelIdx = level, its: Level = its) -> Array:
            atoms = its.atoms.of_rows(moved)
            levels = tuple(
                Level(atoms, other.logits) if at == level else other
                for at, other in x.value.levels.items()
            )
            return jx.inverse(blocks_of(model, Point(Coordinates(levels)), data, terms, level))

        partials = jx.jacobian(inverse, rows)  # (Q, d, P, P, Q, d, P)
        exact = jx.einsum("qiprqir->qip", partials)
        np.testing.assert_allclose(
            blocks.divergence().value.levels[level].atoms.rows(), exact, rtol=1e-6, atol=1e-12
        )


@RULES
def test_a_step_in_blocks_without_noise_is_the_one_written_out(affine: bool):
    (model, x, data, terms), _, blocks = both_metrics(affine)
    objective, pace = Objective(terms), Pace(caution=0.2, noise=0.0)
    found = expected(x, model, data, Whole())
    xi = differential(lambda held: objective(held, model, found, data), x)[1]
    new, _ = EMStep(objective, Blocks(), Whole(), pace)(x, model, data, jx.key(0))
    moved = retracted(x + Tangent((-0.2) * blocks.sharp(xi).value))
    np.testing.assert_allclose(leaves(new), leaves(moved), rtol=1e-8, atol=1e-11)


# --------------------------------------------------------------------------- the stiffness
@pytest.mark.parametrize("fisher", [Diagonal(), Blocks()])
def test_the_stiffest_direction_is_that_of_the_whole_matrices(fisher: Fisher):
    """The largest ``λ`` with ``H v = λ G v``, from as many products as there are coordinates,
    is that of ``G⁻¹ H`` written out: ``H`` the Hessian of ``F`` on the paths of the E-step,
    ``G⁻¹`` the metric's ``sharp`` of every coordinate."""
    model, x, data = scene(2, 3, True)
    objective = Objective(PriorTerms())
    found = expected(x, model, data, Whole())
    flat, shaped = jx.ravel(x.value)

    def potential(vector: Array) -> jx.Scalar:
        held = shaped(vector)
        listed = jx.logsumexp_last(model.log_joint(held, found.paths, data))
        return -jnp.sum(listed) - objective.log_priors(held)

    metric = fisher.at(x, model, found, data, objective.priors)

    def risen_of(xi: Array) -> Array:
        return jx.ravel(metric.sharp(Cotangent(shaped(xi))).value)[0]

    risen = jx.vmap(risen_of)
    inverse = np.asarray(risen(jx.eye(flat.shape[0], flat.dtype)))
    exact = np.max(np.real(np.linalg.eigvals(inverse @ np.asarray(jx.hessian(potential, flat)))))
    seen = stiffest(x, model, found, data, objective, fisher, jx.key(5), flat.shape[0])
    np.testing.assert_allclose(seen, exact, rtol=1e-6)
    few = stiffest(x, model, found, data, objective, fisher, jx.key(5), 12)
    assert 0.8 * exact < float(few) <= exact * (1 + 1e-9)


@pytest.mark.skipif(
    jax.default_backend() == "cpu",
    reason="small float32 matrix products crash the CPU backend of this jaxlib (SIGFPE)",
)
def test_a_block_far_larger_than_its_floor_is_inverted_in_single_precision():
    """Scores ``10⁵`` in five directions of a block of six and nothing in the sixth, with
    the floor 7: ``G`` is ``10¹⁰`` to 7.  In single precision ``G⁻¹`` of a covector of the
    span of the scores, and a draw of the noise, are those of double precision to a part in a
    hundred of their length in ``G``; so is the inverse the divergence is given."""
    rng = np.random.default_rng(0)
    span = np.linalg.qr(rng.normal(size=(6, 6)))[0][:, :5]
    scores = 1e5 * (rng.normal(size=(60, 5)) * np.array([1.0, 0.5, 0.3, 0.1, 0.05])) @ span.T
    xi = scores.T @ rng.normal(size=60)
    standard = rng.normal(size=6)

    def parts(dtype: jx.DTypeLike):
        held: list[Array] = []
        metric = BlockMetric.of(
            jx.asarray(scores, dtype), 7.0, lambda inverse: held.append(inverse) or inverse[..., 0]
        )
        risen = metric.sharp(Cotangent(jx.asarray(xi, dtype))).value
        drawn = jx.einsum("pk,k->p", metric.root, jx.asarray(standard, dtype))
        assert risen.dtype == dtype
        return (np.asarray(v, np.float64) for v in (risen, metric.root, held[0], drawn))

    # full single precision in the products, as the fits: the default of the GPU is coarser
    with jax.default_matmul_precision("highest"):
        form = scores.T @ scores + 7.0 * np.eye(6)
        risen, root, resolved, _ = parts(jnp.float64)
        np.testing.assert_allclose(form @ risen, xi, rtol=1e-8)
        np.testing.assert_allclose(form @ root @ root.T, np.eye(6), atol=1e-4)
        single, single_root, single_resolved, _ = parts(jnp.float32)
        off = single - risen
        assert off @ form @ off < 1e-4 * (risen @ form @ risen)
        # a draw of the noise costs tr(Rᵀ G R) = 6 in G, also with the root of single precision
        assert abs(np.trace(single_root.T @ form @ single_root) - 6.0) < 0.06
        # on the span of the scores the inverse the divergence is given is G⁻¹, to a part in ten
        # in single precision (4% measured, along the weakest of the directions of the scores)
        exact = span.T @ resolved @ span
        np.testing.assert_allclose(
            span.T @ single_resolved @ span, exact, rtol=0, atol=0.1 * np.abs(exact).max()
        )
        np.testing.assert_allclose(exact, np.linalg.inv(span.T @ form @ span), rtol=1e-6)


def test_a_step_in_the_metric_of_the_data_held_goes_to_the_mean_of_the_data():
    """Atoms of one level that start together, with no prior and no noise: a step of time
    ``c`` takes every one of them the part ``c`` of the way to the mean of the data, however
    many share them, and leaves the weights as they are."""
    data = jx.normal(jx.key(3), (40, DIMENSION), jnp.float64) + 2.0
    model = Model.geometric(1, Gaussian(0.3), dtype=jnp.float64)
    x = Point(Coordinates.centred(1, 7, DIMENSION, jnp.float64))
    terms, pace = PriorTerms(prior=0.0, dirichlet=0.0), Pace(caution=0.25, noise=0.0)
    new, _ = EMStep(Objective(terms), Held(), Whole(), pace)(x, model, data, jx.key(0))
    scale = float(model.scales.first)
    np.testing.assert_allclose(
        scale * np.asarray(leaves(new.value.levels.first.atoms)),
        np.tile(0.25 * np.asarray(data).mean(0), 7),
        rtol=1e-9,
    )
    np.testing.assert_allclose(logits(new.value)[0], logits(x.value)[0], atol=1e-12)


def test_the_data_as_atoms_are_at_no_distance_from_the_data_at_any_resolution():
    """``D_t`` (``cascade.density.resolved``): nothing for the point whose endpoints are the
    fitted data with equal weights, which is what the data are told by; above nothing for
    every atom at the origin; and that of the first no lower for a narrower kernel."""
    fitted = jx.normal(jx.key(3), (30, DIMENSION), jnp.float64) + 2.0
    held = jx.normal(jx.key(4), (20, DIMENSION), jnp.float64) + 2.0
    model = Model.geometric(1, Gaussian(VARIANCE), dtype=jnp.float64)
    resolved = Resolved.of(Whole(), fitted, held, jx.key(5))
    even = Logits(jx.zeros((30,), jnp.float64) - jnp.log(30.0))
    same = Point(Coordinates((Level(Shifts(fitted / model.scales.first), even),)))
    centred = Point(Coordinates.centred(1, 4, DIMENSION, jnp.float64))
    for t in (2.0, 0.5, VARIANCE):
        np.testing.assert_allclose(resolved(same, model.at(t), held), 0.0, atol=1e-10)
        assert float(resolved(centred, model.at(t), held)) > 0.5
    scored = Evaluation(Whole(), None, resolved)(centred, model.at(0.5), RealData(held))
    np.testing.assert_allclose(scored.resolved, resolved(centred, model.at(0.5), held))
    assert not bool(
        jnp.isfinite(Evaluation(Whole(), None)(centred, model, RealData(held)).resolved)
    )


def test_the_tangled_metric_of_shifts_is_that_of_the_data_held():
    """A row of a shift is one coordinate: the two metrics give one step."""
    model, x, data = scene(2, 4, False)
    terms, pace = PriorTerms(prior=1e-3, dirichlet=1e-3), Pace(caution=0.3, noise=0.0)
    alone, _ = EMStep(Objective(terms), Held(), Whole(), pace)(x, model, data, jx.key(0))
    together, _ = EMStep(Objective(terms), Tangled(), Whole(), pace)(x, model, data, jx.key(0))
    np.testing.assert_allclose(leaves(together), leaves(alone), rtol=1e-9, atol=1e-12)


def test_a_step_in_the_tangled_metric_is_a_newton_step_of_the_last_level():
    """Affine maps of two levels, the shares held: for the atoms of the last level the
    metric is the second differential of the objective in their rows, whole, so that
    ``G⁻¹ dF`` is where a Newton step goes; the diagonal metric is not."""
    model, x, data = scene(2, 6, True)
    terms = PriorTerms(prior=1e-3, dirichlet=0.0)
    objective, found = Objective(terms), expected(x, model, data, Whole())
    first, last = x.value.levels
    assert isinstance(last.atoms, AffineMaps)
    rows = last.atoms.rows()

    def held(given: Array) -> Array:
        moved = Level(AffineMaps.of_rows(given.reshape(rows.shape)), last.logits)
        return objective(Coordinates((first, moved)), model, found, data)

    flat = rows.reshape(-1)
    newton = jx.asarray(np.linalg.solve(jx.hessian(held, flat), jx.grad(held)(flat)))
    xi = differential(lambda c: objective(c, model, found, data), x)[1]
    risen = Tangled().at(x, model, found, data, terms).sharp(xi).value.levels[LevelIdx(1)]
    assert isinstance(risen.atoms, AffineMaps)
    np.testing.assert_allclose(risen.atoms.rows().reshape(-1), newton, rtol=1e-6, atol=1e-9)
    alone = Held().at(x, model, found, data, terms).sharp(xi).value.levels[LevelIdx(1)]
    assert isinstance(alone.atoms, AffineMaps)
    assert float(jnp.max(jnp.abs(alone.atoms.rows().reshape(-1) - newton))) > 1e-3


# ------------------------------------------------------------------ the levels taken apart
def test_with_one_level_the_levels_apart_are_the_paths():
    """A level alone has nothing to be apart from: the bound is the likelihood, and a step is
    that of the paths in the metric of the data held."""
    model, x, data = scene(1, 4, False)
    found = Factorized(3).found(x, model, data)
    whole = expected(x, model, data, Whole())
    np.testing.assert_allclose(found.bound, whole.log_likelihood, rtol=1e-9)
    np.testing.assert_allclose(found.shares[LevelIdx(0)], whole.shares, rtol=1e-9)
    terms, pace = PriorTerms(prior=0.7, dirichlet=1.3), Pace(caution=0.2, noise=0.0)
    new, info = FactorizedStep(Objective(terms), Factorized(3), pace)(x, model, data, jx.key(0))
    old, told = EMStep(Objective(terms), Held(), Whole(), pace)(x, model, data, jx.key(0))
    np.testing.assert_allclose(leaves(new), leaves(old), rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(info.potential, told.potential, rtol=1e-9)


def test_the_levels_apart_bound_the_likelihood_and_every_atom_has_its_share():
    """With more levels the bound is below the likelihood and rises with the sweeps; the
    shares of a level sum to one, and atoms that are one have the same."""
    model, x, data = scene(2, 3, False)
    whole = expected(x, model, data, Whole()).log_likelihood
    once, more = Factorized(1).found(x, model, data), Factorized(6).found(x, model, data)
    assert bool(jnp.all(more.bound <= whole + 1e-9))
    assert bool(jnp.all(more.bound >= once.bound - 1e-9))
    for shares in more.shares:
        np.testing.assert_allclose(jnp.sum(shares, axis=1), 1.0, rtol=1e-9)
    cold = model.at(1e-4)  # a datum has one path: nothing is given up where it is found,
    gaps = (
        expected(x, cold, data, Whole()).log_likelihood - Factorized(6).found(x, cold, data).bound
    )
    assert float(jnp.mean(gaps < 1e-3)) >= 0.75  # and the sweeps may settle on another
    together = Point(Coordinates.centred(2, 5, DIMENSION, jnp.float64))
    same = Factorized(2).found(together, model, data)
    for shares in same.shares:
        np.testing.assert_allclose(shares, 0.2, rtol=1e-9)
    np.testing.assert_allclose(
        same.bound, expected(together, model, data, Whole()).log_likelihood, rtol=1e-9
    )


# ------------------------------------------------------------------ the budget of a level
def test_a_level_over_its_budget_is_drawn_in_by_one_factor():
    """``U_l`` is the mean square of the shifts of the level under its weights; a level over
    one is scaled to one, its weights and a level within its budget left as they were."""
    _, x, _ = scene(2, 4, False)
    wide, near = x.value.levels[LevelIdx(0)], x.value.levels[LevelIdx(1)]
    levels = (
        Level(Shifts.of_rows(3.0 * wide.atoms.rows()), wide.logits),
        Level(Shifts.of_rows(0.1 * near.atoms.rows()), near.logits),
    )
    given = Point(Coordinates(levels))
    used = Budget().used(given.value)
    for level, found in zip(levels, used, strict=True):
        weights = np.exp(np.asarray(level.logits.log_weights()))
        squares = np.sum(np.asarray(level.atoms.rows()) ** 2, axis=(1, 2))
        np.testing.assert_allclose(found, np.sum(weights * squares), rtol=1e-12)
    assert float(used[LevelIdx(0)]) > 1.0 > float(used[LevelIdx(1)])
    held = Budget().held(given)
    after = Budget().used(held.value)
    np.testing.assert_allclose(after[LevelIdx(0)], 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        held.value.levels[LevelIdx(0)].atoms.rows(),
        levels[0].atoms.rows() / np.sqrt(float(used[LevelIdx(0)])),
        rtol=1e-12,
    )
    np.testing.assert_array_equal(leaves(held.value.levels[LevelIdx(1)]), leaves(levels[1]))
    np.testing.assert_array_equal(logits(held.value), logits(given.value))
    with pytest.raises(NotImplementedError):
        Budget().used(scene(2, 3, True)[1].value)


def test_a_budgeted_step_is_the_step_held_to_the_budgets():
    """The point after it is that of the step it is made with, drawn in; what it tells is
    what that step told."""
    model, x, data = scene(2, 4, False)
    wide = Point(
        Coordinates(
            x.value.levels.map(
                lambda level: Level(Shifts.of_rows(2.0 * level.atoms.rows()), level.logits)
            )
        )
    )
    terms, pace = PriorTerms(prior=0.01, dirichlet=1.0), Pace(caution=0.2, noise=0.0)
    for plain in (
        EMStep(Objective(terms), Held(), Whole(), pace),
        FactorizedStep(Objective(terms), Factorized(3), pace),
    ):
        free, told = plain(wide, model, data, jx.key(0))
        kept, info = BudgetedStep(plain)(wide, model, data, jx.key(0))
        np.testing.assert_allclose(leaves(kept), leaves(Budget().held(free)), rtol=1e-12)
        np.testing.assert_allclose(info.potential, told.potential, rtol=1e-12)
        assert all(float(used) <= 1.0 + 1e-12 for used in Budget().used(kept.value))
        assert any(float(used) > 1.0 for used in Budget().used(free.value))


# ------------------------------------------------------------------ the paths drawn
def often(paths: Paths, counts: tuple[int, ...]) -> NDArray[np.float64]:
    """``(B, Π Q)``: how often each path of ``Whole`` is among those of ``paths``."""
    index = np.zeros(paths.value.shape[:2], int)
    for level, count in enumerate(counts):
        index = index * count + np.asarray(paths.value[..., level])
    listed = [np.bincount(row, minlength=int(np.prod(counts))) for row in index]
    return np.stack(listed) / index.shape[1]


@pytest.mark.parametrize("depth", [1, 2])
def test_paths_are_drawn_as_often_as_the_whole_sum_shares_them(depth: int):
    """With many paths drawn a path is in the list as often as its share of the whole sum,
    and what is told of ``log p`` is that of the whole sum; with one level it is so exactly,
    however few are drawn."""
    model, x, data = scene(depth, 3, False)
    whole = expected(x, model.at(0.05), data, Whole())
    found = Drawn(20000).expected(x, model.at(0.05), data, jx.key(3))
    np.testing.assert_allclose(often(found.paths, (3,) * depth), whole.shares, atol=0.02)
    np.testing.assert_allclose(found.log_likelihood, whole.log_likelihood, atol=0.05)
    np.testing.assert_allclose(jnp.sum(found.shares, axis=1), 1.0, rtol=1e-12)
    if depth == 1:
        few = Drawn(2).expected(x, model.at(0.05), data, jx.key(4))
        np.testing.assert_allclose(few.log_likelihood, whole.log_likelihood, rtol=1e-9)


def test_atoms_that_are_one_are_drawn_as_their_weights_are():
    """Every atom of every level at the origin, with unequal weights: the heaviest paths are
    those of the heaviest atoms alone, and the paths drawn take every atom of every level as
    often as its weight."""
    model, _, data = scene(2, 4, False)
    rising = jx.asarray(np.linspace(1.0, 4.0, 4))
    uneven = Logits(jnp.log(rising / jnp.sum(rising)))
    still = Coordinates.centred(2, 4, DIMENSION, jnp.float64)
    x = Point(Coordinates(still.levels.map(lambda level: Level(level.atoms, uneven))))
    heaviest = Beam(4, 8).found(x.value, model, data)
    assert set(np.unique(np.asarray(heaviest.value[..., 0]))) != set(range(4))
    drawn = Drawn(400).expected(x, model, data, jx.key(5)).paths
    for level in range(2):
        took = np.bincount(np.asarray(drawn.value[..., level]).reshape(-1), minlength=4)
        np.testing.assert_allclose(took / took.sum(), rising / jnp.sum(rising), atol=0.01)


def test_a_drawn_step_is_the_step_of_the_paths_drawn():
    """The step is that of ``EMStep`` with the E-step of the draws."""
    model, x, data = scene(2, 4, False)
    terms, pace = PriorTerms(prior=0.7, dirichlet=1.3), Pace(caution=0.2, noise=0.0)
    step = EMStep(Objective(terms), Held(), Whole(), pace)
    new, info = DrawnStep(step, Drawn(16))(x, model, data, jx.key(0))
    found = Drawn(16).expected(x, model, data, jx.fold_key(jx.key(0), 1))
    old, told = step.moved(x, model, found, data, jx.key(0))
    np.testing.assert_allclose(leaves(new), leaves(old), rtol=1e-10)
    np.testing.assert_allclose(info.potential, told.potential, rtol=1e-10)


# ------------------------------------------------------------------ two levels open
@pytest.mark.parametrize("depth", [2, 3])
def test_the_sum_over_the_pairs_is_the_sum_over_every_path(depth: int):
    """With every prefix kept the sum over the pairs of the last two levels is the whole
    sum, and a step with it is the step of every path in the metric of the data held."""
    model, x, data = scene(depth, 3, False)
    cold = model.at(0.05)
    paired = Paired(Ahead(3**depth), part=7)
    whole = expected(x, cold, data, Whole())
    found = paired.summed(x, cold, data)
    np.testing.assert_allclose(found.log_likelihood, jnp.sum(whole.log_likelihood), rtol=1e-10)
    terms, pace = PriorTerms(prior=0.7, dirichlet=1.3), Pace(caution=0.2, noise=0.0)
    listed = EMStep(Objective(terms), Held(), Whole(), pace)
    new, info = PairedStep(Objective(terms), paired, pace, listed)(x, cold, data, jx.key(0))
    old, told = listed(x, cold, data, jx.key(0))
    np.testing.assert_allclose(leaves(new), leaves(old), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(info.potential, told.potential, rtol=1e-10)
    np.testing.assert_allclose(info.log_likelihood, told.log_likelihood, rtol=1e-10)


def test_the_prefixes_kept_are_the_heaviest_and_end_with_every_atom():
    """Every prefix kept: the paths found are every path, each once."""
    model, x, data = scene(3, 3, False)
    paths = np.asarray(Ahead(9).found(x.value, model.at(0.05), data[:2]).value)
    assert paths.shape == (2, 27, 3)
    assert len({tuple(path) for path in paths[0]}) == 27


def test_the_levels_open_are_those_that_have_come_apart_and_the_one_after():
    """Levels of one atom are not apart, whatever their copies; the cascade fitted ends a
    level after the last that is, counted from the first on."""
    model = Model.unscaled(4, Gaussian(VARIANCE), jnp.float64).at(0.01)
    still = Coordinates.centred(4, 3, DIMENSION, jnp.float64)
    wide = jx.asarray(np.eye(3, DIMENSION))

    def having(apart: tuple[bool, ...]) -> Point[Coordinates]:
        return Point(
            Coordinates(
                tuple(
                    Level(Shifts(wide) if came else level.atoms, level.logits)
                    for came, level in zip(apart, still.levels, strict=True)
                )
            )
        )

    told = {
        (False, False, False, False): 1,
        (True, False, False, False): 2,
        (True, True, False, False): 3,
        (False, True, True, True): 1,
        (True, True, True, True): 4,
    }
    for apart, count in told.items():
        assert int(Opened().count(having(apart), model)) == count
    moved = Level(Shifts(wide * 0.0 + 5.0), still.levels.first.logits)
    together = Point(Coordinates((moved, *tuple(still.levels)[1:])))
    assert int(Opened().count(together, model)) == 1


# ------------------------------------------------------------------ a fit with no scales
def test_with_no_scales_a_path_ends_at_the_sum_of_its_atoms():
    """Every scale one: the endpoint of a path of shifts is the sum of the shifts it takes,
    whatever the order of the levels."""
    _, x, _ = scene(3, 4, False)
    model = Model.unscaled(3, Gaussian(VARIANCE), jnp.float64)
    taken = jx.asarray([[0, 1, 2], [3, 3, 0]])
    ends = np.asarray(model.reached(x.value, Paths(taken)).endpoint)
    rows = [np.asarray(level.atoms.rows())[:, :, 0] for level in x.value.levels]
    summed = sum(rows[level][np.asarray(taken[:, level])] for level in range(3))
    np.testing.assert_allclose(ends, summed, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(jnp.stack(tuple(model.scales))), 1.0)


# ------------------------------------------------------------------ the level fitted at t
def test_the_level_fitted_is_the_finest_with_its_scale_squared_above_t():
    """Scales 1/2, 1/4, 1/8: the bands end at 1/16 and 1/64; above the first scale squared
    and below the last the level is the first and the last."""
    model = Model.geometric(3, Gaussian(VARIANCE), dtype=jnp.float64)
    for t, level in [(1.0, 0), (0.25, 0), (0.1, 0), (0.0625, 1), (0.02, 1), (0.015, 2), (1e-6, 2)]:
        assert int(Current().level(model.at(t))) == level


def test_a_step_of_the_level_fitted_is_the_step_of_the_cascade_up_to_it():
    """With the last level fitted the step is that of the whole cascade; with the first, that
    of the first level alone, the others as they were; and the point is scored so."""
    model, x, data = scene(3, 3, False)
    terms, pace = PriorTerms(prior=0.7, dirichlet=1.3), Pace(caution=0.2, noise=0.0)
    step = EMStep(Objective(terms), Held(), Fan(2), pace)
    cold = model.at(1e-3)
    new, info = CurrentStep(step)(x, cold, data, jx.key(0))
    old, told = step(x, cold, data, jx.key(0))
    np.testing.assert_allclose(leaves(new), leaves(old), rtol=1e-10)
    np.testing.assert_allclose(info.potential, told.potential, rtol=1e-10)
    np.testing.assert_allclose(leaves(info.drift), leaves(told.drift), rtol=1e-10)
    hot = model.at(0.2)
    first, alone = Current().upto(1, x, hot)
    new, info = CurrentStep(step)(x, hot, data, jx.key(0))
    old, told = step(first, alone, data, jx.key(0))
    np.testing.assert_allclose(leaves(new.value.levels.first), leaves(old), rtol=1e-10)
    for after, before in list(zip(new.value.levels, x.value.levels, strict=True))[1:]:
        np.testing.assert_array_equal(leaves(after), leaves(before))
    np.testing.assert_allclose(info.potential, told.potential, rtol=1e-10)
    assert float(jnp.sum(jnp.abs(leaves(info.drift)))) > 0.0
    truth = (x, model)
    plain, banded = Evaluation(Fan(2), truth), Evaluation(Fan(2), truth, None, Current())
    held = RealData(data)
    np.testing.assert_allclose(banded(x, cold, held).score, plain(x, cold, held).score, rtol=1e-10)
    np.testing.assert_allclose(
        banded(x, hot, held).score, plain(first, alone, held).score, rtol=1e-10
    )
    np.testing.assert_allclose(
        banded(x, hot, held).reference, plain(x, hot, held).score, rtol=1e-10
    )
