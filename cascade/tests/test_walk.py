"""The Langevin walk (``cascade``): the types, and the closed forms against automatic
differentiation of the whole sum over paths and the recursion of the model written out.
Run: python -m pytest cascade/test_walk.py -q"""

import dataclasses
import importlib
from collections.abc import Callable
from typing import NamedTuple, is_protocol

from cascade import jx

jx.double_precision()

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax import Array  # noqa: E402
from jaxtyping import PRNGKeyArray  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from cascade.annealing import (  # noqa: E402
    Best,
    Cooling,
    Heated,
    Sampler,
    Settle,
    Settling,
    Stage,
    Stride,
    annealed,
)
from cascade.euclidean import (  # noqa: E402
    LEAST_LOGIT,
    AffineMaps,
    Coordinates,
    Level,
    Logits,
    Shifts,
)
from cascade.expectation import Expected, expected  # noqa: E402
from cascade.gaussian import Gaussian  # noqa: E402
from cascade.geometry import Cotangent, Frozen, Point, Tangent  # noqa: E402
from cascade.index import AtomIdx, LevelIdx, Paths, PerLevel  # noqa: E402
from cascade.metric import (  # noqa: E402
    Blocks,
    Diagonal,
    Fisher,
    empirical_fisher,
    seen_by_levels,
)
from cascade.model import Model  # noqa: E402
from cascade.objective import Objective, PriorTerms  # noqa: E402
from cascade.riemannian import (  # noqa: E402
    BlockMetric,
    DiagonalForm,
    DiagonalMetric,
    differential,
    pair,
)
from cascade.search import Beam, Whole  # noqa: E402
from cascade.stiffness import stiffest  # noqa: E402
from cascade.walk import (  # noqa: E402
    Pace,
    Walk,
    begun,
    rested,
    retracted,
    stepped,
    traced,
    unrest,
)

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
    ``G`` and its partial (the top of ``cascade.metric``)."""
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
    names = "annealing euclidean expectation index metric model objective search walk"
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
    start = begun(x)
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
        (start, "point"),
        (start.sway, "drift"),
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
    model = Model(jx.asarray([0.5, 0.25, 0.125]), Gaussian(VARIANCE))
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


# -------------------------------------------------------------------------------- the walk
@RULES
def test_with_every_path_a_step_is_the_step_written_out(affine: bool):
    """One step without noise, with every path kept: ``x ← R(x − c dF / G)`` with ``dF`` and
    ``G`` those of automatic differentiation, and the potential is ``F`` at the point."""
    model, x, data = scene(2, 3, affine)
    terms, pace = PriorTerms(prior=0.7, dirichlet=1.3), Pace(caution=0.2, noise=0.0)
    exact = exactly(x, model, data, terms)
    new, value = stepped(
        begun(x), model, data, jx.key(0), Objective(terms), pace, Whole(), Diagonal()
    )
    moved = retracted(Point(exact.shaped(exact.flat - 0.2 * exact.differential / exact.weight)))
    np.testing.assert_allclose(leaves(new.point), leaves(moved), rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(value, exact.value, rtol=1e-10)
    np.testing.assert_allclose(new.time, 0.2, rtol=1e-12)
    assert float(unrest(new)) == 0.0


@RULES
def test_with_every_path_the_drift_and_the_noise_are_those_written_out(affine: bool):
    """One step with noise: the drift is ``−c dF / G + ε c ∂(1/G)`` and the variance of the
    noise of every coordinate ``2 ε c / G``, with ``dF``, ``G`` and its partial those of
    automatic differentiation."""
    model, x, data = scene(2, 3, affine)
    terms, pace = PriorTerms(prior=0.7, dirichlet=1.3), Pace(caution=jx.asarray(0.2), noise=1.0)
    exact = exactly(x, model, data, terms)
    new, _ = stepped(begun(x), model, data, jx.key(0), Objective(terms), pace, Whole(), Diagonal())
    drift = -0.2 * exact.differential / exact.weight - 0.2 * exact.slope / exact.weight**2
    np.testing.assert_allclose(leaves(new.sway.drift), drift, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(leaves(new.sway.variance), 0.4 / exact.weight, rtol=1e-9)
    assert float(unrest(new)) > 0.0
    assert float(unrest(rested(new))) == 0.0
    assert not np.allclose(leaves(new.point), leaves(x))


@RULES
def test_steps_on_paths_found_anew(affine: bool):
    """A block of steps with a beam, compiled: the trace is the potential each step was taken
    from, the logits stay ``log w``, and without noise the potential falls."""
    model, x, data = scene(3, 3, affine)
    terms, search = PriorTerms(), Beam(4, 8)

    def block(walk: Walk, pace: Pace) -> tuple[Walk, Array]:
        return traced(walk, model, data, jx.key(0), Objective(terms), pace, search, 50, Diagonal())

    run = jx.compiled(block)
    ended, trace = run(begun(x), Pace(noise=0.0))
    first = Objective(terms).potential(x, model, expected(x, model, data, search))
    np.testing.assert_allclose(trace[0], first, rtol=1e-10)
    np.testing.assert_allclose(ended.time, 50 * 0.1, rtol=1e-12)
    assert float(trace[-1]) < float(trace[0])
    for given in logits(ended.point.value):
        np.testing.assert_allclose(jx.logsumexp(given), 0.0, atol=1e-10)
    shaken, _ = run(begun(x), Pace())
    assert bool(jnp.all(jnp.isfinite(leaves(shaken.point))))
    assert float(unrest(shaken)) > 0.0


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

    def advanced(present: Walk, key: PRNGKeyArray) -> tuple[Walk, Point[Coordinates]]:
        after, _ = stepped(present, hot, data, key, Objective(terms), pace, Whole(), Diagonal())
        return after, after.point

    def warmed(walk: Walk) -> Walk:
        objective = Objective(terms)
        return traced(walk, hot, data, jx.key(3), objective, pace, Whole(), 5000, Diagonal())[0]

    def visited(first: Walk, keys: PRNGKeyArray) -> Point[Coordinates]:
        return jx.scan(advanced, first, keys)[1]

    start = jx.compiled(warmed)(begun(x))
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
def sampler_of(noise: float, steps: int = 5) -> Sampler:
    pace = Pace(caution=jx.asarray(0.1), noise=jx.asarray(noise))  # arrays, as a run gives
    return Sampler(Objective(), pace, Whole(), steps)


def test_the_temperatures_of_a_cooling_fall_by_a_fixed_factor_and_end_at_the_cold_one():
    np.testing.assert_allclose(
        Cooling(hot=10.0, cold=1.0, step=0.5).temperatures(), [10.0, 5.0, 2.5, 1.25, 1.0]
    )
    assert Cooling(hot=0.5, cold=1.0).temperatures() == (1.0,)


def test_heated_data_have_noise_of_the_variance_t_less_their_own():
    data, blur = jx.ones((4, 2)), jx.asarray(np.arange(8.0).reshape(4, 2))
    heated = Heated(data, blur, 0.25, Gaussian(1.0))
    np.testing.assert_allclose(heated.at(1.25), data + blur)
    np.testing.assert_allclose(heated.at(0.25), data)
    assert Heated(data, None, 0.25, Gaussian(1.0)).at(1.25) is data
    np.testing.assert_allclose(Heated(data, blur, 0.0, Gaussian(1.0)).at(4.0), data + 2.0 * blur)


def test_a_settling_goes_on_until_at_rest_or_out_of_blocks_or_not_a_number():
    walk = begun(scattered(jx.key(0), 2, 2, False))
    rule = Settle(fall=1.0, rest=4.0, most=3)

    def after(blocks: int, potential: float, fell: float, restless: float) -> Settling:
        return Settling(walk, *(jx.asarray(v) for v in (blocks, potential, fell, restless)))

    assert bool(Settling.at(walk).unfinished(rule))
    assert bool(after(1, 5.0, 2.0, 0.0).unfinished(rule))  # still falling
    assert bool(after(1, 5.0, 0.5, 9.0).unfinished(rule))  # still drifting
    assert not bool(after(1, 5.0, 0.5, 3.0).unfinished(rule))  # at rest
    assert not bool(after(3, 5.0, 2.0, 0.0).unfinished(rule))  # out of blocks
    assert not bool(after(1, jnp.nan, jnp.nan, 0.0).unfinished(rule))
    assert not bool(after(1, jnp.nan, jnp.nan, 0.0).finite)


@RULES
def test_one_block_of_a_settling_is_a_block_of_the_walk(affine: bool):
    model, x, data = scene(2, 3, affine)
    sampler, key = sampler_of(noise=1.0), jx.key(3)
    settling = sampler.settled(begun(x), model, data, key, Settle(most=1))
    walk, trace = traced(
        begun(x),
        model,
        data,
        jx.fold_key(key, 0),
        sampler.objective,
        sampler.pace,
        Whole(),
        5,
        Diagonal(),
    )
    assert int(settling.blocks) == 1
    np.testing.assert_allclose(leaves(settling.walk.point), leaves(walk.point), rtol=1e-12)
    np.testing.assert_allclose(settling.potential, jnp.mean(trace), rtol=1e-12)
    np.testing.assert_allclose(settling.unrest, unrest(walk), rtol=1e-12)
    assert float(settling.walk.time) == 0.0 and not bool(settling.unfinished(Settle(most=1)))


@RULES
def test_without_noise_a_walk_settles_where_the_potential_no_longer_falls(affine: bool):
    model, x, data = scene(2, 3, affine)
    rule = Settle(fall=1e-3, most=400)
    settling = sampler_of(noise=0.0).settled(begun(x), model, data, jx.key(0), rule)
    assert bool(settling.settled(rule)) and 1 < int(settling.blocks) < 400
    assert 0.0 <= float(settling.fell) <= 1e-3 and float(settling.unrest) == 0.0


def test_a_cooling_settles_the_walk_at_every_temperature_in_turn():
    model, x, data = scene(2, 3, False)
    cooling = Cooling(hot=4.0 * VARIANCE, cold=VARIANCE, step=0.5)
    blur = jx.normal(jx.key(5), data.shape, data.dtype)
    stages = list(
        annealed(
            sampler_of(noise=1.0),
            begun(x),
            model,
            Heated(data, blur, VARIANCE, Gaussian(VARIANCE)),
            cooling,
            Settle(most=2),
            jx.key(1),
        )
    )
    assert [stage.temperature for stage in stages] == list(cooling.temperatures())
    assert [float(stage.model.seen.temperature) for stage in stages] == list(cooling.temperatures())
    assert [stage.taken for stage in stages] == list(
        np.cumsum([5 * int(stage.settling.blocks) for stage in stages])
    )
    assert stages[-1].batch is data or np.array_equal(stages[-1].batch, data)
    again = sampler_of(noise=1.0).settled(
        stages[0].settling.walk, stages[1].model, stages[1].batch, jx.split_key(jx.key(1), 3)[1],
        Settle(most=2),
    )  # fmt: skip
    np.testing.assert_allclose(
        leaves(again.walk.point), leaves(stages[1].settling.walk.point), rtol=1e-9
    )


def test_a_cooling_stops_where_the_potential_is_no_number():
    model, x, data = scene(2, 3, False)
    stages = annealed(
        sampler_of(noise=1.0),
        begun(x),
        model,
        Heated(data.at[0, 0].set(jnp.nan), None, VARIANCE, Gaussian(VARIANCE)),
        Cooling(VARIANCE, VARIANCE),
        Settle(),
        jx.key(1),
    )
    with pytest.raises(FloatingPointError):
        next(stages)


def test_the_best_stage_is_kept_and_the_stages_since_counted():
    model, x, data = scene(2, 3, False)
    stage = Stage(1.0, model, data, Settling.at(begun(x)), 0, Pace())
    other = Stage(0.5, model, data, Settling.at(begun(x)), 0, Pace())
    best = Best.none()
    assert not best.spent(1)
    best = best.given(stage, 3.0)
    assert best.stage is stage and best.worse == 0 and not best.spent(1)
    best = best.given(other, 3.0).given(other, 4.0)
    assert best.stage is stage and best.score == 3.0 and best.worse == 2
    assert best.spent(2) and not best.spent(3)
    assert best.given(other, 2.0).stage is other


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
    new, _ = stepped(begun(x), model, data, jx.key(0), objective, pace, Whole(), Blocks())
    moved = retracted(x + Tangent((-0.2) * blocks.sharp(xi).value))
    np.testing.assert_allclose(leaves(new.point), leaves(moved), rtol=1e-8, atol=1e-11)


def test_a_settling_takes_its_steps_in_the_metric_of_its_sampler():
    model, x, data = scene(2, 3, True)
    pace = Pace(caution=jx.asarray(0.1), noise=jx.asarray(1.0))
    sampler = Sampler(Objective(), pace, Whole(), 5, Blocks())

    def settle(walk: Walk, key: PRNGKeyArray) -> Settling:
        return sampler.settled(walk, model, data, key, Settle(most=2))

    settled = jx.compiled(settle)
    settling = settled(begun(x), jx.key(3))
    assert int(settling.blocks) == 2 and bool(settling.finite)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jx.tree_leaves(settling.walk.point))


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


def test_a_stride_gives_every_temperature_its_pace_and_its_time():
    """``c = κ · 2 / λ`` and no more than the most; whole blocks that take the time; and a
    cooling with a stride takes those blocks at every temperature, at the pace it reports."""
    stride = Stride(share=0.5, most=0.3, time=1.0, products=6)
    assert float(stride.pace(10.0, 1.0).caution) == 0.1
    assert float(stride.pace(1.0, 1.0).caution) == 0.3 == float(stride.pace(-1.0, 1.0).caution)
    assert stride.blocks(Pace(0.1), 5, 9) == 2 and stride.blocks(Pace(0.3), 5, 9) == 1
    assert stride.blocks(Pace(0.001), 5, 9) == 9
    model, x, data = scene(2, 3, True)
    stages = list(
        annealed(
            sampler_of(1.0),
            begun(x),
            model,
            Heated(data, None, 0.0, Gaussian(VARIANCE)),
            Cooling(VARIANCE, VARIANCE / 2.0, 0.25),
            Settle(),
            jx.key(2),
            stride,
        )
    )
    for stage in stages:
        caution = float(stage.pace.caution)
        assert 0.0 < caution <= 0.3
        assert int(stage.settling.blocks) == stride.blocks(stage.pace, 5, 200)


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
