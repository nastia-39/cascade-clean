"""``langevin.refactor``, ``langevin.model`` and ``langevin.search``: the types, the closed
forms against those of ``langevin.dynamics`` and against automatic differentiation, and that
with every path kept a step is the step of the dynamics.
Run: python -m pytest langevin/test_refactor.py -q"""

import dataclasses

import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from clear import jx  # noqa: E402
from clear.geometry import Cotangent, Frozen, Point, Tangent  # noqa: E402
from clear.metric import differential, pair  # noqa: E402
from langevin import dynamics, refactor  # noqa: E402
from langevin.euclidean import AffineMaps, Coordinates, Level, Logits, Shifts  # noqa: E402
from langevin.index import AtomIdx, LevelIdx, Paths, PerLevel  # noqa: E402
from langevin.model import Model  # noqa: E402
from langevin.refactor import (  # noqa: E402
    Beam,
    EmpiricalFisher,
    Pace,
    Terms,
    Whole,
    as_cascade,
    begun,
    expected,
    from_prior,
    objective,
    parted,
    potential,
    rested,
    retracted,
    stepped,
    traced,
    unrest,
)

DIMENSION, VARIANCE, COUNT = 3, 0.05, 40
RULES = pytest.mark.parametrize("affine", [False, True])


def scene(depth, atoms, affine, seed=0):
    """A cascade of the prior with unequal weights, and data near its endpoints."""
    drawn = dynamics.from_prior(
        jx.key(seed), depth, atoms, DIMENSION, VARIANCE, jnp.float64, affine=affine
    )
    uneven = jnp.linspace(1.0, 2.0, atoms) / jnp.sum(jnp.linspace(1.0, 2.0, atoms))
    cascade = drawn.with_levels(tuple(level.with_weights(uneven) for level in drawn.levels))
    data = jax.vmap(cascade.sample)(jx.split_key(jx.key(seed + 1), COUNT))
    return cascade, data


def leaves(tree):
    return jnp.concatenate([leaf.reshape(-1) for leaf in jx.tree_leaves(tree)])


def packed(model, coordinates):
    """The atoms of every level as ``langevin.dynamics`` holds them."""
    return as_cascade(model, Point(coordinates)).atoms


def logits(coordinates):
    return tuple(level.logits.value for level in coordinates.levels)


# ------------------------------------------------------------------------------- the types
def test_the_sums_of_the_coordinates_and_of_the_types():
    """Elements of one space add coordinate by coordinate; a point and a tangent make a
    point, tangents and covectors each make a vector space, and no other sum is written."""
    a = Coordinates(
        (
            Level(Shifts(jnp.ones((2, 3))), Logits(jnp.zeros(2))),
            Level(AffineMaps(jnp.ones((4, 3)), jnp.ones((4, 3, 3))), Logits(jnp.ones(4))),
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
    assert isinstance(drawn.levels[LevelIdx(1)].atoms, AffineMaps)
    assert drawn.levels[LevelIdx(1)].atoms.matrix.shape == (4, 3, 3)
    assert (a.depth, a.dimension, a.translated) == (2, 3, False)
    there = Point(a) + Tangent(b)
    assert isinstance(there, Point) and not isinstance(there, Tangent)
    np.testing.assert_allclose(leaves(there), 3.0 * leaves(a))
    step = jnp.asarray(0.5) * Tangent(b) - Tangent(a)
    assert isinstance(step, Tangent)
    np.testing.assert_allclose(leaves(step), 0.0)
    assert isinstance(Cotangent(a) + Cotangent(b), Cotangent)
    np.testing.assert_allclose(pair(Cotangent(a), Tangent(b)), a.dot(b))
    assert not hasattr(Point(a), "__sub__") and not hasattr(Point(a), "__rmul__")
    with pytest.raises(TypeError):
        Tangent(a) + Point(b)  # pyright: ignore[reportOperatorIssue]
    with pytest.raises(TypeError):
        Tangent(a) + Cotangent(b)  # pyright: ignore[reportOperatorIssue]


def test_the_sizes_of_a_space_are_in_its_elements():
    """The sizes are read from the arrays and are part of what the element is: elements of
    spaces of different sizes do not add, and an element of the wrong shape is not made."""
    shifts = Shifts(jnp.ones((4, 3)))
    assert (shifts.count, shifts.dimension) == (4, 3)
    maps = AffineMaps(jnp.ones((4, 3)), jnp.ones((4, 3, 3)))
    assert (maps.count, maps.dimension) == (4, 3)
    assert Logits(jnp.ones(4)).count == 4
    with pytest.raises(ValueError):
        shifts + Shifts(jnp.ones((1, 3)))
    with pytest.raises(ValueError):
        shifts + Shifts(jnp.ones((4, 1)))
    with pytest.raises((ValueError, TypeError)):
        Level(shifts, Logits(jnp.ones(4))) + Level(maps, Logits(jnp.ones(4)))
    with pytest.raises(ValueError):
        AffineMaps(jnp.ones((4, 3)), jnp.ones((4, 3, 2)))
    with pytest.raises(ValueError):
        Shifts(jnp.ones(3))
    with pytest.raises(ValueError):
        Level(shifts, Logits(jnp.ones(5)))
    with pytest.raises(ValueError):
        Coordinates(
            (
                Level(shifts, Logits(jnp.ones(4))),
                Level(Shifts(jnp.ones((4, 2))), Logits(jnp.ones(4))),
            )
        )


def test_nothing_can_be_changed_once_made():
    """No field is set, added or deleted, on the coordinates, the three types, the model or
    the walk; and an array of NumPy given to an element is copied, so that changing it later
    changes nothing."""
    for name in refactor.__all__:
        held = getattr(refactor, name)
        if isinstance(held, type):
            assert issubclass(held, eqx.Module) and issubclass(held, Frozen), name
    given = np.ones((2, 3))
    shifts = Shifts(given)
    given[0, 0] = 7.0
    assert float(shifts.value[0, 0]) == 1.0
    model, x = from_prior(jx.key(0), 2, 3, DIMENSION, VARIANCE, affine=True)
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
        (Terms(), "prior"),
        (Beam(4, 8), "size"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(held, field, getattr(held, field))
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(held, field)
        with pytest.raises(dataclasses.FrozenInstanceError):
            held.other = 1
    with pytest.raises(TypeError):
        shifts.value[0, 0] = 5.0  # pyright: ignore
    with pytest.raises(TypeError):
        x.value.levels[LevelIdx(0)] = level  # pyright: ignore


# ----------------------------------------------------------------------------- the indices
def test_what_is_numbered_by_level():
    """A ``PerLevel`` gives every level its index, the coarsest first or the finest first;
    the level after the last is none; nothing in it can be set."""
    held = PerLevel.of(("a", "b", "c"))
    assert PerLevel.of(held) is held
    assert len(held) == 3 and tuple(held) == ("a", "b", "c") and held.first == "a"
    levels = [level for level, _ in held.items()]
    assert levels == [0, 1, 2]
    assert [held[level] for level in levels] == ["a", "b", "c"]
    assert [item for _, item in held.reversed_items()] == ["c", "b", "a"]
    assert [held.after(level) for level in levels] == ["b", "c", None]
    assert [held.is_first(level) for level in levels] == [True, False, False]
    assert tuple(held.map(str.upper)) == ("A", "B", "C")
    with pytest.raises(TypeError):
        held[LevelIdx(0)] = "z"  # pyright: ignore
    with pytest.raises(dataclasses.FrozenInstanceError):
        held.each = ()  # pyright: ignore


def test_paths_are_read_by_level_and_atoms_by_atom():
    """``paths[level]`` is the atom every path takes on the level, and the atoms read with it
    are those: ``φ`` of a shift is its ``b`` and of an affine map ``b + A x``."""
    taken = jnp.asarray([[[0, 2], [1, 0]], [[2, 2], [0, 1]]])
    paths = Paths(taken)
    assert paths.shape == (2, 2)
    last = paths[LevelIdx(1)]
    assert isinstance(last, AtomIdx) and last.shape == (2, 2)
    np.testing.assert_array_equal(last.value, taken[..., 1])
    b = jnp.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(last.take(b), b[taken[..., 1]])
    states = jnp.ones((2, 2, 2))
    np.testing.assert_array_equal(Shifts(b).moves(last, states), b[taken[..., 1]])
    A = jnp.arange(12.0).reshape(3, 2, 2)
    moved = AffineMaps(b, A).moves(last, states)
    np.testing.assert_allclose(moved, b[taken[..., 1]] + jnp.sum(A[taken[..., 1]], axis=-1))
    with pytest.raises(dataclasses.FrozenInstanceError):
        paths.value = taken  # pyright: ignore


def test_the_scales_of_a_model_are_told_apart_by_level():
    """Given as an array the scales are one for every level; ``finer`` is the sum of the
    squares of those of the finer levels, none after the last."""
    model = Model(jnp.asarray([0.5, 0.25, 0.125]), VARIANCE)
    assert isinstance(model.scales, PerLevel) and len(model.scales) == 3
    np.testing.assert_allclose(jnp.stack(tuple(model.scales)), [0.5, 0.25, 0.125])
    np.testing.assert_allclose(
        jnp.stack(tuple(model.finer())), [0.25**2 + 0.125**2, 0.125**2, 0.0], rtol=1e-12
    )
    assert model.at(2.0).scales is model.scales


# ------------------------------------------------------------------------------- the model
@RULES
def test_to_a_cascade_and_back(affine):
    """A cascade parted and put together is the cascade; under the affine rule level 0 is of
    shifts and the later levels of affine maps."""
    cascade, _ = scene(3, 3, affine)
    model, x = parted(cascade)
    again = as_cascade(model, x)
    assert type(again.rule) is type(cascade.rule)
    for level, same in zip(cascade.levels, again.levels, strict=True):
        np.testing.assert_allclose(same.atoms, level.atoms, rtol=1e-12)
        np.testing.assert_allclose(same.weights, level.weights, rtol=1e-12)
    kinds = [type(level.atoms) for level in x.value.levels]
    assert kinds == ([Shifts, AffineMaps, AffineMaps] if affine else [Shifts] * 3)
    assert float(model.at(2.0).variance) == 2.0
    np.testing.assert_allclose(jnp.stack(tuple(model.at(2.0).scales)), cascade.scales)


@RULES
def test_a_point_from_the_prior(affine):
    """Equal weights, the scales ``ρ^l``, and every coordinate of every atom ``N(0, 1/d)``."""
    model, x = from_prior(jx.key(0), 3, 400, 5, VARIANCE, jnp.float64, 0.5, affine)
    np.testing.assert_allclose(jnp.stack(tuple(model.scales)), [0.5, 0.25, 0.125])
    kinds = [type(level.atoms) for level in x.value.levels]
    assert kinds == ([Shifts, AffineMaps, AffineMaps] if affine else [Shifts] * 3)
    for level in x.value.levels:
        np.testing.assert_allclose(jnp.exp(level.logits.value), 1.0 / 400, rtol=1e-12)
        for leaf in jx.tree_leaves(level.atoms):
            np.testing.assert_allclose(jnp.mean(leaf), 0.0, atol=0.03)
            np.testing.assert_allclose(jnp.var(leaf), 1.0 / 5, rtol=0.1)


@RULES
def test_the_states_along_a_path_are_those_of_the_cascade(affine):
    cascade, _ = scene(3, 3, affine)
    model, x = parted(cascade)
    paths = dynamics.every(cascade, 2).slots
    states = model.reached(x.value, Paths(paths))
    along = (*states.inputs, states.endpoint)
    assert len(states.inputs) == 3
    for place, path in enumerate(paths[0]):
        own = cascade.states(path)
        for step in range(4):
            np.testing.assert_allclose(along[step][0, place], own[step].value, atol=1e-12)
    for level, entered in states.inputs.items():
        np.testing.assert_array_equal(states.into(level), entered)


# ------------------------------------------------------------------------------ the E-step
@RULES
def test_the_e_step_finds_the_paths_anew(affine):
    """With every path the likelihood is the whole sum; a beam lists the paths of the search
    of the dynamics, distinct, with shares that sum to one, and cold and wide it holds almost
    all of the mass."""
    cascade, data = scene(3, 3, affine)
    model, x = parted(cascade)
    whole = expected(x, model, data, Whole())
    assert whole.paths.value.shape == (COUNT, 27, 3)
    assert whole.paths.shape == (COUNT, 27)
    exact = jx.vmap(
        lambda datum: jx.logsumexp(
            jx.vmap(lambda path: cascade.log_joint(datum, path))(whole.paths.value[0])
        )
    )(data)
    np.testing.assert_allclose(whole.log_likelihood, exact, rtol=1e-9)
    found = jax.jit(lambda point: expected(point, model, data, Beam(4, 12)))(x)
    theirs = dynamics.sought(cascade, data, 4, 12)
    np.testing.assert_array_equal(found.paths.value, theirs.slots)
    assert bool(jnp.all(theirs.listed))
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
    cascade, data = scene(2, 3, False)
    model, x = parted(cascade)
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
def test_the_differential_of_the_objective_is_that_of_the_listed_likelihood(affine):
    """At the point the shares were found at, ``dF`` with the shares held is the differential
    of the potential on the same paths with the shares its own; and the potential is that of
    the dynamics."""
    cascade, data = scene(2, 3, affine)
    model, x = parted(cascade)
    terms = Terms(prior=0.7, dirichlet=1.3)
    found = expected(x, model, data, Beam(4, 8))

    def own(coordinates: Coordinates):
        scores = model.log_joint(coordinates, found.paths, data)
        again = refactor.Expected(found.paths, found.shares, jx.logsumexp_last(scores))
        return potential(Point(coordinates), model, again, terms)

    value, exact = differential(own, x)
    held = differential(lambda place: objective(place, model, found, data, terms), x)[1]
    np.testing.assert_allclose(leaves(held), leaves(exact), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(potential(x, model, found, terms), value, rtol=1e-10)
    lists = dynamics.sought(cascade, data, 4, 8)
    old = dynamics.begun(cascade, lists, data)
    theirs = dynamics.potential(old, dynamics.Pace(prior=0.7, dirichlet=1.3))
    np.testing.assert_allclose(value, theirs, rtol=1e-10)


# ------------------------------------------------------------------------------ the metric
@pytest.mark.parametrize("affine,depth", [(False, 2), (True, 2), (True, 3)])
def test_the_sums_of_the_metric_are_those_of_the_dynamics(affine, depth):
    """``EmpiricalFisher.sums`` against ``langevin.dynamics.observed``, which is tested against
    automatic differentiation: three levels deep under the affine rule, so that the later
    levels turn the move of an atom twice."""
    cascade, data = scene(depth, 2 if depth == 3 else 3, affine)
    model, x = parted(cascade)
    found = expected(x, model, data, Whole())
    lists = dynamics.every(cascade, COUNT)
    there = dynamics.observed(
        cascade, lists, dynamics.begun(cascade, lists, data).found.shares, data
    )
    seen, turned = EmpiricalFisher.sums(x, model, found, data)
    for index in range(depth):
        square, slope, apart, turn = there[index]
        if affine and index == 0:  # the dynamics hold sums for the A that is not there
            square, slope = square[..., 0], slope[..., 0]
        np.testing.assert_allclose(packed_level(seen, index), square, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(packed_level(turned, index), slope, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(seen.levels[LevelIdx(index)].logits.value, apart, rtol=1e-9)
        np.testing.assert_allclose(
            turned.levels[LevelIdx(index)].logits.value, turn, rtol=1e-8, atol=1e-12
        )


def packed_level(coordinates, index):
    """The atoms of one level as one array, ``[b A]`` for affine maps."""
    atoms = coordinates.levels[LevelIdx(index)].atoms
    if isinstance(atoms, AffineMaps):
        return jnp.concatenate([atoms.offset[..., None], atoms.matrix], axis=-1)
    return atoms.value


@RULES
def test_the_sums_of_the_metric_against_automatic_differentiation(affine):
    """For every coordinate, ``Σ_n (∂ log p(y_n))²`` with the shares each datum's own."""
    cascade, data = scene(2, 3, affine)
    model, x = parted(cascade)
    found = expected(x, model, data, Whole())

    def of_datum(coordinates: Coordinates, datum, paths):
        scores = model.log_joint(coordinates, Paths(paths.value[None]), datum[None])
        return jx.logsumexp(scores[0])

    partials = jax.vmap(jax.grad(of_datum), in_axes=(None, 0, 0))(x.value, data, found.paths)
    exact = jnp.sum(jax.vmap(leaves)(partials) ** 2, axis=0)
    seen, _ = EmpiricalFisher.sums(x, model, found, data)
    atoms = jnp.concatenate([leaves(level.atoms) for level in seen.levels])
    theirs = jnp.concatenate(
        [
            leaves(level.atoms)
            for level in jax.tree.map(lambda leaf: jnp.sum(leaf**2, axis=0), partials).levels
        ]
    )
    np.testing.assert_allclose(atoms, theirs, rtol=1e-8, atol=1e-12)
    assert exact.shape == leaves(seen).shape


@RULES
def test_the_metric_takes_covectors_to_tangents_and_back(affine):
    cascade, data = scene(2, 3, affine)
    model, x = parted(cascade)
    terms = Terms(prior=0.7, dirichlet=1.3)
    found = expected(x, model, data, Whole())
    metric = EmpiricalFisher.at(x, model, found, data, terms)
    seen, turned = EmpiricalFisher.sums(x, model, found, data)
    for index, level in enumerate(metric.weight.levels):
        np.testing.assert_allclose(
            leaves(level.atoms),
            0.7 * DIMENSION + leaves(seen.levels[LevelIdx(index)].atoms),
            rtol=1e-12,
        )
        has = cascade.levels[index].weights
        np.testing.assert_allclose(
            level.logits.value,
            1.3 * (1.0 + 3 * has) + seen.levels[LevelIdx(index)].logits.value,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            metric.slope.levels[LevelIdx(index)].logits.value,
            1.3 * 3 * has * (1.0 - has) + turned.levels[LevelIdx(index)].logits.value,
            rtol=1e-12,
        )
    assert bool(jnp.all(leaves(metric.weight) > 0))
    xi = differential(lambda place: objective(place, model, found, data, terms), x)[1]
    u = metric.sharp(xi)
    assert isinstance(u, Tangent)
    back = metric.flat(u)
    assert isinstance(back, Cotangent)
    np.testing.assert_allclose(leaves(back), leaves(xi), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(metric.inner(u, u), pair(back, u), rtol=1e-10)
    np.testing.assert_allclose(
        leaves(metric.correction()),
        -leaves(metric.slope) * leaves(metric.spread()) ** 2,
        rtol=1e-12,
    )
    shaken = jax.vmap(metric.noise)(jx.split_key(jx.key(5), 4000))
    np.testing.assert_allclose(
        jnp.var(jax.vmap(leaves)(shaken), axis=0), leaves(metric.spread()), rtol=0.15
    )
    np.testing.assert_allclose(jnp.mean(jax.vmap(leaves)(shaken), axis=0), 0.0, atol=0.05)
    if affine:  # the A of level 0 is no parameter: it is no coordinate
        assert isinstance(u.value.levels[LevelIdx(0)].atoms, Shifts)
        assert leaves(u).shape[0] == 3 * DIMENSION + 3 + 3 * DIMENSION * (DIMENSION + 1) + 3


# -------------------------------------------------------------------------------- the walk
@RULES
def test_with_every_path_a_step_is_the_step_of_the_dynamics(affine):
    """Three steps without noise, with every path kept: the points, the time and the
    potentials are those of ``langevin.dynamics.stepped``."""
    cascade, data = scene(2, 3, affine)
    model, x = parted(cascade)
    terms, pace = Terms(prior=0.7, dirichlet=1.3), Pace(caution=0.2, noise=0.0)
    old_pace = dynamics.Pace(caution=0.2, prior=0.7, noise=0.0, dirichlet=1.3)
    old = dynamics.begun(cascade, dynamics.every(cascade, COUNT), data)
    new = begun(x)
    for step in range(3):
        before = float(dynamics.potential(old, old_pace))
        old = dynamics.stepped(old, data, jx.key(step), old_pace)
        new, value = stepped(new, model, data, jx.key(step), terms, pace, Whole())
        np.testing.assert_allclose(value, before, rtol=1e-10)
    assert old.logits is not None
    for index, atoms in enumerate(packed(model, new.point.value)):
        np.testing.assert_allclose(atoms, old.cascade.atoms[index], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(
            logits(new.point.value)[index], old.logits[index], rtol=1e-9, atol=1e-12
        )
    np.testing.assert_allclose(new.time, old.time, rtol=1e-12)
    assert float(unrest(new)) == 0.0


@RULES
def test_with_every_path_the_drift_and_the_noise_are_those_of_the_dynamics(affine):
    """One step with noise: the drift with its correction and the variance of the noise of
    every coordinate are those of ``langevin.dynamics.stepped`` (the draws are others)."""
    cascade, data = scene(2, 3, affine)
    model, x = parted(cascade)
    terms, pace = Terms(prior=0.7, dirichlet=1.3), Pace(caution=jnp.asarray(0.2), noise=1.0)
    old_pace = dynamics.Pace(caution=0.2, prior=0.7, noise=1.0, dirichlet=1.3)
    old = dynamics.begun(cascade, dynamics.every(cascade, COUNT), data)
    old = dynamics.stepped(old, data, jx.key(0), old_pace)
    new, _ = stepped(begun(x), model, data, jx.key(0), terms, pace, Whole())
    assert old.sway is not None
    drifts = packed(model, new.sway.drift.value)
    variances = packed(model, new.sway.variance)
    for index in range(2):
        np.testing.assert_allclose(drifts[index], old.sway.atoms[index], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(variances[index], old.sway.shaken[index], rtol=1e-9)
        np.testing.assert_allclose(
            logits(new.sway.drift.value)[index], old.sway.logits[index], rtol=1e-9, atol=1e-12
        )
        np.testing.assert_allclose(
            logits(new.sway.variance)[index], old.sway.tossed[index], rtol=1e-9
        )
    assert float(unrest(new)) > 0.0
    assert float(unrest(rested(new))) == 0.0
    assert not np.allclose(leaves(new.point), leaves(x))


@RULES
def test_steps_on_paths_found_anew(affine):
    """A block of steps with a beam, compiled: the trace is the potential each step was taken
    from, the logits stay ``log w``, and without noise the potential falls."""
    cascade, data = scene(3, 3, affine)
    model, x = parted(cascade)
    terms, search = Terms(), Beam(4, 8)
    run = jax.jit(traced, static_argnames="steps")
    ended, trace = run(begun(x), model, data, jx.key(0), terms, Pace(noise=0.0), search, steps=50)
    first = potential(x, model, expected(x, model, data, search), terms)
    np.testing.assert_allclose(trace[0], first, rtol=1e-10)
    np.testing.assert_allclose(ended.time, 50 * 0.1, rtol=1e-12)
    assert float(trace[-1]) < float(trace[0])
    for given in logits(ended.point.value):
        np.testing.assert_allclose(jx.logsumexp(given), 0.0, atol=1e-10)
    shaken, _ = run(begun(x), model, data, jx.key(0), terms, Pace(), search, steps=50)
    assert bool(jnp.all(jnp.isfinite(leaves(shaken.point))))
    assert float(unrest(shaken)) > 0.0


@RULES
@pytest.mark.parametrize("noise,dirichlet", [(1.0, 1.0), (0.5, 2.0)])
def test_the_steps_keep_the_priors(affine, noise, dirichlet):
    """At a ``t`` so high that the data say nothing the steps keep ``exp(−F / ε)``: the
    weights of a level ``Dirichlet(α / ε)`` and every coordinate of every atom the prior's
    Gaussian, of the variance ``ε / d`` over ``1 − c / 2`` for the Euler step."""
    cascade, data = scene(2, 3, affine)
    model, x = parted(cascade)
    hot, terms, pace = model.at(1e9), Terms(dirichlet=dirichlet), Pace(caution=0.1, noise=noise)

    def advanced(present, key):
        after, _ = stepped(present, hot, data, key, terms, pace, Whole())
        return after, after.point

    start, _ = jax.jit(traced, static_argnames="steps")(
        begun(x), hot, data, jx.key(3), terms, pace, Whole(), steps=5000
    )
    seen = jax.jit(lambda first, keys: jx.scan(advanced, first, keys)[1])(
        start, jx.split_key(jx.key(4), 200000)
    )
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
    given = jnp.asarray([5.0, 4.0, -500.0])
    place = Coordinates((Level(Shifts(jnp.ones((3, 2))), Logits(given)),))
    back = retracted(Point(place)).value.levels[LevelIdx(0)]
    np.testing.assert_allclose(jnp.exp(back.logits.value[:2]), jax.nn.softmax(given)[:2])
    assert float(back.logits.value[2]) == refactor.LEAST_LOGIT
    assert isinstance(back.atoms, Shifts)
    np.testing.assert_array_equal(back.atoms.value, jnp.ones((3, 2)))
