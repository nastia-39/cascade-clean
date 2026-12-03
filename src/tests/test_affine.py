"""The affine rule in closed form (``clear.affine``) against its statement by autodiff
(``clear.endpoints``, ``clear.metric.solved_sharp``) and against the code as it was
(``clean.model``, ``clean.descent``).  Run: python -m pytest tests -q"""

import functools
import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402
from clean import descent  # noqa: E402

from clear import jx  # noqa: E402
from clear.affine import (  # noqa: E402
    AffineEndpoints,
    AffineGeometry,
    WorkingCoordinates,
    affine_information,
)
from clear.endpoints import LevelEndpoints  # noqa: E402
from clear.geometry import Cotangent, Point, Tangent  # noqa: E402
from clear.information import frozen_differential  # noqa: E402
from clear.metric import conjugate_sharp, moved, solved_sharp  # noqa: E402
from clear.paths import PathTable  # noqa: E402
from scenes import VARIANCE, affine_pair, translation_pair  # noqa: E402

SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (1, 1)])
TEMPERATURE = jnp.asarray(VARIANCE)


def frozen(cascade, paths, count=40):
    """Data drawn from the cascade and, with the responsibilities frozen at it, ``N_κ`` and
    ``Σ_n r_{n,κ} y_n`` per path."""
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(1), count))
    joint = jx.vmap(lambda datum: jx.vmap(lambda path: cascade.log_joint(datum, path))(paths))
    responsibilities = jax.nn.softmax(joint(data), axis=1)
    return data, jnp.sum(responsibilities, axis=0), responsibilities.T @ data


def listed(cascade, keep=0.6):
    """Some of the paths through the atoms, in no order: a table that is not every path."""
    paths = PathTable.through(cascade.levels).slots
    chosen = jax.random.permutation(jx.key(9), paths.shape[0])[: max(2, int(keep * paths.shape[0]))]
    return paths[chosen]


def random_like(array, seed):
    return jx.normal(jx.key(seed), array.shape, array.dtype)


# ----------------------------------------------------------------------------- the table
def test_rows_of_a_group_share_their_atoms():
    table = PathTable.of(jx.grid((3, 2, 2)))
    assert table.rows == 12 and table.depth == 3
    assert [g.size for g in table.before] == [3, 6, 12]
    assert [g.size for g in table.after] == [12, 4, 2]
    for level in range(table.depth):
        before, after = table.before[level], table.after[level]
        shared = table.slots[before.first[before.group], : level + 1]
        assert jnp.array_equal(shared, table.slots[:, : level + 1])
        shared = table.slots[after.first[after.group], level:]
        assert jnp.array_equal(shared, table.slots[:, level:])


@SIZES
def test_a_table_holds_the_paths_through_atoms_and_no_other(sizes):
    state, cascade, old = affine_pair(sizes)
    table = PathTable.through(cascade.levels)
    assert table.rows == math.prod(sizes)  # not the room of the arrays
    assert table.lies_in(cascade.levels)
    assert jnp.array_equal(table.slots, state.paths.lab[old.live])
    assert not PathTable.of(state.paths.lab).lies_in(cascade.levels) or table.rows == old.live.size
    log_weights = jx.vmap(cascade.log_weight)(table.slots)
    assert bool(jnp.all(jnp.isfinite(log_weights)))


# -------------------------------------------------------------------------- the geometry
@SIZES
def test_the_geometry_is_that_of_the_code_as_it_was(sizes):
    state, cascade, old = affine_pair(sizes)
    geometry = AffineGeometry.along(cascade, PathTable.through(cascade.levels))
    live = old.live
    assert jnp.allclose(geometry.endpoints, old.e[live], atol=1e-13)
    for level in range(cascade.depth):
        assert jnp.allclose(geometry.inputs[level], old.x[level][live], atol=1e-13)
        assert jnp.allclose(geometry.downstream[level], old.D[level][live], atol=1e-13)
        coordinates = WorkingCoordinates.of_level(geometry, level)
        assert jnp.array_equal(coordinates.seen, old.seen[level])
        ours, theirs = coordinates.states(geometry.inputs[level]), old.f[level][live]
        # eigenvectors are fixed up to their sign: what does not depend on it is ``f fᵀ``
        assert jnp.allclose(
            ours[:, :, None] * ours[:, None, :], theirs[:, :, None] * theirs[:, None, :], atol=1e-12
        )
        atoms = cascade.levels[level].atoms
        back = coordinates.atoms(coordinates.of(atoms))
        assert jnp.allclose(back, atoms if level else atoms.at[:, :, 1:].set(0.0), atol=1e-13)


@SIZES
def test_the_closed_endpoints_are_those_of_the_cascade_by_autodiff(sizes):
    state, cascade, _ = affine_pair(sizes)
    table = PathTable.through(cascade.levels)
    geometry = AffineGeometry.along(cascade, table)
    for level in range(cascade.depth):
        coordinates = WorkingCoordinates.of_level(geometry, level)
        closed = AffineEndpoints.along(cascade, table, level, geometry, coordinates)
        reference = LevelEndpoints(cascade, level, table.slots)
        here = coordinates.of(cascade.levels[level].atoms)
        assert jnp.allclose(closed.at(here), geometry.endpoints, atol=1e-13)
        there = random_like(here, seed=2)
        assert jnp.allclose(closed.at(there), reference.at(coordinates.atoms(there)), atol=1e-12)
        x, u = Point(here), Tangent(random_like(here, seed=3))
        in_atoms = Point(coordinates.atoms(here)), Tangent(coordinates.atoms(u.value))
        assert jnp.allclose(closed.push(x, u).value, reference.push(*in_atoms).value, atol=1e-12)
        covector = Cotangent(random_like(geometry.endpoints, seed=4))
        pulled = coordinates.of(reference.pull(in_atoms[0], covector).value)
        assert jnp.allclose(closed.pull(x, covector).value, pulled, atol=1e-12)


# ----------------------------------------------------------------------------- the metric
@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("factored", [False, True])
@SIZES
def test_the_closed_sharp_solves_the_fisher_metric(sizes, factored, whole):
    """On every path, and on a table that lists some paths only."""
    state, cascade, _ = affine_pair(sizes)
    table = PathTable.through(cascade.levels) if whole else PathTable.of(listed(cascade))
    _, masses, _ = frozen(cascade, table.slots)
    geometry = AffineGeometry.along(cascade, table)
    for level in range(cascade.depth):
        coordinates = WorkingCoordinates.of_level(geometry, level)
        metric = affine_information(cascade, table, level, masses, geometry, coordinates, factored)
        x = Point(coordinates.of(cascade.levels[level].atoms))
        xi = Cotangent(random_like(x.value, seed=5))
        closed, solved = metric.sharp(x, xi), solved_sharp(metric, x, xi)
        assert jnp.allclose(closed.value, solved.value, rtol=1e-7, atol=1e-9)
        assert jnp.allclose(metric.flat(x, closed).value, xi.value, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("factored", [False, True])
@SIZES
def test_steps_in_working_coordinates_are_the_affine_position_update(sizes, factored):
    state, cascade, _ = affine_pair(sizes)
    table = PathTable.through(cascade.levels)
    data, masses, sums = frozen(cascade, table.slots)
    moments = descent.moments(state, data, cascade.scales, TEMPERATURE)
    updated, _ = descent.positions(state, moments, cascade.scales, TEMPERATURE, factored)

    def stepped(current, level):
        geometry = AffineGeometry.along(current, table)
        coordinates = WorkingCoordinates.of_level(geometry, level)
        metric = affine_information(current, table, level, masses, geometry, coordinates, factored)
        x = Point(coordinates.of(current.levels[level].atoms))
        residuals = sums - masses[:, None] * geometry.endpoints
        differential = frozen_differential(metric, x, Cotangent(residuals / VARIANCE))
        atoms = coordinates.atoms(moved(x, metric.sharp(x, differential)).value)
        return current.with_level(level, current.levels[level].with_atoms(atoms))

    result = functools.reduce(stepped, range(cascade.depth), cascade)
    for level in range(cascade.depth):
        assert jnp.allclose(result.atoms[level], updated.theta[level], rtol=1e-9, atol=1e-11)
    assert not jnp.allclose(result.atoms[-1], cascade.atoms[-1], atol=1e-4)  # it moved


@SIZES
def test_conjugate_gradients_reach_the_direct_solve_without_the_matrix(sizes):
    state, cascade, _ = affine_pair(sizes)
    table = PathTable.through(cascade.levels)
    _, masses, _ = frozen(cascade, table.slots)
    geometry = AffineGeometry.along(cascade, table)
    for level in range(cascade.depth):
        coordinates = WorkingCoordinates.of_level(geometry, level)
        metric = affine_information(cascade, table, level, masses, geometry, coordinates)
        x = Point(coordinates.of(cascade.levels[level].atoms))
        xi = Cotangent(random_like(x.value, seed=5))
        direct = metric.sharp(x, xi)
        solved, products, residual = conjugate_sharp(metric, x, xi, 1e-12, 500)
        assert int(products) < 500 and float(residual) <= 1e-12
        assert jnp.allclose(solved.value, direct.value, rtol=1e-8, atol=1e-10)
        early, taken, left = conjugate_sharp(metric, x, xi, 1e-12, 1)
        assert int(taken) == 1 and float(left) > 1e-12
        # an early stop is still uphill of the quadratic the whole step maximizes
        gain = float(jnp.sum(xi.value * early.value)) - 0.5 * float(metric.norm2(x, early))
        whole = 0.5 * float(jnp.sum(xi.value * direct.value))
        assert 0.0 < gain <= whole * (1 + 1e-12)


def test_the_closed_form_is_refused_to_another_rule():
    state, cascade, _ = translation_pair((2, 2))
    with pytest.raises(TypeError, match="affine rule"):
        AffineGeometry.along(cascade, PathTable.through(cascade.levels))
