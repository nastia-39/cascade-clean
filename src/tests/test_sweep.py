"""The affine rule's position step on lists (``clear.sweep``) against the same step on a table
of the distinct listed paths with its matrices formed (``clear.affine``) and against the code
as it was (``clean.descent.positions`` on its lists).  Run: python -m pytest tests -q"""

import functools

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from clean import descent, model  # noqa: E402
from clean import lists as old_lists  # noqa: E402

from clear import jx  # noqa: E402
from clear.affine import AffineGeometry, WorkingCoordinates, affine_information  # noqa: E402
from clear.geometry import Cotangent, Point  # noqa: E402
from clear.information import frozen_differential  # noqa: E402
from clear.lists import PathLists, log_weights, updated  # noqa: E402
from clear.metric import moved  # noqa: E402
from clear.paths import PathTable  # noqa: E402
from clear.sweep import PrefixGroups, affine_sweep, dense_rank  # noqa: E402
from scenes import VARIANCE, affine_pair  # noqa: E402

SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (3, 3, 3), (1, 1), (3,)])
ROOM, CAPACITY = 4, 64


def listed(sizes, count=30):
    """A cascade, data, the lists of the data's heaviest paths and the responsibilities."""
    _, cascade, _ = affine_pair(sizes)
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(1), count))
    lists = updated(cascade, PathLists.single(cascade.levels, count, ROOM), data)
    endpoints = jx.vmap(jx.vmap(lambda path: cascade.endpoint(path).value))(lists.slots)
    scores = log_weights(cascade, lists) - jnp.sum((data[:, None, :] - endpoints) ** 2, -1) / (
        2.0 * VARIANCE
    )
    return cascade, data, lists, jax.nn.softmax(scores, axis=1)


def on_table(cascade, data, lists, shares):
    """The same step with the matrix of every atom formed over the distinct listed paths."""
    held = jx.flatnonzero(lists.listed.reshape(-1))
    entries = lists.slots.reshape(-1, cascade.depth)[held]
    first, kind = jx.unique_rows(entries)
    table = PathTable.of(entries[first])
    weights = shares.reshape(-1)[held]
    masses = jx.segment_sum(weights, kind, table.rows)
    seen = jnp.repeat(data, lists.size, axis=0)[held]
    sums = jx.segment_sum(weights[:, None] * seen, kind, table.rows)

    def stepped(current, level):
        geometry = AffineGeometry.along(current, table)
        coordinates = WorkingCoordinates.of_level(geometry, level)
        metric = affine_information(current, table, level, masses, geometry, coordinates)
        x = Point(coordinates.of(current.levels[level].atoms))
        residuals = sums - masses[:, None] * geometry.endpoints
        xi = frozen_differential(metric, x, Cotangent(residuals / VARIANCE))
        atoms = coordinates.atoms(moved(x, metric.sharp(x, xi)).value)
        return current.with_level(level, current.levels[level].with_atoms(atoms))

    return functools.reduce(stepped, range(cascade.depth), cascade).atoms


def test_ranks_number_the_distinct_values():
    ranks, count = dense_rank(jnp.asarray([7, 2, 7, 9, 2, 2]))
    assert ranks.tolist() == [1, 0, 1, 2, 0, 0] and int(count) == 3


@SIZES
def test_groups_hold_the_entries_that_share_their_atoms(sizes):
    cascade, _, lists, _ = listed(sizes)
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, (CAPACITY,) * (cascade.depth - 1))
    assert bool(groups.fit)
    assert jnp.array_equal(PrefixGroups.counts(lists, room), groups.count)
    assert (
        not bool(PrefixGroups.of(lists, room, (1,) * (cascade.depth - 1)).fit)
        or max(sizes[:-1], default=1) == 1
    )
    slots = np.asarray(lists.slots.reshape(-1, cascade.depth))
    for level in range(cascade.depth - 1):
        group = np.asarray(groups.group[level])
        prefixes = [tuple(row) for row in slots[:, : level + 1]]
        assert len(set(prefixes)) == int(groups.count[level]) == len(set(group.tolist()))
        assert len(set(zip(prefixes, group.tolist(), strict=True))) == len(set(prefixes))
        assert np.array_equal(np.asarray(groups.atom[level])[group], slots[:, level])
        if level:
            before = np.asarray(groups.group[level - 1])
            assert np.array_equal(np.asarray(groups.before[level])[group], before)
        members, held = np.asarray(groups.members[level]), np.asarray(groups.held[level])
        count = int(groups.count[level])
        assert sorted(members[held].tolist()) == list(range(count))  # every group, once
        atom, owner = np.asarray(groups.atom[level]), np.asarray(groups.owner[level])
        assert np.array_equal(
            atom[members][held], np.broadcast_to(owner[:, None], held.shape)[held]
        )
        place = np.asarray(groups.place[level])[:count]
        assert np.array_equal(members.reshape(-1)[place], np.arange(count))


@SIZES
def test_the_sweep_is_the_step_with_its_matrices_formed(sizes):
    cascade, data, lists, shares = listed(sizes)
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, (CAPACITY,) * (cascade.depth - 1))
    atoms, products = jax.jit(affine_sweep, static_argnums=(5, 6))(
        cascade, lists, groups, shares, data, 1e-13, 2000
    )
    reference = on_table(cascade, data, lists, shares)
    assert products.shape == (cascade.depth - 1,) and int(products.max(initial=0)) < 2000
    for level in range(cascade.depth):
        assert jnp.allclose(atoms[level], reference[level], rtol=1e-7, atol=1e-9)
    assert not jnp.allclose(atoms[-1], cascade.atoms[-1], atol=1e-4)  # it moved


@SIZES
def test_the_sweep_is_the_position_update_of_the_code_as_it_was(sizes):
    cascade, data, lists, shares = listed(sizes)
    chains = np.where(np.asarray(lists.listed)[:, :, None], np.asarray(lists.slots), -1)
    state = model.State(
        tuple(level.atoms for level in cascade.levels),
        tuple(level.weights for level in cascade.levels),
        tuple(level.support for level in cascade.levels),
        None,
    )
    state = old_lists.with_chains(state, chains)
    temperature = jnp.asarray(VARIANCE)
    moments = descent.moments(state, data, cascade.scales, temperature)
    updated_state, _ = descent.positions(state, moments, cascade.scales, temperature)
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, (CAPACITY,) * (cascade.depth - 1))
    atoms, _ = affine_sweep(cascade, lists, groups, shares, data, 1e-13, 2000)
    for level in range(cascade.depth):
        assert jnp.allclose(atoms[level], updated_state.theta[level], rtol=1e-7, atol=1e-9)


def test_an_early_stop_still_moves_towards_the_step():
    cascade, data, lists, shares = listed((3, 3, 3))
    room = tuple(level.slots for level in cascade.levels)
    groups = PrefixGroups.of(lists, room, (CAPACITY,) * (cascade.depth - 1))
    whole, _ = affine_sweep(cascade, lists, groups, shares, data, 1e-13, 2000)
    early, products = affine_sweep(cascade, lists, groups, shares, data, 1e-13, 2)
    assert products.tolist() == [2, 2]
    gap = sum(float(jnp.sum((a - b) ** 2)) for a, b in zip(early, whole, strict=True))
    away = sum(float(jnp.sum((a - b) ** 2)) for a, b in zip(cascade.atoms, whole, strict=True))
    assert 0.0 < gap < away
