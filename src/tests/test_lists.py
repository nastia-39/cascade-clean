"""Each datum's list of paths (``clear.lists``) against the lists of the code as it was
(``clean.lists`` with ``heaviest``), for both rules.  Run: python -m pytest tests -q"""

import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from clean import lists as old_lists  # noqa: E402
from clean import shift  # noqa: E402

from clear import jx  # noqa: E402
from clear.lists import (  # noqa: E402
    PathLists,
    distinct_apart_from,
    heaviest,
    listed_log_likelihood,
    onward_maps,
    proposed,
    resampled,
    substituted_endpoints,
    substituted_endpoints_by_steps,
    updated,
    updated_affine,
    updated_by_levels,
)
from clear.paths import PathTable  # noqa: E402
from scenes import DIMENSION, VARIANCE, affine_pair, translation_pair  # noqa: E402

TEMPERATURE = jnp.asarray(VARIANCE)
KEY = jax.random.key(0)
PAIRS = pytest.mark.parametrize("pair", [affine_pair, translation_pair])
SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (3, 3, 3)])
ROOM = 4  # paths per datum: fewer than there are paths


def rule_functions(pair):
    """What ``clean.lists`` is told for the rule: its responsibilities and its candidates."""
    if pair is translation_pair:
        return {"respond": shift.respond}, {"alternatives": shift._conditional}
    return {}, {}


def started(pair, sizes, count=30):
    """A state of the code as it was on lists of its heaviest paths, the cascade, data, and the
    same lists as ``PathLists``."""
    state, cascade, _ = pair(sizes)
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(1), count))
    respond, _ = rule_functions(pair)
    chains = old_lists.start(
        state, data, cascade.scales, TEMPERATURE, KEY, ROOM, heaviest=True, **respond
    )
    return old_lists.with_chains(state, chains), cascade, data, as_lists(chains)


def as_lists(chains):
    """Chains of the code as it was, ``(N, S, L)`` with a negative entry where there is none."""
    chains = jnp.asarray(chains)
    listed = jnp.all(chains >= 0, axis=-1)
    return PathLists(jnp.where(listed[:, :, None], chains, chains[:, :1, :]), listed)


def sets_of(slots, listed):
    """Per datum, the set of its listed paths."""
    slots, listed = np.asarray(slots), np.asarray(listed)
    return [{tuple(p) for p, held in zip(rows, marks, strict=True) if held}
            for rows, marks in zip(slots, listed, strict=True)]  # fmt: skip


@PAIRS
@SIZES
def test_the_closed_candidates_are_those_of_whole_paths(pair, sizes):
    _, cascade, _, lists = started(pair, sizes)
    for level in range(cascade.depth):
        closed = substituted_endpoints(cascade, lists.slots, level)
        assert closed.shape == (lists.count, ROOM, cascade.levels[level].slots, DIMENSION)
        by_steps = substituted_endpoints_by_steps(cascade, lists.slots, level)
        assert jnp.allclose(closed, by_steps, rtol=1e-12, atol=1e-12)


@PAIRS
@SIZES
def test_an_update_keeps_the_paths_the_code_as_it_was_keeps(pair, sizes):
    state, cascade, data, lists = started(pair, sizes)
    _, alternatives = rule_functions(pair)
    theirs = old_lists.resample(
        state, data, cascade.scales, TEMPERATURE, KEY, ROOM, heaviest=True, **alternatives
    ).paths.chains
    ours = updated(cascade, lists, data)
    assert sets_of(ours.slots, ours.listed) == sets_of(theirs, np.all(np.asarray(theirs) >= 0, -1))


@SIZES
def test_the_onward_maps_take_the_state_after_a_level_to_the_endpoint(sizes):
    _, cascade, data, single = started(affine_pair, sizes)
    lists = updated(cascade, single, data)
    turns, shifts = onward_maps(cascade, lists.slots)
    states = jx.vmap(jx.vmap(cascade.states))(lists.slots)
    for level in range(cascade.depth):
        reached = jx.einsum("nsij,nsj->nsi", turns[level], states[level + 1].value)
        assert jnp.allclose(reached + shifts[level], states[-1].value, atol=1e-12)


@SIZES
def test_the_affine_update_keeps_the_lists_of_the_update_by_whole_paths(sizes):
    _, cascade, data, lists = started(affine_pair, sizes)
    ours, theirs = lists, lists
    for _ in range(3):
        ours = updated_affine(cascade, ours, data)
        theirs = updated_by_levels(cascade, theirs, data)
        assert np.array_equal(ours.listed, theirs.listed)
        assert np.array_equal(ours.slots, theirs.slots)


@PAIRS
@SIZES
def test_an_update_loses_no_listed_mass_and_lists_no_path_twice(pair, sizes):
    _, cascade, data, lists = started(pair, sizes)
    before = listed_log_likelihood(cascade, lists, data)
    for level in range(cascade.depth):
        changed = heaviest(cascade, lists, data, level)
        after = listed_log_likelihood(cascade, changed, data)
        assert bool(jnp.all(after >= before - 1e-12))
        held = sets_of(changed.slots, changed.listed)
        assert [len(paths) for paths in held] == np.asarray(changed.listed).sum(1).tolist()
        table = PathTable.of(changed.slots.reshape(-1, cascade.depth))
        assert table.lies_in(cascade.levels)  # entries not in use repeat a path too


@PAIRS
def test_from_one_path_the_lists_reach_every_path_when_they_have_the_room(pair):
    sizes = (2, 3, 2)
    _, cascade, _ = pair(sizes)
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(1), 20))
    lists = updated(cascade, PathLists.single(cascade.levels, 20, 16), data)
    assert np.asarray(lists.listed).sum(1).tolist() == [math.prod(sizes)] * 20
    paths = PathTable.through(cascade.levels).slots
    joint = jx.vmap(lambda datum: jx.vmap(lambda path: cascade.log_joint(datum, path))(paths))
    every = jax.nn.logsumexp(joint(data), axis=1)
    assert jnp.allclose(listed_log_likelihood(cascade, lists, data), every, rtol=1e-12)


def test_entries_that_differ_on_the_open_level_only_give_candidates_once():
    slots = jnp.asarray([[[0, 1], [2, 1], [0, 0], [2, 1]]])
    lists = PathLists(slots, jnp.asarray([[True, True, True, False]]))
    assert distinct_apart_from(lists, 0).tolist() == [[True, False, True, False]]
    assert distinct_apart_from(lists, 1).tolist() == [[True, True, False, False]]


@PAIRS
@SIZES
def test_proposed_paths_go_through_atoms(pair, sizes):
    _, cascade, _ = pair(sizes)
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(1), 30))
    drawn = proposed(cascade, data, jx.key(2), 5)
    assert drawn.shape == (30, 5, cascade.depth)
    assert PathTable.of(drawn.reshape(-1, cascade.depth)).lies_in(cascade.levels)


@PAIRS
@SIZES
def test_taking_proposals_in_loses_no_mass_and_lists_no_path_twice(pair, sizes):
    _, cascade, data, lists = started(pair, sizes)
    before = listed_log_likelihood(cascade, lists, data)
    pooled, scores = resampled(cascade, lists, data, jx.key(2), 6)
    after = listed_log_likelihood(cascade, pooled, data)
    assert pooled.slots.shape == lists.slots.shape
    assert bool(jnp.all(after >= before - 1e-12))
    assert jnp.allclose(jax.nn.logsumexp(scores, axis=1), after, rtol=1e-12)  # the E-step's
    held = sets_of(pooled.slots, pooled.listed)
    assert [len(paths) for paths in held] == np.asarray(pooled.listed).sum(1).tolist()
    assert PathTable.of(pooled.slots.reshape(-1, cascade.depth)).lies_in(cascade.levels)


@PAIRS
def test_proposals_alone_find_nearly_all_the_mass_from_one_path(pair):
    sizes = (3, 3, 3)
    _, cascade, _ = pair(sizes)
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(1), 40))
    paths = PathTable.through(cascade.levels).slots
    joint = jx.vmap(lambda datum: jx.vmap(lambda path: cascade.log_joint(datum, path))(paths))
    every = float(jnp.sum(jax.nn.logsumexp(joint(data), axis=1)))
    lists = PathLists.single(cascade.levels, 40, 8)
    start = float(jnp.sum(listed_log_likelihood(cascade, lists, data)))
    for round_ in range(4):
        lists, _ = resampled(cascade, lists, data, jx.key(10 + round_), 8)
    found = float(jnp.sum(listed_log_likelihood(cascade, lists, data)))
    assert start < found <= every + 1e-9
    assert every - found < 0.02 * (every - start)  # 8 of 27 paths hold nearly all of it
