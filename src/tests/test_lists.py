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
    substituted_endpoints,
    substituted_endpoints_by_steps,
    updated,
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
