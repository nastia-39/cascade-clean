"""Langevin dynamics of the atoms (``langevin.dynamics``): the force against
automatic differentiation of the listed objective, and the law the steps keep against the one
case where it is known.  Run: python -m pytest langevin -q"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from clear import jx  # noqa: E402
from clear.lists import PathLists, listed_log_likelihood, updated  # noqa: E402
from clear.observation import Gaussian  # noqa: E402
from langevin.dynamics import (  # noqa: E402
    LEAST_LOGIT,
    Pace,
    Walk,
    begun,
    every,
    force,
    from_prior,
    observed,
    potential,
    reached,
    rested,
    sought,
    stepped,
    surface,
    traced,
    unrest,
    weight_prior,
)

DIMENSION, VARIANCE, COUNT = 3, 0.05, 40
SHAPES = pytest.mark.parametrize("depth,atoms,room", [(2, 3, 4), (3, 3, 5), (3, 4, 1)])


def scene(depth, atoms, room, seed=0):
    """Data drawn from one cascade of the prior, another cascade of the prior to be moved, and
    its lists of ``room`` paths a datum."""
    truth = from_prior(jx.key(seed), depth, atoms, DIMENSION, VARIANCE)
    data = jx.vmap(truth.sample)(jx.split_key(jx.key(seed + 1), COUNT))
    cascade = from_prior(jx.key(seed + 2), depth, atoms, DIMENSION, VARIANCE)
    lists = PathLists.single(cascade.levels, COUNT, room)
    for _ in range(3):
        lists = updated(cascade, lists, data)
    return cascade, lists, data


def walked(walk, data, key, pace, steps):
    """The walk after ``steps`` steps."""
    return traced(walk, data, key, pace, steps)[0]


def _logits_of(cascade):
    """``log w`` of every level."""
    return tuple(jnp.log(level.weights) for level in cascade.levels)


def listed_objective(cascade, lists, data):
    """``ℓ_t`` as a function of the atoms of every level as one vector, and that vector."""
    flat, unravel = jx.ravel(cascade.atoms)

    def value(vector):
        return jnp.sum(listed_log_likelihood(cascade.with_atoms(unravel(vector)), lists, data))

    return value, flat


@SHAPES
def test_force_is_the_gradient_of_the_listed_log_likelihood(depth, atoms, room):
    cascade, lists, data = scene(depth, atoms, room)
    walk = begun(cascade, lists, data)
    value, flat = listed_objective(cascade, lists, data)
    expected = jax.grad(value)(flat)
    found = jnp.concatenate([p.reshape(-1) for p in force(cascade, lists, walk.found.shares, data)])
    np.testing.assert_allclose(found, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("noise", [1.0, 0.25])
def test_steps_keep_the_posterior_of_one_atom(noise):
    """One level, one atom: the posterior of ``b`` given ``y_n = s b + √t ξ_n`` is Gaussian
    with precision ``d + N s²/t`` a coordinate.  The steps, whose metric changes with ``b``,
    keep a Gaussian of the same mean and of that variance times ``ε``, up to the order ``c``
    of the Euler step."""
    count, caution, many, steps = 25, 0.05, 2000, 600
    truth = from_prior(jx.key(0), 1, 1, DIMENSION, VARIANCE)
    data = jx.vmap(truth.sample)(jx.split_key(jx.key(1), count))
    scale = float(truth.scales[0])
    precision = DIMENSION + count * scale**2 / VARIANCE
    mean = scale * jnp.sum(data, axis=0) / VARIANCE / precision
    lists = PathLists.single(truth.levels, count, 1)
    pace = Pace(caution, noise=noise)

    def ended(key):
        start_key, walk_key = jx.split_key(key, 2)
        start = from_prior(start_key, 1, 1, DIMENSION, VARIANCE)
        return walked(begun(start, lists, data), data, walk_key, pace, steps)

    ends = jax.jit(jx.vmap(ended))(jx.split_key(jx.key(2), many))
    atoms = ends.cascade.atoms[0][:, 0, :]  # (many, d)
    spread = noise / precision
    error = float(jnp.sqrt(spread / many))
    np.testing.assert_allclose(jnp.mean(atoms, axis=0), mean, atol=5 * error)
    np.testing.assert_allclose(jnp.mean(jnp.var(atoms, axis=0)), spread, rtol=0.08)
    np.testing.assert_allclose(ends.time, steps * caution, rtol=1e-9)


def test_a_walk_lists_distinct_paths():
    cascade, lists, data = scene(3, 4, 5)
    walk = jax.jit(walked, static_argnames="steps")(
        begun(cascade, lists, data), data, jx.key(3), Pace(), steps=20
    )
    for before, after in zip(cascade.levels, walk.cascade.levels, strict=True):
        np.testing.assert_allclose(jnp.sum(after.weights), 1.0, rtol=1e-9)
        assert not np.allclose(before.weights, after.weights)
        assert not np.allclose(before.atoms, after.atoms)
    slots = np.asarray(walk.lists.slots)
    listed = np.asarray(walk.lists.listed)
    for paths, held in zip(slots, listed, strict=True):
        assert len({tuple(p) for p in paths[held]}) == int(held.sum())
    np.testing.assert_allclose(jnp.sum(walk.found.shares, axis=1), 1.0, rtol=1e-9)
    assert float(walk.time) > 0
    assert bool(jnp.all(jnp.isfinite(stepped(walk, data, jx.key(4), Pace()).cascade.atoms[0])))


def test_the_trace_holds_the_potential_after_every_step():
    cascade, lists, data = scene(3, 3, 5)
    walk = begun(cascade, lists, data)
    pace = Pace(0.5, noise=0.0)
    after = stepped(walk, data, jx.key(0), pace)
    ended, trace = traced(walk, data, jx.key(0), pace, 5)
    np.testing.assert_allclose(trace[0], potential(after, pace), rtol=1e-12)
    np.testing.assert_allclose(trace[-1], potential(ended, pace), rtol=1e-12)


def test_the_gradient_of_the_one_objective():
    """``surface`` by automatic differentiation: in the atoms minus the force, with the prior;
    in the logits ``N (w − w g)`` with ``w g`` the share of the data through each atom, with
    the prior of the weights ``α (Q w − 1)`` more."""
    from clear.em import level_weights

    cascade, lists, data = scene(2, 3, 9)
    logits = tuple(
        jnp.log(level.weights) + jnp.linspace(-1.0, 1.0, level.slots) for level in cascade.levels
    )
    odds = tuple(z - jx.logsumexp(z) for z in logits)
    here = cascade.with_levels(
        tuple(level.with_weights(jnp.exp(z)) for level, z in zip(cascade.levels, odds, strict=True))
    )
    shares = begun(here, lists, data).found.shares
    for pace in (Pace(), Pace(prior=0.0), Pace(dirichlet=0.7)):

        def value(atoms, given, pace=pace):
            return surface(atoms, given, here, lists, shares, data, pace)

        down, tilt = jax.grad(value, argnums=(0, 1))(here.atoms, logits)
        pulls = force(here, lists, shares, data)
        through = level_weights(here, lists, shares)
        for index, level in enumerate(here.levels):
            drift = pulls[index] - pace.prior * DIMENSION * level.atoms
            np.testing.assert_allclose(down[index], -drift, rtol=1e-9, atol=1e-9)
            w = level.weights
            exact = COUNT * (w - through[index])
            exact = exact + pace.dirichlet * (level.slots * w - 1.0)
            np.testing.assert_allclose(tilt[index], exact, rtol=1e-9, atol=1e-9)


def test_one_step_of_the_atoms_and_the_logits():
    """Without noise a step moves each coordinate of each atom by ``c / (γ d + Σ_n a_n²)`` and
    each logit by ``c / (α (1 + Q w) + Σ_n (r_n − w)²)`` times the gradient of ``surface``,
    and leaves the weights a law; the time is ``c`` a step; the
    potential is ``surface`` on the lists less ``α Σ log w``; and no logit is left below
    ``LEAST_LOGIT``."""
    cascade, lists, data = scene(2, 3, 9)
    walk = begun(cascade, lists, data)
    uneven = tuple(z + jnp.linspace(-1.0, 1.0, z.shape[0]) for z in _logits_of(cascade))
    uneven = tuple(z - jx.logsumexp(z) for z in uneven)
    tilted = cascade.with_levels(
        tuple(
            level.with_weights(jnp.exp(z)) for level, z in zip(cascade.levels, uneven, strict=True)
        )
    )
    walk = Walk(tilted, lists, begun(tilted, lists, data).found, walk.time, uneven)
    shares = walk.found.shares
    there = observed(tilted, lists, shares, data)
    for pace in (
        Pace(caution=0.3, noise=0.0, dirichlet=0.7),
        Pace(caution=0.3, noise=0.0, prior=0.5),
    ):
        bare = Pace(prior=pace.prior, dirichlet=0.0)
        np.testing.assert_allclose(
            potential(walk, pace) - potential(walk, bare),
            -pace.dirichlet * weight_prior(tilted),
            rtol=1e-9,
            atol=1e-9,
        )
        after = stepped(walk, data, jx.key(0), pace)
        assert after.logits is not None
        down, tilt = jax.grad(surface, argnums=(0, 1))(
            tilted.atoms, uneven, tilted, lists, shares, data, pace
        )
        np.testing.assert_allclose(after.time, walk.time + pace.caution, rtol=1e-12)
        for index, level in enumerate(tilted.levels):
            moved, given, was = after.cascade.levels[index], after.logits[index], uneven[index]
            square, _, apart, _ = there[index]
            firm = pace.prior * DIMENSION + square
            np.testing.assert_allclose(
                moved.atoms, level.atoms - pace.caution * down[index] / firm, rtol=1e-9, atol=1e-12
            )
            stiff = pace.dirichlet * (1.0 + level.slots * level.weights) + apart
            aim = was - pace.caution * tilt[index] / stiff
            np.testing.assert_allclose(given, aim - jx.logsumexp(aim), rtol=1e-10)
            np.testing.assert_allclose(moved.weights, jnp.exp(given), rtol=1e-12)
            np.testing.assert_allclose(jnp.sum(moved.weights), 1.0, rtol=1e-12)
            assert not np.allclose(level.weights, moved.weights)

    sunk = tuple(z.at[0].set(-500.0) for z in uneven)
    low = stepped(
        Walk(tilted, lists, walk.found, walk.time, sunk), data, jx.key(0), Pace(noise=0.0)
    )
    assert low.logits is not None
    for level, given in zip(low.cascade.levels, low.logits, strict=True):
        assert float(given[0]) == LEAST_LOGIT
        assert 0.0 < float(level.weights.astype(jnp.float32)[0]) < 1e-30


def test_without_noise_the_atoms_and_the_logits_go_down():
    """With every path listed and no noise, steps of the atoms and the logits together do not
    raise the potential, and end where its gradient in the logits is none."""
    cascade, lists, data = scene(2, 3, 9)
    walk = begun(cascade, lists, data)
    run = jax.jit(traced, static_argnames="steps")
    for pace in (Pace(noise=0.0, dirichlet=1.0), Pace(noise=0.0, dirichlet=0.5)):
        ends, values = run(walk, data, jx.key(1), pace, steps=20000)
        values = np.concatenate([[float(potential(walk, pace))], np.asarray(values)])
        assert np.all(np.diff(values) <= 1e-9)
        assert values[0] - values[-1] > 0.5
        left = jax.grad(surface, argnums=1)(
            ends.cascade.atoms, ends.logits, ends.cascade, ends.lists, ends.found.shares, data, pace
        )
        assert max(float(jnp.max(jnp.abs(slope))) for slope in left) < 1e-3 * COUNT


def test_whether_the_walk_is_at_rest():
    """At a ``t`` so high that the data say nothing, a walk from its law has an ``unrest`` of
    the order of the largest of as many standard normals as it has coordinates, however long
    the stretch; one with a weight far from a law that pulls it hard has much more, and more over a
    longer stretch while it is on its way; without noise there is none."""
    cascade, lists, data = scene(2, 3, 9)
    start = begun(cascade.with_observation(Gaussian(1e9)), lists, data)
    pace = Pace(caution=0.5, dirichlet=1.0)
    run = jax.jit(walked, static_argnames="steps")
    assert float(unrest(start)) == 0.0
    walk = run(start, data, jx.key(3), pace, steps=5000)
    for steps in (500, 5000):
        seen = [
            float(unrest(run(rested(walk), data, jx.key(seed), pace, steps=steps)))
            for seed in range(8)
        ]
        assert 0.5 < np.median(seen) < 3.5
    far = tuple(z.at[0].set(-75.0) for z in _logits_of(start.cascade))
    far = tuple(z - jx.logsumexp(z) for z in far)
    tilted = start.cascade.with_levels(
        tuple(
            level.with_weights(jnp.exp(z))
            for level, z in zip(start.cascade.levels, far, strict=True)
        )
    )
    off = Walk(tilted, lists, begun(tilted, lists, data).found, start.time, far)
    firm = Pace(caution=0.5, dirichlet=20.0)
    short = float(unrest(run(off, data, jx.key(0), firm, steps=50)))
    long = float(unrest(run(off, data, jx.key(0), firm, steps=400)))
    assert long > short > 4.5
    quiet = Pace(caution=0.5, noise=0.0, dirichlet=1.0)
    assert float(unrest(run(start, data, jx.key(0), quiet, steps=10))) == 0.0


def test_every_path_kept():
    """``every`` lists each path once; with them the listed likelihood is the whole sum over
    paths, and a step leaves the lists as they are."""
    cascade, _, data = scene(2, 3, 1)
    lists = every(cascade, COUNT)
    assert lists.slots.shape == (COUNT, 9, 2)
    assert len({tuple(int(v) for v in path) for path in np.asarray(lists.slots[0])}) == 9
    ends = (
        cascade.scales[0] * cascade.atoms[0][:, None, :]
        + cascade.scales[1] * cascade.atoms[1][None, :, :]
    ).reshape(9, DIMENSION)
    gaps = data[:, None, :] - ends[None]
    logs = -jnp.sum(gaps**2, -1) / (2 * VARIANCE) - DIMENSION / 2 * jnp.log(2 * jnp.pi * VARIANCE)
    exact = jx.logsumexp_last(logs + jnp.log(1.0 / 9.0))
    walk = begun(cascade, lists, data)
    np.testing.assert_allclose(walk.found.log_likelihood, exact, rtol=1e-9)
    after = stepped(walk, data, jx.key(0), Pace())
    np.testing.assert_array_equal(after.lists.slots, lists.slots)


def test_the_metric_of_the_data_that_are_there():
    """``observed`` against automatic differentiation: the sums over the data of the squares
    of the gradients of ``log p(y_n)`` in each coordinate of each atom and in each logit, and
    the derivative of each sum in its own coordinate."""
    cascade, _, data = scene(2, 3, 1)
    lists = every(cascade, COUNT)
    logits = tuple(
        jnp.log(level.weights) + jnp.linspace(-1.0, 1.0, level.slots) for level in cascade.levels
    )
    logits = tuple(z - jx.logsumexp(z) for z in logits)

    def placed(atoms, given):
        pairs = zip(cascade.levels, atoms, given, strict=True)
        levels = tuple(
            level.with_atoms(a).with_weights(jnp.exp(z - jx.logsumexp(z))) for level, a, z in pairs
        )
        return cascade.with_levels(levels)

    def squares(atoms, given):
        def one(datum, a, z):
            return listed_log_likelihood(placed(a, z), every(cascade, 1), datum[None])[0]

        each = jax.vmap(jax.grad(one, argnums=(1, 2)), in_axes=(0, None, None))(data, atoms, given)
        return tuple(jnp.sum(part**2, axis=0) for part in each[0]), tuple(
            jnp.sum(part**2, axis=0) for part in each[1]
        )

    here = placed(cascade.atoms, logits)
    found = observed(here, lists, begun(here, lists, data).found.shares, data)
    over_atoms, over_logits = squares(cascade.atoms, logits)
    turn_atoms = jax.jacfwd(lambda a: squares(a, logits)[0])(cascade.atoms)
    turn_logits = jax.jacfwd(lambda z: squares(cascade.atoms, z)[1])(logits)
    for index in range(2):
        np.testing.assert_allclose(found[index][0], over_atoms[index], rtol=1e-8)
        np.testing.assert_allclose(found[index][2], over_logits[index], rtol=1e-8)
        own = jnp.einsum("kiki->ki", turn_atoms[index][index])
        np.testing.assert_allclose(found[index][1], own, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(
            found[index][3], jnp.diagonal(turn_logits[index][index]), rtol=1e-7, atol=1e-9
        )


@pytest.mark.parametrize("noise,dirichlet", [(1.0, 1.0), (0.5, 1.0), (1.0, 2.0)])
def test_the_metric_of_the_data_keeps_the_priors(noise, dirichlet):
    """At a ``t`` so high that the data say nothing, with every path kept and the metric of the
    data that are there, the steps keep the weights ``Dirichlet(α / ε)`` and the atoms the
    prior's Gaussian."""
    cascade, _, data = scene(2, 3, 1)
    hot = cascade.with_observation(Gaussian(1e9))
    walk = begun(hot, every(hot, COUNT), data)
    pace = Pace(caution=0.1, noise=noise, dirichlet=dirichlet)

    def advanced(present, key):
        after = stepped(present, data, key, pace)
        weights = jnp.stack([level.weights for level in after.cascade.levels])
        return after, (weights, jnp.stack(after.cascade.atoms))

    walk = jax.jit(walked, static_argnames="steps")(walk, data, jx.key(3), pace, steps=5000)
    seen, places = jax.jit(lambda start, keys: jx.scan(advanced, start, keys)[1])(
        walk, jx.split_key(jx.key(4), 400000)
    )
    rooms = 3
    np.testing.assert_allclose(jnp.mean(seen, axis=0), 1.0 / rooms, atol=0.02)
    exact = (rooms - 1) / (rooms**2 * (rooms * dirichlet / noise + 1))
    np.testing.assert_allclose(jnp.var(seen, axis=0), exact, rtol=0.12)
    np.testing.assert_allclose(jnp.mean(places, axis=0), 0.0, atol=0.03)
    np.testing.assert_allclose(jnp.var(places, axis=0), noise / DIMENSION / 0.95, rtol=0.1)


def affine_scene(depth, room, seed=0):
    """An affine cascade from the prior with unequal weights, at a ``t`` where the data say
    something, and data near its endpoints."""
    drawn = from_prior(jx.key(seed), depth, room, DIMENSION, 0.05, jnp.float64, affine=True)
    levels = tuple(
        level.with_weights(jnp.linspace(1.0, 2.0, room) / jnp.sum(jnp.linspace(1.0, 2.0, room)))
        for level in drawn.levels
    )
    cascade = drawn.with_levels(levels)
    keys = jx.split_key(jx.key(seed + 1), COUNT)
    data = jax.vmap(cascade.sample)(keys)
    return cascade, data


def test_the_states_of_the_affine_rule_are_those_of_the_cascade():
    """``reached`` against the cascade's own recursion, path by path."""
    cascade, _ = affine_scene(3, 3)
    lists = every(cascade, 2)
    states = reached(cascade.rule, cascade.scales, cascade.atoms, lists.slots)
    for place, path in enumerate(lists.slots[0]):
        own = cascade.states(path)
        for level in range(4):
            np.testing.assert_allclose(states[level][0, place], own[level].value, atol=1e-12)


def test_the_metric_of_the_data_that_are_there_under_the_affine_rule():
    """``observed`` against automatic differentiation under the affine rule, three levels deep
    so that the later levels turn the move of an atom twice."""
    cascade, data = affine_scene(3, 2)
    lists = every(cascade, COUNT)
    logits = tuple(jnp.log(level.weights) for level in cascade.levels)

    def placed(atoms, given):
        pairs = zip(cascade.levels, atoms, given, strict=True)
        levels = tuple(
            level.with_atoms(a).with_weights(jnp.exp(z - jx.logsumexp(z))) for level, a, z in pairs
        )
        return cascade.with_levels(levels)

    def squares(atoms, given):
        def one(datum, a, z):
            return listed_log_likelihood(placed(a, z), every(cascade, 1), datum[None])[0]

        each = jax.vmap(jax.grad(one, argnums=(1, 2)), in_axes=(0, None, None))(data, atoms, given)
        return tuple(jnp.sum(part**2, axis=0) for part in each[0]), tuple(
            jnp.sum(part**2, axis=0) for part in each[1]
        )

    found = observed(cascade, lists, begun(cascade, lists, data).found.shares, data)
    over_atoms, over_logits = squares(cascade.atoms, logits)
    turn_atoms = jax.jacfwd(lambda a: squares(a, logits)[0])(cascade.atoms)
    turn_logits = jax.jacfwd(lambda z: squares(cascade.atoms, z)[1])(logits)
    for index in range(3):
        np.testing.assert_allclose(found[index][0], over_atoms[index], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(found[index][2], over_logits[index], rtol=1e-8)
        own = jnp.einsum("kijkij->kij", turn_atoms[index][index])
        np.testing.assert_allclose(found[index][1], own, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(
            found[index][3], jnp.diagonal(turn_logits[index][index]), rtol=1e-7, atol=1e-9
        )


def test_the_affine_walk_keeps_the_priors():
    """At a ``t`` so high that the data say nothing, the steps under the affine rule keep the
    weights uniform on the simplex and every coordinate of ``[b A]`` at the prior's Gaussian."""
    cascade, data = affine_scene(2, 3)
    hot = cascade.with_observation(Gaussian(1e9))
    walk = begun(hot, every(hot, COUNT), data)
    pace = Pace(caution=0.1, noise=1.0, dirichlet=1.0)

    def advanced(present, key):
        after = stepped(present, data, key, pace)
        weights = jnp.stack([level.weights for level in after.cascade.levels])
        return after, (weights, jnp.stack(after.cascade.atoms))

    walk = jax.jit(walked, static_argnames="steps")(walk, data, jx.key(3), pace, steps=5000)
    seen, places = jax.jit(lambda start, keys: jx.scan(advanced, start, keys)[1])(
        walk, jx.split_key(jx.key(4), 200000)
    )
    np.testing.assert_allclose(jnp.mean(seen, axis=0), 1.0 / 3, atol=0.02)
    np.testing.assert_allclose(jnp.var(seen, axis=0), 2 / (9 * 4), rtol=0.15)
    np.testing.assert_allclose(jnp.mean(places, axis=0), 0.0, atol=0.04)
    spread = jnp.var(places, axis=0)
    np.testing.assert_allclose(spread[0][:, :, :1], 1.0 / DIMENSION / 0.95, rtol=0.12)
    np.testing.assert_allclose(spread[1], 1.0 / DIMENSION / 0.95, rtol=0.12)
    assert jnp.all(places[:, 0, :, :, 1:] == 0.0)  # the A of level 0 is not walked


def test_the_affine_walk_leaves_the_linear_part_of_level_zero_at_zero():
    """Level 0 moves ``x_0 = 0``: its ``A`` is no parameter; it starts at zero and no step
    moves it, while its ``b`` and the ``A`` of level 1 move."""
    cascade, data = affine_scene(2, 3, 5)
    assert jnp.all(cascade.atoms[0][:, :, 1:] == 0.0)
    walk = begun(cascade, every(cascade, COUNT), data)
    pace = Pace(caution=0.1, noise=1.0, dirichlet=1.0)
    for step in range(5):
        walk = stepped(walk, data, jx.key(step), pace)
    assert jnp.all(walk.cascade.atoms[0][:, :, 1:] == 0.0)
    assert jnp.all(walk.cascade.atoms[0][:, :, 0] != cascade.atoms[0][:, :, 0])
    assert jnp.all(walk.cascade.atoms[1] != cascade.atoms[1])
    assert jnp.isfinite(unrest(walk))


@pytest.mark.parametrize("affine", [False, True])
def test_the_search_from_the_coarsest_level_finds_the_heaviest_paths(affine):
    """At a cold ``t`` the paths ``sought`` lists for a datum are its heaviest ones among all,
    for either rule, and they are distinct."""
    drawn = from_prior(jx.key(2), 3, 4, DIMENSION, 1e-4, jnp.float64, affine=affine)
    data = jax.vmap(drawn.sample)(jx.split_key(jx.key(3), COUNT))
    whole = every(drawn, COUNT)
    ends = reached(drawn.rule, drawn.scales, drawn.atoms, whole.slots)[-1]
    weight = sum(
        jnp.log(level.weights)[whole.slots[..., index]] for index, level in enumerate(drawn.levels)
    )
    mark = weight - 0.5 * jnp.sum((data[:, None, :] - ends) ** 2, axis=-1) / 1e-4
    found = sought(drawn, data, 3, 12)
    assert bool(jnp.all(found.listed))
    order = jnp.argsort(-mark, axis=1)[:, :3]
    best = jnp.take_along_axis(whole.slots, order[:, :, None], axis=1)
    np.testing.assert_array_equal(found.slots[:, 0], best[:, 0])
    np.testing.assert_array_equal(found.slots, best)
