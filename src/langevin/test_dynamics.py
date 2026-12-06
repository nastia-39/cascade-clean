"""Langevin dynamics of the atoms (``langevin.dynamics``): the force and the stiffness against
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
    chains,
    charge,
    confinement,
    every,
    force,
    from_prior,
    observed,
    path_masses,
    potential,
    reached,
    rested,
    sought,
    stepped,
    stiffness,
    surface,
    swept,
    tiered,
    toll,
    traced,
    unrest,
    walked,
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


@SHAPES
def test_stiffness_bounds_the_curvature(depth, atoms, room):
    """``d Λ`` is the largest curvature of ``V_t`` where every datum lists one path, and is not
    below it otherwise: what the lists leave out of ``d I + C/t`` is negative."""
    cascade, lists, data = scene(depth, atoms, room)
    walk = begun(cascade, lists, data)
    value, flat = listed_objective(cascade, lists, data)
    curvature = DIMENSION * jnp.eye(flat.shape[0]) - jax.hessian(value)(flat)
    top = float(jnp.linalg.eigvalsh(curvature)[-1])
    bound = DIMENSION * float(stiffness(cascade, lists, walk.found.shares))
    if room == 1:
        masses = path_masses(cascade, lists, walk.found.shares)
        whole = DIMENSION * jnp.eye(flat.shape[0]) + jnp.kron(masses / VARIANCE, jnp.eye(DIMENSION))
        np.testing.assert_allclose(curvature, whole, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(bound, top, rtol=1e-9)
    else:
        assert bound >= top * (1 - 1e-9)


def test_a_step_without_noise_lowers_the_potential():
    """The drift alone is a descent of ``V_t`` on the lists it was taken on, for ``c < 2``."""
    cascade, lists, data = scene(3, 3, 5)
    walk = begun(cascade, lists, data)
    pace = Pace(0.5)
    length = pace.caution / stiffness(cascade, lists, walk.found.shares)
    pulls = force(cascade, lists, walk.found.shares, data)
    moved = cascade.with_atoms(
        tuple(
            atoms + length * (pull / DIMENSION - atoms)
            for atoms, pull in zip(cascade.atoms, pulls, strict=True)
        )
    )
    assert float(potential(begun(moved, lists, data), pace)) < float(potential(walk, pace))


@pytest.mark.parametrize("noise", [1.0, 0.01])
def test_steps_keep_the_posterior_of_one_atom(noise):
    """One level, one atom: the posterior of ``b`` given ``y_n = s b + √t ξ_n`` is Gaussian
    with precision ``d + N s²/t`` a coordinate.  The chain of Euler steps keeps a Gaussian of
    the same mean and of that variance times ``ε / (1 − c/2)``; the noise is what sets it."""
    count, caution, chains, steps = 25, 0.5, 2000, 60
    truth = from_prior(jx.key(0), 1, 1, DIMENSION, VARIANCE)
    data = jx.vmap(truth.sample)(jx.split_key(jx.key(1), count))
    scale = float(truth.scales[0])
    precision = DIMENSION + count * scale**2 / VARIANCE
    mean = scale * jnp.sum(data, axis=0) / VARIANCE / precision
    lists = PathLists.single(truth.levels, count, 1)

    def ended(key):
        start_key, walk_key = jx.split_key(key, 2)
        start = from_prior(start_key, 1, 1, DIMENSION, VARIANCE)
        return walked(begun(start, lists, data), data, walk_key, Pace(caution, noise=noise), steps)

    ends = jax.jit(jx.vmap(ended))(jx.split_key(jx.key(2), chains))
    atoms = ends.cascade.atoms[0][:, 0, :]  # (chains, d)
    spread = noise / precision / (1.0 - caution / 2.0)
    error = float(jnp.sqrt(spread / chains))
    np.testing.assert_allclose(jnp.mean(atoms, axis=0), mean, atol=5 * error)
    np.testing.assert_allclose(jnp.mean(jnp.var(atoms, axis=0)), spread, rtol=0.08)
    np.testing.assert_allclose(ends.time, steps * caution / (precision / DIMENSION), rtol=1e-9)


def test_a_walk_keeps_the_weights_and_lists_distinct_paths():
    cascade, lists, data = scene(3, 4, 5)
    walk = jax.jit(walked, static_argnames="steps")(
        begun(cascade, lists, data), data, jx.key(3), Pace(), steps=20
    )
    for before, after in zip(cascade.levels, walk.cascade.levels, strict=True):
        np.testing.assert_array_equal(before.weights, after.weights)
        assert not np.allclose(before.atoms, after.atoms)
    slots = np.asarray(walk.lists.slots)
    listed = np.asarray(walk.lists.listed)
    for paths, held in zip(slots, listed, strict=True):
        assert len({tuple(p) for p in paths[held]}) == int(held.sum())
    np.testing.assert_allclose(jnp.sum(walk.found.shares, axis=1), 1.0, rtol=1e-9)
    assert float(walk.time) > 0
    assert bool(jnp.all(jnp.isfinite(stepped(walk, data, jx.key(4), Pace()).cascade.atoms[0])))


def test_without_the_prior_the_drift_is_the_force_alone():
    """At ``γ = 0`` and without noise a step is ``θ + h ∇ℓ_t / d`` with ``h = c t d / λ_max(C)``,
    and the trace holds the potential after every step: the listed likelihood alone."""
    cascade, lists, data = scene(3, 3, 5)
    walk = begun(cascade, lists, data)
    pace = Pace(0.5, prior=0.0, noise=0.0)
    masses = path_masses(cascade, lists, walk.found.shares)
    length = 0.5 * VARIANCE * DIMENSION / float(jnp.linalg.eigvalsh(masses)[-1])
    after = stepped(walk, data, jx.key(0), pace)
    pulls = force(cascade, lists, walk.found.shares, data)
    for moved, atoms, pull in zip(after.cascade.atoms, cascade.atoms, pulls, strict=True):
        np.testing.assert_allclose(moved, atoms + length * pull / DIMENSION, rtol=1e-9)
    ended, trace = traced(walk, data, jx.key(0), pace, 5)
    np.testing.assert_allclose(trace[0], potential(after, pace), rtol=1e-12)
    np.testing.assert_allclose(trace[-1], -jnp.sum(ended.found.log_likelihood), rtol=1e-12)
    assert float(trace[-1]) < float(potential(walk, pace))


def test_sweeps_keep_the_posterior_of_the_paths():
    """Many paths of a few data after some sweeps: how often each path is held is its share
    ``π_κ k_t(y_n − e_κ) / p_t(y_n)`` of the datum, over every path."""
    count, size = 4, 6000
    cascade = from_prior(jx.key(5), 2, 3, DIMENSION, VARIANCE)
    data = jx.vmap(cascade.sample)(jx.split_key(jx.key(6), count))
    lists = chains(cascade, count, size)
    for key in jx.split_key(jx.key(7), 8):
        lists = jax.jit(swept)(cascade, lists, data, key)
    every = jx.grid([3, 3])
    weights = jx.vmap(lambda datum: jx.vmap(lambda path: cascade.log_joint(datum, path))(every))(
        data
    )
    shares = jnp.exp(weights - jax.nn.logsumexp(weights, axis=1, keepdims=True))
    held = np.asarray(lists.slots[..., 0] * 3 + lists.slots[..., 1])
    often = np.stack([np.bincount(row, minlength=9) for row in held]) / size
    np.testing.assert_allclose(often, shares, atol=4 * 0.5 / np.sqrt(size))


def test_hot_and_without_the_prior_drawn_paths_bring_every_level_to_one_point():
    """At a hot ``t`` every atom holds data when the paths are drawn, and the data alone pull
    the atoms of a level together; kept as the heaviest, the lists leave atoms without any."""
    depth, atoms, count, hot = 2, 4, 200, 50.0
    truth = from_prior(jx.key(0), depth, atoms, DIMENSION, VARIANCE)
    data = jx.vmap(truth.sample)(jx.split_key(jx.key(1), count))
    start = from_prior(jx.key(2), depth, atoms, DIMENSION, hot)

    def spread(cascade):
        return [float(jnp.mean(jnp.sum((a - jnp.mean(a, 0)) ** 2, 1))) for a in cascade.atoms]

    pace = Pace(0.5, prior=0.0, noise=0.0, drawn=True)
    walk = jax.jit(walked, static_argnames="steps")(
        begun(start, chains(start, count, 8), data), data, jx.key(3), pace, steps=600
    )
    assert max(spread(walk.cascade)) < 1e-2 * min(spread(start))
    through = [
        np.bincount(np.asarray(walk.lists.slots[..., level]).ravel(), minlength=atoms)
        for level in range(depth)
    ]
    assert min(int(held.min()) for held in through) > 0


def test_a_mobility_for_each_level():
    """With ``m = 2`` and no noise the atoms of level ``l`` move by ``h 2^l (∇ℓ_t / d − θ)``, and
    where every datum lists one path ``d Λ`` is the largest eigenvalue of the curvature of
    ``V_t`` seen through the mobilities."""
    cascade, lists, data = scene(3, 4, 1)
    walk = begun(cascade, lists, data)
    pace = Pace(0.5, noise=0.0, mobility=2.0)
    rate = stiffness(cascade, lists, walk.found.shares, 1.0, 2.0)
    after = stepped(walk, data, jx.key(0), pace)
    pulls = force(cascade, lists, walk.found.shares, data)
    for level, (moved, atoms, pull) in enumerate(
        zip(after.cascade.atoms, cascade.atoms, pulls, strict=True)
    ):
        change = 0.5 / rate * 2.0 ** (level + 1) * (pull / DIMENSION - atoms)
        np.testing.assert_allclose(moved, atoms + change, rtol=1e-9, atol=1e-12)
    value, flat = listed_objective(cascade, lists, data)
    curvature = DIMENSION * jnp.eye(flat.shape[0]) - jax.hessian(value)(flat)
    root = jnp.sqrt(jnp.repeat(2.0 ** (jnp.arange(3) + 1), 4 * DIMENSION))
    top = jnp.linalg.eigvalsh(root[:, None] * curvature * root[None, :])[-1]
    np.testing.assert_allclose(DIMENSION * rate, top, rtol=1e-9)


def test_a_bound_on_the_spread_of_a_level():
    """With ``λ`` and no noise the atoms gain the drift ``−∇U / d`` of ``U = λ Σ_l v_l⁴``, the
    potential gains ``U``, and ``Λ`` gains a bound on the curvature of ``U``."""
    cascade, lists, data = scene(3, 4, 1)
    walk = begun(cascade, lists, data)
    spring = 7.0
    rate = stiffness(cascade, lists, walk.found.shares, 1.0, 1.0, spring)
    plain = stiffness(cascade, lists, walk.found.shares, 1.0, 1.0)

    def bound(atoms: tuple[jax.Array, ...]) -> jax.Array:
        return confinement(cascade.with_atoms(atoms), spring)

    slopes = jax.grad(bound)(cascade.atoms)
    after = stepped(walk, data, jx.key(0), Pace(0.5, noise=0.0, spring=spring))
    pulls = force(cascade, lists, walk.found.shares, data)
    for moved, atoms, pull, slope in zip(
        after.cascade.atoms, cascade.atoms, pulls, slopes, strict=True
    ):
        change = 0.5 / rate * ((pull - slope) / DIMENSION - atoms)
        np.testing.assert_allclose(moved, atoms + change, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        potential(walk, Pace(spring=spring)) - potential(walk, Pace()), bound(cascade.atoms)
    )
    flat = jnp.concatenate([atoms.reshape(-1) for atoms in cascade.atoms])
    shapes = [atoms.shape for atoms in cascade.atoms]

    def of_flat(values: jax.Array) -> jax.Array:
        parts, start = [], 0
        for shape in shapes:
            parts.append(values[start : start + shape[0] * shape[1]].reshape(shape))
            start += shape[0] * shape[1]
        return bound(tuple(parts))

    top = jnp.linalg.eigvalsh(jax.hessian(of_flat)(flat))[-1]
    assert float(top) > 0.0
    assert float(top) <= DIMENSION * float(rate - plain) * (1 + 1e-9)


def test_a_temperature_for_each_level():
    """With the levels at their own temperatures and no noise, level ``l`` moves by
    ``h (∇_l ℓ_{t_l} / d − θ)`` on the paths drawn at ``t_l``, ``h = c / max_l Λ_l``; the walk
    keeps the paths of the last level, and without the tiers it is the walk it was."""
    cascade, _, data = scene(3, 4, 1)
    walk = begun(cascade, chains(cascade, COUNT, 8), data)
    variances = jnp.asarray([8.0 * VARIANCE, 3.0 * VARIANCE, VARIANCE])
    pace = Pace(0.5, noise=0.0, drawn=True)
    after = stepped(tiered(walk, variances), data, jx.key(0), pace)
    assert after.tiers is not None
    shares = jnp.ones((COUNT, 8)) / 8
    views = [cascade.with_observation(Gaussian(variances[level])) for level in range(3)]
    rate = max(
        float(stiffness(view, lists, shares))
        for view, lists in zip(views, after.tiers.lists, strict=True)
    )
    for level, (moved, atoms) in enumerate(zip(after.cascade.atoms, cascade.atoms, strict=True)):
        pull = force(views[level], after.tiers.lists[level], shares, data)[level]
        np.testing.assert_allclose(
            moved, atoms + 0.5 / rate * (pull / DIMENSION - atoms), rtol=1e-9, atol=1e-12
        )
    np.testing.assert_array_equal(after.lists.slots, after.tiers.lists[-1].slots)
    assert tiered(after, None).tiers is None


def test_a_charge_for_each_distinct_position():
    """``U_t`` counts the places of a level: atoms at one place share one charge and a place far
    from the others pays its own.  Its gradient is that of automatic differentiation, its
    curvature is under the bound, and a step without noise gains the drift ``−∇U / d``."""
    cascade, lists, data = scene(3, 4, 1)
    sharp = 3.0
    far = tuple(40.0 * atoms for atoms in cascade.atoms)
    one = tuple(jnp.zeros_like(atoms) for atoms in cascade.atoms)
    apart = charge(cascade.with_atoms(far), COUNT, sharp)[0]
    together = charge(cascade.with_atoms(one), COUNT, sharp)[0]

    def placed(held: jax.Array, scale: jax.Array) -> jax.Array:
        return 0.5 * DIMENSION * jnp.log1p(held * scale**2 / (VARIANCE * DIMENSION))

    np.testing.assert_allclose(apart, 4 * jnp.sum(placed(COUNT / 4, cascade.scales)), rtol=1e-9)
    np.testing.assert_allclose(together, jnp.sum(placed(COUNT, cascade.scales)), rtol=1e-9)

    near = tuple(0.3 * atoms for atoms in cascade.atoms)
    close = cascade.with_atoms(near)
    value, slopes, bounds = charge(close, COUNT, sharp)

    def of_atoms(atoms: tuple[jax.Array, ...]) -> jax.Array:
        return charge(close.with_atoms(atoms), COUNT, sharp)[0]

    for slope, exact in zip(slopes, jax.grad(of_atoms)(near), strict=True):
        np.testing.assert_allclose(slope, exact, rtol=1e-8, atol=1e-10)
    for level in range(3):

        def of_level(flat: jax.Array, level: int = level) -> jax.Array:
            moved = tuple(
                flat.reshape(near[level].shape) if index == level else atoms
                for index, atoms in enumerate(near)
            )
            return of_atoms(moved)

        top = jnp.linalg.eigvalsh(jax.hessian(of_level)(near[level].reshape(-1)))[-1]
        assert float(top) <= DIMENSION * float(bounds[level])
    walk = begun(close, lists, data)
    rate = stiffness(close, lists, walk.found.shares) + jnp.max(bounds)
    after = stepped(walk, data, jx.key(0), Pace(0.5, noise=0.0, sharp=sharp))
    pulls = force(close, lists, walk.found.shares, data)
    for moved, atoms, pull, slope in zip(after.cascade.atoms, near, pulls, slopes, strict=True):
        change = 0.5 / rate * ((pull - slope) / DIMENSION - atoms)
        np.testing.assert_allclose(moved, atoms + change, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        potential(walk, Pace(sharp=sharp)) - potential(walk, Pace()), value, rtol=1e-9
    )
    assert float(charge(close, COUNT, 0.0)[0]) == 0.0


def test_the_gradient_of_the_one_objective():
    """``surface`` by automatic differentiation: in the atoms minus the force, with the prior;
    in the logits ``N (w − w g)`` with ``w g`` the share of the data through each atom, with
    the prior of the weights ``α (Q w − 1)`` more, and with the charge ``w (c − Σ w c)`` for
    each datum more."""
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
    for pace in (Pace(), Pace(prior=0.0, evidence=1.0), Pace(dirichlet=0.7)):

        def value(atoms, given, pace=pace):
            return surface(atoms, given, here, lists, shares, data, pace)

        down, tilt = jax.grad(value, argnums=(0, 1))(here.atoms, logits)
        pulls = force(here, lists, shares, data)
        through = level_weights(here, lists, shares)
        costs = toll(here, COUNT, pace.evidence)[1]
        for index, level in enumerate(here.levels):
            drift = pulls[index] - pace.prior * DIMENSION * level.atoms
            np.testing.assert_allclose(down[index], -drift, rtol=1e-9, atol=1e-9)
            w, c = level.weights, costs[index]
            exact = COUNT * (w - through[index]) + COUNT * w * (c - jnp.sum(w * c))
            exact = exact + pace.dirichlet * (level.slots * w - 1.0)
            np.testing.assert_allclose(tilt[index], exact, rtol=1e-9, atol=1e-9)


def test_one_step_of_the_atoms_and_the_logits():
    """At ``ρ = 0`` the weights stay.  Without noise a step moves every atom by ``h / d`` and
    every logit by ``ρ c / (N + α Q)`` times the gradient of ``surface``, ``h = c / Λ``, and leaves
    the weights a law; the potential is ``surface`` on the lists less ``α Σ log w``; and no logit
    is left below ``LEAST_LOGIT``."""
    cascade, lists, data = scene(2, 3, 9)
    walk = begun(cascade, lists, data)
    stays = stepped(walk, data, jx.key(0), Pace(dirichlet=1.0, evidence=1.0))
    for level, same in zip(cascade.levels, stays.cascade.levels, strict=True):
        np.testing.assert_array_equal(level.weights, same.weights)

    uneven = tuple(z + jnp.linspace(-1.0, 1.0, z.shape[0]) for z in walk.logits)
    uneven = tuple(z - jx.logsumexp(z) for z in uneven)
    tilted = cascade.with_levels(
        tuple(
            level.with_weights(jnp.exp(z)) for level, z in zip(cascade.levels, uneven, strict=True)
        )
    )
    walk = Walk(tilted, lists, begun(tilted, lists, data).found, walk.time, None, uneven)
    for pace in (
        Pace(caution=0.3, noise=0.0, mass=0.5, dirichlet=0.7),
        Pace(caution=0.3, noise=0.0, mass=1.0, prior=0.5, evidence=1.0),
    ):
        np.testing.assert_allclose(
            potential(walk, pace) - potential(walk, Pace(prior=pace.prior, evidence=pace.evidence)),
            -pace.dirichlet * weight_prior(tilted),
            rtol=1e-9,
            atol=1e-9,
        )
        after = stepped(walk, data, jx.key(0), pace)
        down, tilt = jax.grad(surface, argnums=(0, 1))(
            tilted.atoms, uneven, tilted, lists, walk.found.shares, data, pace
        )
        length = pace.caution / stiffness(tilted, lists, walk.found.shares, pace.prior)
        np.testing.assert_allclose(after.time, length, rtol=1e-12)
        for level, moved, given, pull, slope, was in zip(
            tilted.levels, after.cascade.levels, after.logits, down, tilt, uneven, strict=True
        ):
            np.testing.assert_allclose(
                moved.atoms, level.atoms - length * pull / DIMENSION, rtol=1e-9, atol=1e-12
            )
            metric = COUNT + pace.dirichlet * level.slots
            aim = was - pace.mass * pace.caution * slope / metric
            np.testing.assert_allclose(given, aim - jx.logsumexp(aim), rtol=1e-10)
            np.testing.assert_allclose(moved.weights, jnp.exp(given), rtol=1e-12)
            np.testing.assert_allclose(jnp.sum(moved.weights), 1.0, rtol=1e-12)
            assert not np.allclose(level.weights, moved.weights)

    sunk = tuple(z.at[0].set(-500.0) for z in walk.logits)
    low = stepped(
        Walk(tilted, lists, walk.found, walk.time, None, sunk),
        data,
        jx.key(0),
        Pace(noise=0.0, mass=1.0),
    )
    for level, given in zip(low.cascade.levels, low.logits, strict=True):
        assert float(given[0]) == LEAST_LOGIT
        assert 0.0 < float(level.weights.astype(jnp.float32)[0]) < 1e-30


def test_without_noise_the_atoms_and_the_logits_go_down():
    """With every path listed and no noise, steps of the atoms and the logits together do not
    raise the potential, and end where its gradient in the logits is none."""
    cascade, lists, data = scene(2, 3, 9)
    walk = begun(cascade, lists, data)
    run = jax.jit(traced, static_argnames="steps")
    for pace in (
        Pace(noise=0.0, mass=1.0, dirichlet=1.0),
        Pace(noise=0.0, mass=1.0, evidence=1.0),
    ):
        ends, values = run(walk, data, jx.key(1), pace, steps=20000)
        values = np.concatenate([[float(potential(walk, pace))], np.asarray(values)])
        assert np.all(np.diff(values) <= 1e-9)
        assert values[0] - values[-1] > 0.5
        left = jax.grad(surface, argnums=1)(
            ends.cascade.atoms, ends.logits, ends.cascade, ends.lists, ends.found.shares, data, pace
        )
        assert max(float(jnp.max(jnp.abs(slope))) for slope in left) < 1e-3 * COUNT


@pytest.mark.parametrize("noise,dirichlet", [(1.0, 1.0), (0.5, 1.0), (1.0, 2.0)])
def test_steps_keep_the_prior_of_the_weights(noise, dirichlet):
    """The one case where the law of the weights is known: at a ``t`` so high that the data say
    nothing, the steps keep ``exp(−F / ε)``, in which the ``Q`` weights of a level are
    ``Dirichlet(α / ε)``: the mean ``1/Q`` and the variance ``(Q − 1) / (Q² (Q α/ε + 1))``; at
    ``α = ε = 1`` uniform on the simplex (CLAUDE.md §1)."""
    cascade, lists, data = scene(2, 3, 9)
    walk = begun(cascade.with_observation(Gaussian(1e9)), lists, data)
    pace = Pace(caution=0.5, noise=noise, mass=1.0, dirichlet=dirichlet)

    def advanced(present, key):
        after = stepped(present, data, key, pace)
        return after, jnp.stack([level.weights for level in after.cascade.levels])

    walk = jax.jit(walked, static_argnames="steps")(walk, data, jx.key(3), pace, steps=5000)
    seen = jax.jit(lambda start, keys: jx.scan(advanced, start, keys)[1])(
        walk, jx.split_key(jx.key(4), 400000)
    )
    rooms = 3
    np.testing.assert_allclose(jnp.mean(seen, axis=0), 1.0 / rooms, atol=0.02)
    exact = (rooms - 1) / (rooms**2 * (rooms * dirichlet / noise + 1))
    np.testing.assert_allclose(jnp.var(seen, axis=0), exact, rtol=0.12)


def test_a_charge_for_the_weight_an_atom_holds():
    """The slopes of ``U_t`` against automatic differentiation, and one atom is charged less
    than two for the same weight."""
    cascade = scene(2, 3, 9)[0]
    weights = tuple(level.weights * jnp.linspace(0.5, 1.5, level.slots) for level in cascade.levels)
    weights = tuple(w / jnp.sum(w) for w in weights)

    def weighted(given):
        pairs = zip(cascade.levels, given, strict=True)
        return cascade.with_levels(tuple(level.with_weights(w) for level, w in pairs))

    def value(given):
        return toll(weighted(given), COUNT, 0.7)[0]

    slopes = toll(weighted(weights), COUNT, 0.7)[1]
    for slope, exact in zip(slopes, jax.grad(value)(weights), strict=True):
        np.testing.assert_allclose(COUNT * slope, exact, rtol=1e-10)
    one = (jnp.asarray([1.0, 0.0, 0.0]), weights[1])
    two = (jnp.asarray([0.5, 0.5, 0.0]), weights[1])
    assert float(value(one)) < float(value(two))


def test_whether_the_walk_is_at_rest():
    """At a ``t`` so high that the data say nothing, a walk from its law has an ``unrest`` of
    the order of the largest of as many standard normals as it has coordinates, however long
    the stretch; one with a weight far from a law that pulls it hard has much more, and more over a
    longer stretch while it is on its way; without noise there is none."""
    cascade, lists, data = scene(2, 3, 9)
    start = begun(cascade.with_observation(Gaussian(1e9)), lists, data)
    pace = Pace(caution=0.5, mass=1.0, dirichlet=1.0)
    run = jax.jit(walked, static_argnames="steps")
    assert float(unrest(start)) == 0.0
    walk = run(start, data, jx.key(3), pace, steps=5000)
    for steps in (500, 5000):
        seen = [
            float(unrest(run(rested(walk), data, jx.key(seed), pace, steps=steps)))
            for seed in range(8)
        ]
        assert 0.5 < np.median(seen) < 3.5
    far = tuple(z.at[0].set(-75.0) for z in start.logits)
    far = tuple(z - jx.logsumexp(z) for z in far)
    tilted = start.cascade.with_levels(
        tuple(
            level.with_weights(jnp.exp(z))
            for level, z in zip(start.cascade.levels, far, strict=True)
        )
    )
    off = Walk(tilted, lists, begun(tilted, lists, data).found, start.time, None, far)
    firm = Pace(caution=0.5, mass=1.0, dirichlet=20.0)
    short = float(unrest(run(off, data, jx.key(0), firm, steps=50)))
    long = float(unrest(run(off, data, jx.key(0), firm, steps=400)))
    assert long > short > 4.5
    quiet = Pace(caution=0.5, noise=0.0, mass=1.0, dirichlet=1.0)
    assert float(unrest(run(start, data, jx.key(0), quiet, steps=10))) == 0.0


def test_one_step_with_each_coordinate_at_its_own_curvature():
    """Without noise, with the paths drawn: the atom ``k`` of level ``l`` moves by
    ``c / (γ d + L N w_k s_l² / t)`` times the gradient of ``surface`` on those paths, and its
    logit by ``ρ c / ((N + α Q) w_k + α)`` times it; the time is ``c`` a step."""
    cascade, _, data = scene(2, 3, 9)
    walk = begun(cascade, chains(cascade, COUNT, 6), data)
    walk = walked(walk, data, jx.key(0), Pace(drawn=True, mass=1.0, dirichlet=1.0), 5)
    pace = Pace(caution=0.3, noise=0.0, prior=0.5, drawn=True, mass=0.7, dirichlet=0.6, each=True)
    start = rested(walk)
    after = stepped(start, data, jx.key(1), pace)
    held = jnp.ones(after.lists.listed.shape) / after.lists.size
    down, tilt = jax.grad(surface, argnums=(0, 1))(
        start.cascade.atoms, start.logits, start.cascade, after.lists, held, data, pace
    )
    np.testing.assert_allclose(after.time, 0.3, rtol=1e-12)
    for index, level in enumerate(start.cascade.levels):
        holds = COUNT * level.weights
        scale = start.cascade.scales[index]
        stiff = 0.5 * DIMENSION + 2 * holds * scale**2 / VARIANCE
        aim = level.atoms - 0.3 * down[index] / stiff[:, None]
        np.testing.assert_allclose(after.cascade.atoms[index], aim, rtol=1e-9, atol=1e-12)
        own = (COUNT + 0.6 * level.slots) * level.weights + 0.6
        tipped = start.logits[index] - 0.7 * 0.3 * tilt[index] / own
        np.testing.assert_allclose(after.logits[index], tipped - jx.logsumexp(tipped), rtol=1e-9)


@pytest.mark.parametrize("noise,dirichlet", [(1.0, 1.0), (0.5, 1.0), (1.0, 2.0)])
def test_each_coordinate_at_its_own_curvature_keeps_the_priors(noise, dirichlet):
    """At a ``t`` so high that the data say nothing, with the paths drawn and each coordinate
    at its own curvature, the steps keep the weights ``Dirichlet(α / ε)`` and every coordinate
    of every atom the prior's Gaussian, of the variance ``ε / d`` over ``1 − c / 2`` for the
    Euler step."""
    cascade, _, data = scene(2, 3, 9)
    hot = cascade.with_observation(Gaussian(1e9))
    walk = begun(hot, chains(hot, COUNT, 4), data)
    pace = Pace(caution=0.2, noise=noise, drawn=True, mass=1.0, dirichlet=dirichlet, each=True)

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
    np.testing.assert_allclose(jnp.var(places, axis=0), noise / DIMENSION / 0.9, rtol=0.1)


@pytest.mark.parametrize("noise", [1.0, 0.25])
def test_each_coordinate_at_its_own_curvature_keeps_the_posterior_of_one_atom(noise):
    """One level, one atom, as above: with its own curvature ``d + N s²/t`` the chain keeps the
    Gaussian of that precision, over ``1 − c/2``."""
    count, caution, many, steps = 25, 0.5, 2000, 60
    truth = from_prior(jx.key(0), 1, 1, DIMENSION, VARIANCE)
    data = jx.vmap(truth.sample)(jx.split_key(jx.key(1), count))
    scale = float(truth.scales[0])
    precision = DIMENSION + count * scale**2 / VARIANCE
    mean = scale * jnp.sum(data, axis=0) / VARIANCE / precision
    pace = Pace(caution, noise=noise, drawn=True, each=True)

    def ended(key):
        start_key, walk_key = jx.split_key(key, 2)
        start = from_prior(start_key, 1, 1, DIMENSION, VARIANCE)
        return walked(begun(start, chains(start, count, 1), data), data, walk_key, pace, steps)

    ends = jax.jit(jx.vmap(ended))(jx.split_key(jx.key(2), many))
    atoms = ends.cascade.atoms[0][:, 0, :]
    spread = noise / precision / (1.0 - caution / 2.0)
    error = float(jnp.sqrt(spread / many))
    np.testing.assert_allclose(jnp.mean(atoms, axis=0), mean, atol=5 * error)
    np.testing.assert_allclose(jnp.mean(jnp.var(atoms, axis=0)), spread, rtol=0.08)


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
    after = stepped(walk, data, jx.key(0), Pace(mass=1.0, dirichlet=1.0, each=True))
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
    pace = Pace(caution=0.1, noise=noise, mass=1.0, dirichlet=dirichlet, each=True, seen=True)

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


def test_the_metric_of_the_data_keeps_the_law_of_the_other_metric():
    """Where the data say much: one level of two atoms and their weights, every path kept.
    The steps with the metric of the data that are there, which changes from place to place,
    and the steps with the one metric for all keep the same law: the means of the larger
    weight, of the potential and of the square of the atoms agree."""
    cascade, _, data = scene(1, 2, 1)
    lists = every(cascade, COUNT)

    def means(pace, steps, seed):
        def advanced(present, key):
            after = stepped(present, data, key, pace)
            heavy = jnp.max(after.cascade.levels[0].weights)
            size = jnp.sum(after.cascade.atoms[0] ** 2)
            return after, jnp.stack([heavy, potential(after, pace), size])

        walk = jax.jit(walked, static_argnames="steps")(
            begun(cascade, lists, data), data, jx.key(seed), pace, steps=steps // 10
        )
        seen = jax.jit(lambda start, keys: jx.scan(advanced, start, keys)[1])(
            walk, jx.split_key(jx.key(seed + 1), steps)
        )
        return np.asarray(jnp.mean(seen, axis=0))

    plain = means(Pace(caution=0.1, mass=1.0, dirichlet=1.0), 400000, 5)
    there = means(Pace(caution=0.05, mass=1.0, dirichlet=1.0, each=True, seen=True), 400000, 7)
    np.testing.assert_allclose(there[0], plain[0], atol=0.02)
    np.testing.assert_allclose(there[1], plain[1], atol=0.4)
    np.testing.assert_allclose(there[2], plain[2], rtol=0.05)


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
    pace = Pace(caution=0.1, noise=1.0, mass=1.0, dirichlet=1.0, each=True, seen=True)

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
    pace = Pace(caution=0.1, noise=1.0, mass=1.0, dirichlet=1.0, each=True, seen=True)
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
