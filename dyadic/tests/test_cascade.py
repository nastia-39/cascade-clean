"""A cascade from the origin (``dyadic.model.cascade``): what a level makes of a state, the
endpoints of its paths, the paths drawn, and a truth drawn from the prior; and the lengths of
the data."""

from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from jaxtyping import Array, Float
from scipy.special import logsumexp

from dyadic.em.step import Point
from dyadic.model.basis import Basis
from dyadic.model.below import Below, kept, same
from dyadic.model.cascade import Cascade, scale
from dyadic.model.level import Level
from dyadic.numbers import zeros
from dyadic.scene.target import Scene
from dyadic.settings import plenty

WIDE = 3
LENGTH = math.sqrt(3.0)
ATOMS = (3, 2, 4)

type Doubles = npt.NDArray[np.float64]


def double(values: Float[Array, ...]) -> Doubles:
    """``values`` in double precision."""
    return np.asarray(values, np.float64)


def affine(state: Doubles, length: float) -> Doubles:
    """The features of two orders at ``state``, written out: ``e(x) (1, x/λ)``."""
    envelope = math.exp(-float(state @ state) / (2.0 * length**2))
    return envelope * np.concatenate([np.ones(1), state / length])


def made(point: Cascade, level: int, state: Doubles) -> tuple[Doubles, Doubles]:
    """What the level ``level`` of ``point``, on two orders, makes of ``state``, written
    out in double precision: ``log w_j`` and the state after every atom."""
    atoms, features = point.levels[level], affine(state, float(point.of_moves.length))
    masses = double(atoms.log_masses)
    fields = masses + double(atoms.logits) @ features[1:]
    moves = np.tensordot(double(atoms.moves), features, axes=(1, 0))
    return fields - logsumexp(fields), state + 0.5**level * moves


def written(point: Cascade) -> tuple[Doubles, Doubles]:
    """The endpoint and ``log w`` of every path of ``point``, a path at a time, in the
    order of ``Cascade.endpoints``."""
    ends: list[Doubles] = []
    logs: list[float] = []
    for path in itertools.product(*(range(level.count) for level in point.levels)):
        state, log = np.zeros(point.dimension), 0.0
        for level, atom in enumerate(path):
            taken, after = made(point, level, state)
            state, log = after[atom], log + float(taken[atom])
        ends.append(state)
        logs.append(log)
    return np.stack(ends), np.asarray(logs)


def of_levels(basis: Basis, seed: int = 0) -> Cascade:
    """A cascade of three levels with moves on ``basis`` and logits on the same without
    the degree 0, of 3, 2 and 4 atoms that do not weigh the same: 24 paths."""
    of_logits = Basis.of(float(basis.length), basis.dimension, basis.orders, 1)
    cascade = Cascade.none(of_logits, basis)
    for place, count in enumerate(ATOMS):
        key = jax.random.fold_in(jax.random.key(seed), place)
        level = Level.drawn(key, count, of_logits, basis)
        masses = jax.random.normal(jax.random.fold_in(key, 1), (count,), jnp.float32)
        cascade = cascade.opened(Level(level.logits, level.moves, masses))
    return cascade


@pytest.fixture(scope="module")
def point() -> Cascade:
    """A cascade of three levels in 3 dimensions, logits and moves on two orders."""
    return of_levels(Basis.of(LENGTH, WIDE, 2))


def test_what_lies_below_a_level() -> None:
    """With every order kept and atoms without number a move of the level ``j`` is ``4⁻ʲ`` a
    coordinate and what lies below the level ``i`` is ``Σ_{j > i} 4⁻ʲ``; a cut keeps less of
    a move away from the origin, and of ``K`` atoms the part ``1 − p`` is spread."""
    assert kept(1, 0.0) == 1.0 and kept(2, 1.0) == pytest.approx(2.0 / math.e)
    assert kept(40, 3.0) == pytest.approx(1.0)
    assert same(1, 1.0) == 1.0 and same(20, 0.0) == pytest.approx(1.0 / 20.0)
    assert same(20, 1.0) == pytest.approx(0.11, abs=0.005)
    full = Below.of(3, 8, 2.0 * 8.0**0.5, 40, 40, 20)
    assert full.moves == pytest.approx([1.0, 0.25, 0.0625])
    # the field of a logit is nothing at the origin: of the variance 1 − e^{−μ} at a state
    squares = [sum(4.0**-k for k in range(level)) for level in range(40)]
    left = [
        4.0**-level * (1.0 - same(20, 1.0 - math.exp(-square / 4.0)))
        for level, square in enumerate(squares)
    ]
    assert full.spreads[0] == pytest.approx(sum(left[1:]))
    assert full.spreads[2] == pytest.approx(sum(left[3:]))
    assert full.spreads[0] < (1.0 - 1.0 / 20.0) / 3.0
    cut = Below.of(3, 8, 2.0 * 8.0**0.5, 2, 2, 20)
    assert cut.moves[0] == 1.0 and cut.moves[1] == pytest.approx(0.25 * kept(2, 0.25))
    assert 0.8 * full.spreads[0] < cut.spreads[0] < full.spreads[0]
    assert plenty(20) == 600 and plenty(100) == 4606


def test_a_cascade_of_no_level_is_the_origin() -> None:
    basis = Basis.of(1.0, WIDE, 2)
    none = Cascade.none(basis, basis)
    assert none.depth == 0 and none.dimension == WIDE and float(none.energy) == 0.0
    ends = none.endpoints
    assert ends.count == 1 and float(ends.weights[0]) == 1.0
    np.testing.assert_array_equal(np.asarray(ends.positions), np.zeros((1, WIDE), np.float32))
    paths = none.drawn(jax.random.key(0), 5)
    np.testing.assert_array_equal(np.asarray(paths), np.zeros((5, WIDE), np.float32))


def test_a_level_is_opened_after_the_others(point: Cascade) -> None:
    more = point.opened(Level.drawn(jax.random.key(9), 5, point.of_logits, point.of_moves))
    assert point.depth == 3 and more.depth == 4 and more.levels[3].count == 5
    assert all(here is there for here, there in zip(point.levels, more.levels, strict=False))
    assert more.endpoints.count == 24 * 5
    assert [scale(level) for level in (0, 1, 2)] == [1.0, 0.5, 0.25]


def test_what_a_level_makes_of_a_state(point: Cascade) -> None:
    states = jax.random.normal(jax.random.key(4), (6, WIDE), jnp.float32)
    for level, count in enumerate(ATOMS):
        logs, after = point.read(level, states)
        assert logs.shape == (6, count) and after.shape == (6, count, WIDE)
        for place in range(6):
            taken, moved = made(point, level, double(states[place]))
            np.testing.assert_allclose(logs[place], taken, atol=1e-5)
            np.testing.assert_allclose(after[place], moved, atol=1e-5)
    several = point.read(1, states.reshape(2, 3, WIDE))
    assert several[0].shape == (2, 3, 2) and several[1].shape == (2, 3, 2, WIDE)


def test_the_endpoints_are_those_of_every_path(point: Cascade) -> None:
    ends = point.endpoints
    places, logs = written(point)
    assert ends.count == 24 and ends.positions.dtype == jnp.float32
    np.testing.assert_allclose(ends.positions, places, atol=1e-5)
    np.testing.assert_allclose(ends.log_weights, logs, atol=1e-5)
    np.testing.assert_allclose(float(jnp.sum(ends.weights)), 1.0, rtol=1e-5)
    # the weights of a level differ from state to state: no path weighs as a product of
    # weights of its atoms alone
    second = point.read(1, point.read(0, zeros(1, WIDE))[1][0])[0]
    assert float(jnp.max(jnp.abs(second - second[0]))) > 0.05


def test_the_level_0_reads_the_origin_alone() -> None:
    basis, field = Basis.of(LENGTH, WIDE, 2), Basis.of(LENGTH, WIDE, 2, 1)
    even = Level.drawn(jax.random.key(2), 5, field, basis)
    masses = jax.random.normal(jax.random.key(3), (5,), jnp.float32)
    level = Level(even.logits, even.moves, masses)
    ends = Cascade.none(field, basis).opened(level).endpoints
    np.testing.assert_allclose(ends.positions, level.moves[:, 0, :], rtol=1e-6)
    first = double(masses)
    np.testing.assert_allclose(ends.log_weights, first - logsumexp(first), atol=1e-5)
    # the field of its logit and the coefficients of its other features are read by nothing
    other = Level(level.logits + 3.0, level.moves.at[:, 1:, :].add(-2.0), masses)
    again = Cascade.none(field, basis).opened(other).endpoints
    np.testing.assert_allclose(again.positions, ends.positions, rtol=1e-6)
    np.testing.assert_allclose(again.log_weights, ends.log_weights, atol=1e-6)


def test_one_order_under_a_long_length_is_a_cascade_of_shifts() -> None:
    """Where the envelope is 1 a field of one order is a constant: the endpoint of a path
    is ``Σ_i 2⁻ⁱ b_{j_i}``, and its weight the product of the weights of its atoms."""
    point = of_levels(Basis.of(1e4, WIDE, 1), seed=3)
    places: list[Doubles] = []
    logs: list[float] = []
    for path in itertools.product(*(range(count) for count in ATOMS)):
        steps = [0.5**i * double(point.levels[i].moves)[j, 0] for i, j in enumerate(path)]
        fields = [double(level.masses) for level in point.levels]
        places.append(np.sum(steps, axis=0))
        logs.append(sum(float(f[j] - logsumexp(f)) for f, j in zip(fields, path, strict=True)))
    ends = point.endpoints
    np.testing.assert_allclose(ends.positions, np.stack(places), atol=1e-5)
    np.testing.assert_allclose(ends.log_weights, np.asarray(logs), atol=1e-5)


def test_paths_are_drawn_as_the_endpoints_weigh(point: Cascade) -> None:
    count = 40000
    paths = point.drawn(jax.random.key(6), count)
    assert paths.shape == (count, WIDE) and paths.dtype == jnp.float32
    ends = point.endpoints
    apart = jnp.sum((paths[:, None, :] - ends.positions[None, :, :]) ** 2, axis=-1)
    assert float(jnp.max(jnp.min(apart, axis=1))) < 1e-8
    nearest = np.asarray(jnp.argmin(apart, axis=1))
    shares = np.bincount(nearest, minlength=ends.count) / count
    weights = double(ends.weights)
    assert np.all(np.abs(shares - weights) < 5.0 * np.sqrt(weights / count) + 1e-4)
    again = point.drawn(jax.random.key(6), count)
    np.testing.assert_array_equal(np.asarray(again), np.asarray(paths))


def test_the_way_from_a_cascade_toward_another(point: Cascade) -> None:
    other = of_levels(point.of_moves, seed=7)
    at: Point = point
    assert isinstance(at.toward(other, 0.5), Cascade)
    half = point.toward(other, 0.5)
    assert half.depth == 3 and half.of_moves is point.of_moves
    for here, there, between in zip(point.levels, other.levels, half.levels, strict=True):
        np.testing.assert_allclose(between.moves, 0.5 * (here.moves + there.moves), atol=1e-6)
        np.testing.assert_allclose(between.logits, 0.5 * (here.logits + there.logits), atol=1e-6)
        masses = double(here.log_masses) * 0.5 + double(there.log_masses) * 0.5
        np.testing.assert_allclose(between.log_masses, masses - logsumexp(masses), atol=1e-5)
    energy = sum(float(level.energy) for level in point.levels)
    assert float(point.energy) == pytest.approx(energy, rel=1e-6)
    with pytest.raises(ValueError):
        point.toward(Cascade(other.levels[:2], other.of_logits, other.of_moves), 0.5)


def test_a_truth_of_three_levels_is_a_cascade_from_the_prior() -> None:
    basis, sigma = Basis.of(LENGTH, WIDE, 2), 0.02
    deep = Scene.drawn(jax.random.key(1), 3, WIDE, 500, 200, sigma, 3, basis, basis)
    truth, ends = deep.target.levels, deep.target.particles
    assert truth is not None and truth.depth == 3
    assert [level.count for level in truth.levels] == [3, 3, 3] and ends.count == 27
    assert float(deep.target.kernel.variance) == np.float32(sigma**2)
    np.testing.assert_allclose(ends.positions, truth.endpoints.positions, rtol=1e-6)
    np.testing.assert_allclose(float(jnp.sum(ends.weights)), 1.0, rtol=1e-5)
    assert deep.data.shape == (500, WIDE) and deep.held.shape == (200, WIDE)
    # every datum is σ √D from an endpoint, give or take: |y − e|² / σ² is a χ² of 3
    apart = jnp.sum((deep.data[:, None, :] - ends.positions[None, :, :]) ** 2, axis=-1)
    nearest = jnp.min(apart, axis=1) / sigma**2
    assert 2.5 < float(jnp.mean(nearest)) < 3.5 and float(jnp.max(nearest)) < 30.0
    again = Scene.drawn(jax.random.key(1), 3, WIDE, 500, 200, sigma, 3, basis, basis)
    np.testing.assert_array_equal(np.asarray(again.data), np.asarray(deep.data))


def test_a_truth_on_no_features_is_of_one_level() -> None:
    flat = Scene.drawn(jax.random.key(3), 5, 4, 400, 300, 0.3)
    assert flat.target.levels is None and flat.target.particles.count == 5
    with pytest.raises(ValueError):
        Scene.drawn(jax.random.key(3), 5, 4, 400, 300, 0.3, 3)
