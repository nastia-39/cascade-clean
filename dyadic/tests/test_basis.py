"""The features of a field (``dyadic.model.basis``): which they are, what they sum to, and
their slopes."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from jaxtyping import Array, Float

from dyadic.model.basis import Basis
from dyadic.numbers import zeros


def drawn(seed: int, *shape: int) -> Float[Array, ...]:
    """States of the shape ``shape``, every coordinate ``N(0, 1)``."""
    return jax.random.normal(jax.random.key(seed), shape, jnp.float32)


def double(values: Float[Array, ...]) -> npt.NDArray[np.float64]:
    """``values`` in double precision."""
    return np.asarray(values, np.float64)


def differentiated(basis: Basis, states: Float[Array, "S D"]) -> Float[Array, "S F D"]:
    """The slopes of the features of ``basis`` at ``states``, by autodiff."""
    of_one = jax.jacfwd(basis.features)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return jax.vmap(of_one)(states)  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]


def test_how_many_features() -> None:
    assert [Basis.of(1.0, 3, orders).count for orders in (1, 2, 3, 4)] == [1, 4, 10, 20]
    assert [Basis.of(1.0, 15, orders).count for orders in (1, 2, 3)] == [1, 16, 136]
    features = Basis.of(1.0, 3, 4).features(drawn(0, 6, 3))
    assert features.shape == (6, 20) and features.dtype == jnp.float32


def test_two_orders_are_affine_under_the_envelope() -> None:
    states = drawn(1, 7, 4)
    x = double(states)
    envelope = np.exp(-(x**2).sum(-1, keepdims=True) / (2.0 * 2.0**2))
    written = envelope * np.concatenate([np.ones((7, 1)), x / 2.0], axis=1)
    np.testing.assert_allclose(Basis.of(2.0, 4, 2).features(states), written, rtol=1e-5)
    np.testing.assert_allclose(Basis.of(2.0, 4, 1).features(states), envelope, rtol=1e-5)


def test_the_third_order_is_the_products_of_two_coordinates() -> None:
    states = drawn(2, 5, 2)
    x = double(states)
    envelope = np.exp(-(x**2).sum(-1) / 2.0)
    a, b, root = x[:, 0], x[:, 1], math.sqrt(2.0)
    powers = np.stack([np.ones(5), a, b, a * a / root, a * b, b * b / root], axis=1)
    written = envelope[:, None] * powers
    np.testing.assert_allclose(Basis.of(1.0, 2, 3).features(states), written, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("orders", [1, 2, 3, 4, 5])
def test_the_features_of_two_states_sum_to_the_series_of_the_kernel(orders: int) -> None:
    """``Σ_α φ_α(x) φ_α(y) = e(x) e(y) Σ_{k < orders} (x·y / λ²)^k / k!``."""
    length = 1.5
    basis = Basis.of(length, 3, orders)
    here, there = drawn(3, 9, 3), drawn(4, 9, 3)
    summed = double(basis.features(here)) @ double(basis.features(there)).T
    x, y = double(here), double(there)
    inner = x @ y.T / length**2
    series = np.sum([inner**degree / math.factorial(degree) for degree in range(orders)], axis=0)
    both = np.exp(-((x**2).sum(-1)[:, None] + (y**2).sum(-1)[None, :]) / (2.0 * length**2))
    np.testing.assert_allclose(summed, both * series, rtol=2e-5, atol=1e-6)


def test_many_orders_are_the_field_of_the_paper() -> None:
    """With every degree the sum is ``exp(−|x − y|² / 2λ²)`` (Definition 2): 14 orders are
    that to rounding, for states within the length of the origin."""
    basis = Basis.of(1.0, 3, 14)
    here, there = 0.5 * drawn(5, 8, 3), 0.5 * drawn(6, 8, 3)
    summed = double(basis.features(here)) @ double(basis.features(there)).T
    x, y = double(here), double(there)
    apart = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    np.testing.assert_allclose(summed, np.exp(-apart / 2.0), atol=1e-5)


def test_what_of_the_field_a_cut_keeps() -> None:
    """``|φ(x)|²`` is the first terms of a Poisson law of the mean ``|x|² / λ²``: two orders
    keep 0.955 of the field at a state of ``|x|² / λ² = 1/3``."""
    dimension = 12
    basis = Basis.of(math.sqrt(dimension), dimension, 2)
    state = zeros(dimension) + math.sqrt(1.0 / 3.0)
    kept = float(jnp.sum(basis.features(state) ** 2))
    assert abs(kept - math.exp(-1.0 / 3.0) * (1.0 + 1.0 / 3.0)) < 1e-5
    assert abs(kept - 0.9554) < 1e-4


def test_the_first_features_are_those_of_fewer_orders() -> None:
    states = drawn(7, 6, 4)
    more, fewer = Basis.of(1.3, 4, 3), Basis.of(1.3, 4, 2)
    first = more.features(states)[:, : fewer.count]
    np.testing.assert_allclose(first, fewer.features(states), rtol=1e-6)


@pytest.mark.parametrize("orders", [1, 2, 3, 4])
def test_the_slopes_are_those_of_the_features(orders: int) -> None:
    basis = Basis.of(1.2, 3, orders)
    states = drawn(8, 10, 3)
    slopes = basis.slopes(states)
    assert slopes.shape == (10, basis.count, 3) and slopes.dtype == jnp.float32
    np.testing.assert_allclose(slopes, differentiated(basis, states), rtol=1e-5, atol=1e-6)


def test_states_of_any_shape() -> None:
    basis = Basis.of(0.8, 3, 3)
    states = drawn(9, 2, 5, 3)
    flat = states.reshape(10, 3)
    features, slopes = basis.features(states), basis.slopes(states)
    assert features.shape == (2, 5, 10) and slopes.shape == (2, 5, 10, 3)
    np.testing.assert_allclose(features.reshape(10, 10), basis.features(flat), rtol=1e-6)
    np.testing.assert_allclose(slopes.reshape(10, 10, 3), basis.slopes(flat), rtol=1e-6)
    assert basis.features(states[0, 0]).shape == (10,)
    assert basis.slopes(states[0, 0]).shape == (10, 3)
