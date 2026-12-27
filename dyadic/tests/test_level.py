"""The atoms of a level as fields (``dyadic.model.level``): their prior, their weights and
their moves at a state."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jaxtyping import Array, Float
from scipy.special import logsumexp

from dyadic.em.step import Point
from dyadic.model.basis import Basis
from dyadic.model.level import Level
from dyadic.numbers import zeros


def drawn(seed: int, *shape: int) -> Float[Array, ...]:
    """An array of the shape ``shape``, every entry ``N(0, 1)``."""
    return jax.random.normal(jax.random.key(seed), shape, jnp.float32)


def double(values: Float[Array, ...]) -> npt.NDArray[np.float64]:
    """``values`` in double precision."""
    return np.asarray(values, np.float64)


def test_a_level_is_drawn_from_its_prior() -> None:
    of_logits, of_moves = Basis.of(2.0, 3, 2), Basis.of(2.0, 3, 3)
    level = Level.drawn(jax.random.key(0), 3000, of_logits, of_moves)
    assert level.logits.shape == (3000, 4) and level.moves.shape == (3000, 10, 3)
    assert level.count == 3000 and level.dimension == 3
    assert level.logits.dtype == jnp.float32 and level.moves.dtype == jnp.float32
    for coefficients in (level.logits, level.moves):
        assert abs(float(jnp.mean(coefficients))) < 0.03
        assert abs(float(jnp.std(coefficients)) - 1.0) < 0.03
    again = Level.drawn(jax.random.key(0), 3000, of_logits, of_moves)
    other = Level.drawn(jax.random.key(1), 3000, of_logits, of_moves)
    np.testing.assert_array_equal(np.asarray(again.moves), np.asarray(level.moves))
    assert not np.array_equal(np.asarray(other.moves), np.asarray(level.moves))


def test_the_weights_of_the_atoms_at_a_state() -> None:
    basis = Basis.of(2.0, 3, 2, 1)
    even = Level.drawn(jax.random.key(2), 6, basis, Basis.of(2.0, 3, 2))
    np.testing.assert_allclose(np.exp(double(even.log_masses)), 1.0 / 6.0, rtol=1e-6)
    level = Level(even.logits, even.moves, drawn(7, 6))
    features = basis.features(drawn(3, 8, 3))
    logs = double(level.log_weights(features))
    masses = double(level.masses)
    fields = masses - logsumexp(masses) + double(features) @ double(level.logits).T
    # at the origin the field is nothing and the weight of an atom is its mass
    origin = double(level.log_weights(basis.features(zeros(1, 3))))
    np.testing.assert_allclose(origin[0], masses - logsumexp(masses), atol=1e-5)
    written = fields - logsumexp(fields, axis=1, keepdims=True)
    assert logs.shape == (8, 6)
    np.testing.assert_allclose(logs, written, atol=1e-5)
    np.testing.assert_allclose(np.exp(logs).sum(1), 1.0, rtol=1e-5)
    # one function added to the logit of every atom changes no weight
    lifted = Level(level.logits + drawn(4, 3), level.moves, level.masses + 2.0)
    np.testing.assert_allclose(lifted.log_weights(features), logs, atol=1e-5)


def test_two_orders_move_a_state_by_an_affine_map_under_the_envelope() -> None:
    """``v_j(x) = e(x) (b + B x/λ)``: ``b`` the coefficients of the first feature, the
    column ``c`` of ``B`` those of the feature ``x_c / λ``."""
    length = 2.0
    basis = Basis.of(length, 3, 2)
    level = Level.drawn(jax.random.key(5), 4, Basis.of(length, 3, 1), basis)
    states = drawn(6, 9, 3)
    x, coefficients = double(states), double(level.moves)
    envelope = np.exp(-(x**2).sum(-1) / (2.0 * length**2))
    shifts, matrices = coefficients[:, 0, :], np.swapaxes(coefficients[:, 1:, :], 1, 2)
    turned = (matrices[None, :, :, :] @ x[:, None, :, None])[..., 0]
    written = envelope[:, None, None] * (shifts[None, :, :] + turned / length)
    moves = level.displacements(basis.features(states))
    assert moves.shape == (9, 4, 3)
    np.testing.assert_allclose(moves, written, rtol=1e-4, atol=1e-5)


def test_one_order_moves_every_state_by_a_shift_under_the_envelope() -> None:
    basis = Basis.of(1.5, 3, 1)
    level = Level.drawn(jax.random.key(11), 4, basis, basis)
    moves = level.displacements(basis.features(drawn(12, 3) * 0.0))
    np.testing.assert_allclose(moves, level.moves[:, 0, :], rtol=1e-6)


def test_a_move_under_the_prior_is_as_large_as_the_field_kept() -> None:
    """``E |v_j(x)|² / D = |ψ(x)|²``: at a state the moves of the atoms are ``N(0, I)`` but
    for the cut of the features."""
    basis = Basis.of(1.5, 3, 4)
    level = Level.drawn(jax.random.key(7), 20000, Basis.of(1.5, 3, 1), basis)
    features = basis.features(drawn(8, 3))
    kept = float(jnp.sum(features**2))
    moves = level.displacements(features)
    assert moves.shape == (20000, 3) and 0.0 < kept < 1.0
    assert abs(float(jnp.mean(moves**2)) - kept) < 0.03 * kept


def test_the_way_from_a_level_toward_another() -> None:
    basis = Basis.of(1.0, 2, 2)
    here = Level.drawn(jax.random.key(9), 5, basis, basis)
    there = Level.drawn(jax.random.key(10), 5, basis, basis)
    point: Point = here
    assert isinstance(point.toward(there, 0.5), Level)
    np.testing.assert_array_equal(np.asarray(here.toward(there, 0.0).moves), np.asarray(here.moves))
    np.testing.assert_allclose(here.toward(there, 1.0).moves, there.moves, rtol=1e-6, atol=1e-7)
    half = here.toward(there, 0.5)
    np.testing.assert_allclose(half.logits, 0.5 * (here.logits + there.logits), atol=1e-6)
    np.testing.assert_allclose(half.moves, 0.5 * (here.moves + there.moves), atol=1e-6)


def test_the_energy_of_a_level() -> None:
    """``½ Σ_j |θ_j|²`` over the atoms that have mass."""
    basis = Basis.of(1.0, 2, 2)
    even = Level.drawn(jax.random.key(13), 5, basis, basis)
    level = Level(even.logits, even.moves, drawn(14, 5))
    squares = (double(level.logits) ** 2).sum(1) + (double(level.moves) ** 2).sum((1, 2))
    np.testing.assert_allclose(level.squares, squares, rtol=1e-5)
    np.testing.assert_allclose(float(level.energy), 0.5 * squares.sum(), rtol=1e-5)
    none = Level(level.logits, level.moves, level.masses.at[2].set(-jnp.inf))
    np.testing.assert_allclose(float(none.energy), 0.5 * np.delete(squares, 2).sum(), rtol=1e-5)
