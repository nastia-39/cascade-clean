"""Linear systems of the closed forms.  Numerical only: both solves below are exact in exact
arithmetic, and the choice between them is one of cost and of what float32 can hold."""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
from jax import Array

from . import jx
from .jx import Scalar

__all__ = ["conjugate_solved", "solved_by_eigenvalues", "solved_by_factor", "symmetric"]


def symmetric(matrix: Array) -> Array:
    """``(M + Mᵀ) / 2`` on the last two axes."""
    return 0.5 * (matrix + jnp.swapaxes(matrix, -1, -2))


def solved_by_eigenvalues(matrix: Array, shift: float | Scalar, right: Array) -> Array:
    """``(G + shift · I)⁻¹ b`` for symmetric positive semi-definite ``G`` ``(…, n, n)`` and
    ``b`` ``(…, n, k)``, through the eigen-decomposition of ``G`` with its eigenvalues held at
    zero or above.

    An atom seen on few input states has a ``G`` of low rank, and float32 noise in its null
    space can exceed a small ``shift``, so a Cholesky factor of the sum need not exist; this
    solve always does."""
    values, vectors = jx.eigh(symmetric(matrix))
    coefficients = jnp.swapaxes(vectors, -1, -2) @ right
    return vectors @ (coefficients / (jnp.maximum(values, 0.0) + shift)[..., :, None])


def solved_by_factor(matrix: Array, shift: float | Scalar, right: Array) -> Array:
    """The same through the Cholesky factor of ``G + shift · I``: many times cheaper.  Where
    the factor does not exist the result is not finite."""
    size = matrix.shape[-1]
    factor = jx.cholesky(symmetric(matrix) + shift * jx.eye(size, matrix.dtype))
    return jx.solve_triangular(factor, jx.solve_triangular(factor, right), transposed=True)


def conjugate_solved(
    applied: Callable[[Array], Array], right: Array, tolerance: float | Scalar, most: int | Scalar
) -> tuple[Array, Array, Array]:
    """``G⁻¹ b`` by conjugate gradients, for a symmetric positive definite ``G`` given only as
    the map ``v ↦ G v`` on arrays of the shape of ``b``: ``G`` is never formed.  The iteration
    starts at zero and stops when ``|b − G x| ≤ tolerance · |b|``, or after ``most`` products.
    Returns the solution, the products taken, and the residual it stopped at as a fraction of
    ``|b|``.

    Every iterate lowers ``½ xᵀ G x − bᵀ x``: stopped early, it is still a step downhill of
    that function from zero, by less than the whole step."""
    size = jnp.sqrt(jnp.sum(right * right))

    def unsolved(state: tuple[Array, Array, Array, Array, Array]) -> Array:
        return (jnp.sqrt(state[3]) > tolerance * size) & (state[4] < most)

    def improved(
        state: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        solution, residual, direction, square, products = state
        image = applied(direction)
        length = square / jnp.sum(direction * image)
        shorter = residual - length * image
        smaller = jnp.sum(shorter * shorter)
        turned = shorter + (smaller / square) * direction
        return solution + length * direction, shorter, turned, smaller, products + 1

    start = (jx.zeros(right.shape, right.dtype), right, right, size * size, jx.zeros((), int))
    solution, _, _, square, products = jx.while_loop(unsolved, improved, start)
    return solution, products, jnp.sqrt(square) / jnp.maximum(size, jx.tiny(right.dtype))
