"""Linear systems of the closed forms.  Numerical only: both solves below are exact in exact
arithmetic, and the choice between them is one of cost and of what float32 can hold."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from . import jx
from .jx import Scalar

__all__ = ["solved_by_eigenvalues", "solved_by_factor", "symmetric"]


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
