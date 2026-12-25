"""The numbers of the package: float32 for what is real, int32 for what is counted.

Arrays are made from nothing here and nowhere else: the functions of JAX that make them are
not typed to the end, and a strict checker is told so once.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

__all__ = ["identity", "largest", "product", "real", "reals", "solved", "whole", "zeros"]


def real(value: float) -> Float[Array, ""]:
    """``value`` as a real number of the package."""
    return jnp.asarray(value, jnp.float32)  # pyright: ignore[reportUnknownMemberType]


def reals(*values: float) -> Float[Array, " Q"]:
    """``values`` as real numbers of the package, in a row."""
    return jnp.asarray(values, jnp.float32)  # pyright: ignore[reportUnknownMemberType]


def whole(value: int) -> Int[Array, ""]:
    """``value`` as a count of the package."""
    return jnp.asarray(value, jnp.int32)  # pyright: ignore[reportUnknownMemberType]


def zeros(*shape: int) -> Float[Array, ...]:
    """Real zeros of the shape ``shape``."""
    return jnp.zeros(shape, jnp.float32)  # pyright: ignore[reportUnknownMemberType]


def product(rule: str, *of: Float[Array, ...]) -> Float[Array, ...]:
    """The product of the arrays ``of`` summed by the rule ``rule``, as Einstein's sums are
    written: ``product("kab,jb->jka", A, x)``."""
    return jnp.einsum(rule, *of)  # pyright: ignore[reportUnknownMemberType]


def identity(size: int) -> Float[Array, "D D"]:
    """The identity matrix of ``size`` rows."""
    return jnp.eye(size, dtype=jnp.float32)  # pyright: ignore[reportUnknownMemberType]


def solved(
    matrices: Float[Array, "*Q D D"], sides: Float[Array, "*Q D E"]
) -> Float[Array, "*Q D E"]:
    """``X`` with ``matrices X = sides``, for every matrix of a stack."""
    return jnp.linalg.solve(matrices, sides)  # pyright: ignore[reportUnknownVariableType]


def largest(scores: Float[Array, "B Q"], count: int) -> Int[Array, "B P"]:
    """The places of the ``count`` largest of every row of ``scores``, the largest first."""
    return jax.lax.top_k(scores, count)[1]
