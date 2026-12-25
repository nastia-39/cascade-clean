"""How a particle explains a datum: the Gaussian kernel ``k_t(y − x) = N(y; x, t I)``.

**In excess of the entropy.**  ``log k_t`` of a datum at its own particle is about
``−(D/2)(1 + log 2πt)``, minus the entropy ``H`` of the kernel: a number of the size of ``D``
that says nothing of the fit, and that a float32 holds to ``6·10⁻⁸`` of itself, which at
``D = 1000`` is as much as a fit gains in its last hundred steps.  So what is computed is

    log k_t(y − x) + H = D/2 − |y − x|² / 2t,

nothing on average for a datum drawn about ``x``; and a log-density summed over particles is
held in the same way, ``log q(y) + H``.  ``H`` is added back in double precision where a
number is to be read (``entropy``).
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from dyadic.numbers import real

__all__ = ["Gaussian", "squared_distances"]


def squared_distances(
    batch: Float[Array, "B D"], positions: Float[Array, "Q D"]
) -> Float[Array, "B Q"]:
    """``|y_n − x_j|²`` for every datum of ``batch`` and every one of ``positions``, by one
    product of matrices: ``|y|² − 2 y·x + |x|²``, right to the rounding of ``|y|² + |x|²``."""
    squares = (
        jnp.sum(batch**2, axis=1)[:, None]
        - 2.0 * (batch @ positions.T)
        + jnp.sum(positions**2, axis=1)[None, :]
    )
    return jnp.maximum(squares, 0.0)


class Gaussian(eqx.Module):
    """``y ~ N(x, t I)``."""

    variance: Float[Array, ""]
    """``t``."""

    @classmethod
    def of(cls, variance: float) -> Gaussian:
        """The kernel of the variance ``variance``."""
        return cls(real(variance))

    def excess(
        self, batch: Float[Array, "B D"], positions: Float[Array, "Q D"]
    ) -> Float[Array, "B Q"]:
        """``log k_t(y_n − x_j) + H``: ``D/2 − |y_n − x_j|² / 2t`` (the top of this file)."""
        return 0.5 * batch.shape[1] - squared_distances(batch, positions) / (2.0 * self.variance)

    def entropy(self, dimension: int) -> float:
        """``H = (D/2)(1 + log 2πt)``, in double precision.  For numbers that are read, not
        for compiled code."""
        return 0.5 * dimension * (1.0 + math.log(2.0 * math.pi * float(self.variance)))

    def drawn(self, key: PRNGKeyArray, centres: Float[Array, "N D"]) -> Float[Array, "N D"]:
        """A datum about each of ``centres``: ``x + √t ξ``."""
        noise = jax.random.normal(key, centres.shape, centres.dtype)
        return centres + jnp.sqrt(self.variance) * noise
