"""How an endpoint is seen (CLAUDE.md §1): the law of a datum given the endpoint ``x_L``.

``Gaussian`` is the page's ``y = x_L + σ ξ``, ``ξ ~ N(0, I_d)``.  The temperature of §2.4 is
the same law at another variance: ``Gaussian(t)`` with ``t ≥ σ²``.
"""

from __future__ import annotations

import math
from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from . import jx
from .geometry import Cotangent, Point
from .jx import Scalar
from .metric import Flat, Metric, differential

__all__ = ["Gaussian", "Observation"]


class Observation[Y](eqx.Module):
    """The law of a datum of type ``Y`` given the endpoint of a path."""

    @abstractmethod
    def log_density(self, datum: Y, endpoint: Point[Array]) -> Scalar:
        """``log p(y | x_L)``."""
        ...

    @abstractmethod
    def sample(self, key: PRNGKeyArray, endpoint: Point[Array]) -> Y:
        """One datum drawn given the endpoint."""
        ...

    def score(self, datum: Y, endpoint: Point[Array]) -> Cotangent[Array]:
        """``∂_x log p(y | x)``: what a datum says about the endpoint it is seen from, as a
        covector there.  By autodiff unless it is written out."""

        def along(coordinates: Array) -> Scalar:
            return self.log_density(datum, Point(coordinates))

        return differential(along, endpoint)[1]

    @abstractmethod
    def information(self) -> Metric[Array]:
        """The Fisher information a datum carries about the endpoint, as a metric on the
        endpoints: ``g_x(u, v) = E_{y | x}[(∂_x log p · u)(∂_x log p · v)]``."""
        ...


class Gaussian(Observation[Array]):
    """``y = x_L + √t ξ``, ``ξ ~ N(0, I_d)``: the density ``k_t(y − x_L)`` of §1."""

    variance: float | Scalar
    """``t``: ``σ²`` for the data, larger while the fit is annealed (§2.4)."""

    def log_density(self, datum: Array, endpoint: Point[Array]) -> Scalar:
        residual = datum - endpoint.value
        dimension = residual.shape[-1]
        constant = 0.5 * dimension * jnp.log(2.0 * math.pi * self.variance)
        return -jnp.sum(residual * residual) / (2.0 * self.variance) - constant

    def sample(self, key: PRNGKeyArray, endpoint: Point[Array]) -> Array:
        noise = jx.normal(key, endpoint.value.shape, endpoint.value.dtype)
        return endpoint.value + jnp.sqrt(self.variance) * noise

    def score(self, datum: Array, endpoint: Point[Array]) -> Cotangent[Array]:
        """``(y − x) / t``."""
        return Cotangent((datum - endpoint.value) / self.variance)

    def information(self) -> Metric[Array]:
        """``(1/t) ⟨u, v⟩``, the same at every endpoint."""
        return (1.0 / self.variance) * Flat[Array]()
