"""The Gaussian law of a datum: ``y = x_L + √t ξ``, ``ξ ~ N(0, I_d)`` (CLAUDE.md §1).

Its amount is the precision ``1 / t``, and the temperature is the variance of the kernel
``k_t``.  The process of ``cascade.laws.observation`` is a Brownian motion with the drift ``x``; the
datum here is that process over its time, ``Y_a / a``, so that it is the endpoint with noise at
every temperature, and a datum of the variance ``σ²`` is made into one of the variance ``t`` by
adding noise of the variance ``t − σ²``: the heat flow.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.jx import Scalar
from cascade.base.riemannian import Derivatives
from cascade.laws.data import RealData
from cascade.laws.observation import Observation

__all__ = ["Gaussian"]


class Gaussian(Observation[RealData]):
    """``y ~ N(x, t I)``: the density ``k_t(y − x)``."""

    def observed(self, values: Array) -> RealData:
        return RealData(values)

    def log_density(self, datum: Array, endpoint: Array) -> Array:
        """``−|y − x|² / 2t − (d/2) log 2πt``."""
        gaps = datum - endpoint
        constant = 0.5 * gaps.shape[-1] * jnp.log(2.0 * jnp.pi * self.temperature)
        return -jnp.sum(gaps * gaps, axis=-1) / (2.0 * self.temperature) - constant

    def derivatives(self, datum: Array, endpoint: Array) -> Derivatives:
        """``(y − x) / t`` and ``−1 / t``."""
        first = (datum - endpoint) / self.temperature
        return Derivatives(first, jx.zeros(first.shape, first.dtype) - 1.0 / self.temperature)

    def constant(self, dimension: int) -> float:
        """``−(d/2) log 2πt``."""
        return -0.5 * dimension * math.log(2.0 * math.pi * float(self.temperature))

    def around(self, datum: Array, state: Array, spread: Array) -> Array:
        """``−|y − x|² / 2(t + ρ) − (d/2) log(t + ρ)``: the endpoint spread about a state is
        a Gaussian of the variance ``t + ρ``, with no approximation."""
        around = self.temperature + spread
        apart = jnp.sum((datum - state) ** 2, axis=-1)
        return -0.5 * apart / around - 0.5 * state.shape[-1] * jnp.log(around)

    def drawn(self, key: PRNGKeyArray, data: Array) -> Array:
        """A standard normal draw for every coordinate."""
        return jx.normal(key, data.shape, data.dtype)

    def judged(self, temperature: float | Scalar) -> float | Scalar:
        """``temperature``: the kernel ``k_t`` on the data as they are, whose ``−log p`` is
        least where ``t`` is the noise the data have."""
        return temperature

    def noised(self, data: Array, draw: Array, cold: float | Scalar) -> Array:
        """``data + √(t − σ²) · draw``, ``σ² = cold``."""
        return data + jnp.sqrt(jnp.maximum(self.temperature - cold, 0.0)) * draw

    def sample(self, key: PRNGKeyArray, endpoint: Array) -> Array:
        """``x + √t ξ``."""
        noise = jx.normal(key, endpoint.shape, endpoint.dtype)
        return endpoint + jnp.sqrt(self.temperature) * noise

    def wide(self, data: Array) -> Scalar:
        """The largest eigenvalue of the covariance of the data."""
        return self.spread(data)
