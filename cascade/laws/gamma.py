"""The Gamma law of a positive datum (``cascade.laws.observation``): ``y ~ Gamma(a, e^x)``, of
the shape ``a = 1 / t`` and the scale ``e^x``, so that the mean is ``a e^x``.

**The data at a temperature.**  A datum of the shape ``A`` is made into one of the shape
``a = A / τ`` by taking a share of it, drawn from a Beta of the shapes ``a`` and ``A − a``,
which does not involve the endpoint.  The share is the quantile of that Beta at one uniform
draw per datum, found by halving in its logarithm: it grows as the temperature falls.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.jx import Scalar
from cascade.base.riemannian import Derivatives
from cascade.laws.data import PositiveData
from cascade.laws.observation import Observation

__all__ = ["Gamma"]

HALVINGS = 48  # of the logarithm of a share: more than a float32 number tells apart


class Gamma(Observation[PositiveData]):
    """``y ~ Gamma(a, e^x)``: the density ``y^{a−1} e^{−y e^{−x}} e^{−a x} / Γ(a)``."""

    def observed(self, values: Array) -> PositiveData:
        return PositiveData(values)

    def log_density(self, datum: Array, endpoint: Array) -> Array:
        """``Σ_i [ (a − 1) log y − y e^{−x} − a x − log Γ(a) ]``, a datum of 0 taken as the
        least positive number."""
        shape = self.amount + jx.zeros(datum.shape, datum.dtype)
        least = jnp.maximum(datum, jx.tiny(datum.dtype))
        logged = (
            (shape - 1.0) * jnp.log(least)
            - datum * jnp.exp(-endpoint)
            - shape * endpoint
            - jx.log_gamma(shape)
        )
        return jnp.sum(logged, axis=-1)

    def derivatives(self, datum: Array, endpoint: Array) -> Derivatives:
        """``y e^{−x} − a`` and ``−y e^{−x}``."""
        over = datum * jnp.exp(-endpoint)
        return Derivatives(over - self.amount, -over)

    def drawn(self, key: PRNGKeyArray, data: Array) -> Array:
        """A uniform draw for every coordinate."""
        return jx.uniform(key, data.shape, data.dtype)

    def noised(self, data: Array, draw: Array, cold: float | Scalar) -> Array:
        """``data`` times the quantile at ``draw`` of a Beta of the shapes ``a`` and
        ``A − a``, ``A = 1 / cold`` (the top of this file)."""
        whole = 1.0 / cold
        own = jnp.minimum(self.amount, whole) + jx.zeros(data.shape, data.dtype)
        rest = jnp.maximum(whole - own, jx.epsilon(data.dtype) * whole)
        least = jnp.log(jx.tiny(data.dtype)) + jx.zeros(data.shape, data.dtype)

        def halved(bounds: tuple[Array, Array], _: Array) -> tuple[tuple[Array, Array], None]:
            low, high = bounds
            middle = 0.5 * (low + high)
            under = jx.beta_below(own, rest, jnp.exp(middle)) < draw
            return (jnp.where(under, middle, low), jnp.where(under, high, middle)), None

        begun = (least, jx.zeros(data.shape, data.dtype))
        low, high = jx.scan(halved, begun, jx.arange(HALVINGS))[0]
        return data * jnp.exp(0.5 * (low + high))

    def sample(self, key: PRNGKeyArray, endpoint: Array) -> Array:
        shape = self.amount + jx.zeros(endpoint.shape, endpoint.dtype)
        return jx.gamma(key, shape) * jnp.exp(endpoint)

    def wide(self, data: Array) -> Scalar:
        """How ``log y`` is spread: ``t`` times what a datum says of ``x``, which is ``a``."""
        return self.spread(jnp.log(jnp.maximum(data, jx.tiny(data.dtype))))
