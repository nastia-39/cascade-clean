"""The features of a field: the first of

    φ_α(x) = exp(−|x|² / 2λ²) x^α / (λ^|α| √α!),        α ∈ N_0^D,

in the order of their degree ``|α|`` (Definition 5 of the paper).  A field is a sum of them,
``f(x) = Σ_α a_α φ_α(x)``, and its coefficients ``a_α`` are what a fit moves
(``dyadic.model.level``).

**Why these.**  The features of one degree have, at two states,

    Σ_{|α| = k} φ_α(x) φ_α(y) = e(x) e(y) (x·y / λ²)^k / k!,        e(x) = exp(−|x|² / 2λ²),

and over every degree that is ``exp(−|x − y|² / 2λ²)``: with every coefficient ``N(0, 1)`` the
field is the Gaussian field of that covariance (Definition 2), of the variance 1 at every
state.

**Cut at a few orders.**  The degrees ``0 … orders − 1`` are kept:

    1    e(x)                         a field is a constant under the envelope ``e``
    2    e(x) (1, x/λ)                an affine function under it
    3    and e(x) x_a x_b / λ² …      a quadratic one

Of the variance 1 of the field at a state ``x`` the cut keeps

    |φ(x)|² = Σ_{k < orders} e^{−μ} μ^k / k!,        μ = |x|² / λ²,

the first ``orders`` terms of a Poisson law of the mean ``μ``: nearly all of it where
``|x|² / λ²`` is well below ``orders``, and little far beyond.  ``orders`` is chosen, not
derived.  The features of fewer orders are the first of those of more.

**Without the first.**  The field of all the features is, at the origin, the coefficient of
the feature of the degree 0 and nothing else; the features of the degrees 1 and above
(``least = 1``) are that field held at nothing at the origin, of the covariance
``exp(−|x − y|² / 2λ²) − e(x) e(y)``, and of the variance ``|φ(x)|² − e^{−μ}`` at a state.

**The slopes.**  With ``u = x/λ`` and ``m_α(u) = u^α / √α!``,

    ∂φ_α/∂x_c = (e(x)/λ) (∂m_α/∂u_c − u_c m_α(u)),

the second term the slope of the envelope.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections import Counter
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jaxtyping import Array, Float

from dyadic.numbers import real, zeros

__all__ = ["Basis"]


class Monomials(NamedTuple):
    """The monomials ``u^α / √α!`` of one degree ``k``, ``Q`` of them."""

    factors: npt.NDArray[np.int32]
    """``(Q, k)``: the variables a monomial is the product of, one for every factor, in
    order: ``x_0² x_2`` is ``(0, 0, 2)``."""
    weights: npt.NDArray[np.float32]
    """``(Q,)``: ``1 / √α!``."""


@functools.cache
def monomials(dimension: int, degree: int) -> Monomials:
    """The monomials of the degree ``degree`` in ``dimension`` variables, in the order of
    their factors: of the degree 0 the one of no factor, of the degree 1 the variables."""
    every = list(itertools.combinations_with_replacement(range(dimension), degree))
    weights = [
        1.0 / math.sqrt(math.prod(math.factorial(times) for times in Counter(one).values()))
        for one in every
    ]
    factors = np.asarray(every, np.int32).reshape(len(every), degree)
    return Monomials(factors, np.asarray(weights, np.float32))


def envelope(scaled: Float[Array, "*S D"]) -> Float[Array, "*S 1"]:
    """``e = exp(−|u|² / 2)`` at ``u = scaled``, the states over ``λ``."""
    return jnp.exp(-0.5 * jnp.sum(scaled**2, axis=-1, keepdims=True))


class Basis(eqx.Module):
    """The features of the top of this file."""

    length: Float[Array, ""]
    """``λ``."""
    dimension: int = eqx.field(static=True)
    """``D``.  Not a number a fit moves, nor one a compiled loop carries."""
    orders: int = eqx.field(static=True)
    """The degrees kept are below it: 1 for a constant, 2 for an affine function, 3 for a
    quadratic one."""
    least: int = eqx.field(static=True, default=0)
    """The lowest degree kept: 0, or 1 for a field that is nothing at the origin."""

    @classmethod
    def of(cls, length: float, dimension: int, orders: int, least: int = 0) -> Basis:
        """The features of the length ``length`` in ``dimension`` dimensions, of the degrees
        from ``least`` to below ``orders``."""
        return cls(real(length), dimension, orders, least)

    @property
    def degrees(self) -> range:
        """The degrees kept."""
        return range(self.least, self.orders)

    @property
    def tables(self) -> tuple[Monomials, ...]:
        """The monomials of every degree kept, the degree 0 first."""
        return tuple(monomials(self.dimension, degree) for degree in self.degrees)

    @property
    def count(self) -> int:
        """``F``: the features, as many as the monomials of the degrees kept."""
        return sum(math.comb(self.dimension + degree - 1, degree) for degree in self.degrees)

    def powers(self, scaled: Float[Array, "*S D"]) -> Float[Array, "*S F"]:
        """``m_α(u) = u^α / √α!`` of every feature at ``u = scaled``."""
        terms = [
            jnp.prod(scaled[..., table.factors], axis=-1) * table.weights for table in self.tables
        ]
        if not terms:
            return zeros(*scaled.shape[:-1], 0)
        return jnp.concatenate(terms, axis=-1)

    def rates(self, scaled: Float[Array, "*S D"]) -> Float[Array, "*S F D"]:
        """``∂m_α/∂u_c`` of every feature at ``u = scaled``: for every factor of the
        monomial, the product of the others, put at the variable of that factor."""
        terms: list[Float[Array, "*S Q D"]] = []
        for table in self.tables:
            degree = table.factors.shape[1]
            taken = scaled[..., table.factors]
            alone = np.eye(degree, dtype=np.bool_)
            others = jnp.prod(jnp.where(alone, 1.0, taken[..., None, :]), axis=-1)
            variable = table.factors[:, :, None] == np.arange(self.dimension, dtype=np.int32)
            put = jnp.sum(others[..., None] * variable.astype(np.float32), axis=-2)
            terms.append(put * table.weights[:, None])
        if not terms:
            return zeros(*scaled.shape[:-1], 0, self.dimension)
        return jnp.concatenate(terms, axis=-2)

    def features(self, states: Float[Array, "*S D"]) -> Float[Array, "*S F"]:
        """``φ_α(x)`` of every feature at every one of ``states``."""
        scaled = states / self.length
        return envelope(scaled) * self.powers(scaled)

    def slopes(self, states: Float[Array, "*S D"]) -> Float[Array, "*S F D"]:
        """``∂φ_α/∂x_c`` of every feature at every one of ``states`` (the top of this
        file)."""
        scaled = states / self.length
        inner = self.rates(scaled) - self.powers(scaled)[..., None] * scaled[..., None, :]
        return envelope(scaled)[..., None] * inner / self.length
