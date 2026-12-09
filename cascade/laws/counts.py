"""The laws of a count (``cascade.laws.observation``): ``Poisson``, ``NegativeBinomial`` and
``Binomial``, each at the amount ``a = 1 / t``.

    Poisson             y ~ Poisson(a e^x)                      a: the exposure
    NegativeBinomial    y ~ NB(size a, odds e^x)                a: the size; the mean is a e^x
    Binomial            y ~ Binomial(⌊a⌋ trials, σ(x))          a: the trials

**The data at a temperature** (``Counts.noised``).  A count of the cold law, of the amount
``A``, is made into one of the amount ``a = A / τ`` by keeping some of its events: each with
the chance ``1/τ`` for a Poisson count (a binomial), as many as a Pólya urn gives for a
negative binomial (a beta-binomial), and those that fall in ``⌊a⌋`` of the ``A`` trials for a
binomial (a hypergeometric).  None of the three involves the endpoint.  The count kept is the
quantile of that law at one uniform draw per count: it grows as the temperature falls, and at
the cold temperature it is the count itself.

A binomial is divided into whole trials only: its amounts are ``0, 1, …, A``, and a single
trial (a Bernoulli datum) cannot be annealed this way at all.

The quantile is read from the table of the law over ``0, …, max y``, ``(N, d, max y + 1)``
numbers: the counts are to be small enough for it.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.jx import Scalar
from cascade.base.riemannian import Derivatives
from cascade.laws.data import CountData
from cascade.laws.observation import Observation

__all__ = ["Binomial", "Counts", "NegativeBinomial", "Poisson"]


class Counts(Observation[CountData]):
    """The law of a count, held as a floating-point number, in every coordinate."""

    max_count: int = eqx.field(static=True)
    """The largest count among the data.  ``noised`` lists the counts that may be kept of a
    datum, ``0, …, max_count``, and in compiled code how many there are must be known before
    the data are: it is given here, once, and is no number of the arithmetic."""

    def holding(self, values: Array) -> Self:
        """This law with ``max_count`` the largest of ``values``."""
        return replace(self, max_count=int(jnp.max(values)))

    def observed(self, values: Array) -> CountData:
        """``values`` as counts.  Raises ``ValueError`` where one is above ``max_count``:
        ``noised`` would then keep too few of it, and say nothing."""
        largest = int(jnp.max(values))
        if largest > self.max_count:
            raise ValueError(f"a count of {largest} is above max_count = {self.max_count}")
        return CountData(values)

    @abstractmethod
    def log_kept(self, kept: Array, counts: Array, cold: float | Scalar) -> Array:
        """``log P(Y_a = kept | Y_A = counts)``, ``A = 1 / cold`` the amount of the data and
        ``a`` that of this law; ``−inf`` where no such count can be kept."""
        ...

    def chosen(self, kept: Array, counts: Array) -> Array:
        """``log C(counts, kept)``, with 0 where ``kept`` is above ``counts``."""
        within = jnp.minimum(kept, counts)
        return (
            jx.log_factorial(counts) - jx.log_factorial(within) - jx.log_factorial(counts - within)
        )

    def drawn(self, key: PRNGKeyArray, data: Array) -> Array:
        """A uniform draw for every count."""
        return jx.uniform(key, data.shape, data.dtype)

    def noised(self, data: Array, draw: Array, cold: float | Scalar) -> Array:
        """The quantile at ``draw`` of the count kept of every count of ``data`` (the top of
        this file)."""
        kept = jx.arange(self.max_count + 1).astype(data.dtype)
        below = jnp.cumsum(jnp.exp(self.log_kept(kept, data[..., None], cold)), axis=-1)
        held = jnp.sum(below < draw[..., None], axis=-1).astype(data.dtype)
        return jnp.minimum(held, data)


class Poisson(Counts):
    """``y ~ Poisson(a e^x)``."""

    def log_density(self, datum: Array, endpoint: Array) -> Array:
        """``Σ_i [ y (x + log a) − a e^x − log y! ]``."""
        rate = self.amount * jnp.exp(endpoint)
        logged = datum * endpoint + jx.xlogy(datum, self.amount) - rate - jx.log_factorial(datum)
        return jnp.sum(logged, axis=-1)

    def derivatives(self, datum: Array, endpoint: Array) -> Derivatives:
        """``y − a e^x`` and ``−a e^x``."""
        rate = self.amount * jnp.exp(endpoint)
        return Derivatives(datum - rate, -rate + jx.zeros(datum.shape, datum.dtype))

    def log_kept(self, kept: Array, counts: Array, cold: float | Scalar) -> Array:
        """Each event kept with the chance ``1/τ``: a binomial."""
        share = cold / self.temperature
        logged = (
            self.chosen(kept, counts)
            + jx.xlogy(kept, share)
            + jx.xlog1py(jnp.maximum(counts - kept, 0.0), -share)
        )
        return jnp.where(kept <= counts, logged, -jnp.inf)

    def sample(self, key: PRNGKeyArray, endpoint: Array) -> Array:
        return jx.poisson(key, self.amount * jnp.exp(endpoint))

    def wide(self, data: Array) -> Scalar:
        """``t`` times what a count says of ``x``, ``a e^x``, about the mean count, times
        how ``log((y + ½) / a)`` is spread."""
        return self.temperature * jnp.mean(data) * self.spread(jnp.log(data + 0.5))


class NegativeBinomial(Counts):
    """``y ~ NB(a, q)``, ``P(y) ∝ Γ(y + a) / y! · q^y (1 − q)^a`` with ``q = σ(x)``: the mean
    is ``a e^x``, and the count is a Poisson one of a rate drawn from a Gamma of the shape
    ``a``."""

    def log_density(self, datum: Array, endpoint: Array) -> Array:
        """``Σ_i [ log Γ(y + a) − log Γ(a) − log y! + y log σ(x) + a log σ(−x) ]``."""
        size = self.amount + jx.zeros(datum.shape, datum.dtype)
        logged = (
            jx.log_gamma(datum + size)
            - jx.log_gamma(size)
            - jx.log_factorial(datum)
            + datum * jx.log_sigmoid(endpoint)
            + size * jx.log_sigmoid(-endpoint)
        )
        return jnp.sum(logged, axis=-1)

    def derivatives(self, datum: Array, endpoint: Array) -> Derivatives:
        """``y − (y + a) σ(x)`` and ``−(y + a) σ(x) σ(−x)``."""
        chance, both = jx.sigmoid(endpoint), datum + self.amount
        return Derivatives(datum - both * chance, -both * chance * (1.0 - chance))

    def log_kept(self, kept: Array, counts: Array, cold: float | Scalar) -> Array:
        """A beta-binomial of the shapes ``a`` and ``A − a``."""
        whole = 1.0 / cold
        own = jnp.minimum(self.amount, whole) + jx.zeros(kept.shape, kept.dtype)
        rest = jnp.maximum(whole - own, jx.epsilon(kept.dtype) * whole)
        left = jnp.maximum(counts - kept, 0.0)
        logged = (
            self.chosen(kept, counts)
            + jx.log_beta(kept + own, left + rest)
            - jx.log_beta(own, rest)
        )
        return jnp.where(kept <= counts, logged, -jnp.inf)

    def sample(self, key: PRNGKeyArray, endpoint: Array) -> Array:
        of_rate, of_count = jx.split_key(key, 2)
        size = self.amount + jx.zeros(endpoint.shape, endpoint.dtype)
        return jx.poisson(of_count, jx.gamma(of_rate, size) * jnp.exp(endpoint))

    def wide(self, data: Array) -> Scalar:
        """``t`` times what a count says of ``x``, ``a σ(x)``, about ``a ȳ / (ȳ + a)``, times
        how ``log((y + ½) / a)`` is spread."""
        mean = jnp.mean(data)
        return mean / (mean + self.amount) * self.spread(jnp.log(data + 0.5))


class Binomial(Counts):
    """``y ~ Binomial(m, σ(x))`` with ``m = ⌊a⌋`` trials."""

    @property
    def trials(self) -> Scalar:
        """``m = ⌊a⌋``, a number just below a whole one taken for it."""
        return jnp.floor(self.amount + 1e-3)

    def log_density(self, datum: Array, endpoint: Array) -> Array:
        """``Σ_i [ log C(m, y) + y log σ(x) + (m − y) log σ(−x) ]``; ``−inf`` for a count
        above the trials."""
        trials = self.trials + jx.zeros(datum.shape, datum.dtype)
        logged = (
            self.chosen(datum, trials)
            + datum * jx.log_sigmoid(endpoint)
            + jnp.maximum(trials - datum, 0.0) * jx.log_sigmoid(-endpoint)
        )
        return jnp.sum(jnp.where(datum <= trials, logged, -jnp.inf), axis=-1)

    def derivatives(self, datum: Array, endpoint: Array) -> Derivatives:
        """``y − m σ(x)`` and ``−m σ(x) σ(−x)``."""
        chance = jx.sigmoid(endpoint)
        first = datum - self.trials * chance
        return Derivatives(
            first, -self.trials * chance * (1.0 - chance) + jx.zeros(first.shape, first.dtype)
        )

    def log_kept(self, kept: Array, counts: Array, cold: float | Scalar) -> Array:
        """The successes among ``m`` of the ``A`` trials: a hypergeometric."""
        whole = jnp.round(1.0 / cold) + jx.zeros(kept.shape, kept.dtype)
        trials = jnp.minimum(self.trials, whole)
        failed, missed = whole - counts, trials - kept
        logged = (
            self.chosen(kept, counts) + self.chosen(missed, failed) - self.chosen(trials, whole)
        )
        return jnp.where((kept <= counts) & (missed >= 0.0) & (missed <= failed), logged, -jnp.inf)

    def sample(self, key: PRNGKeyArray, endpoint: Array) -> Array:
        trials = self.trials + jx.zeros(endpoint.shape, endpoint.dtype)
        return jx.binomial(key, trials, jx.sigmoid(endpoint))

    def wide(self, data: Array) -> Scalar:
        """``t`` times what a count says of ``x``, ``m σ(x) σ(−x)``, about ``p̄ (1 − p̄)`` a
        trial, times how the logit of ``(y + ½) / (m + 1)`` is spread."""
        trials = self.trials
        chance = jnp.mean(data) / trials
        guess = (data + 0.5) / (trials + 1.0)
        return chance * (1.0 - chance) * self.spread(jnp.log(guess) - jnp.log1p(-guess))
