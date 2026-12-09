"""How an endpoint is seen: the law of a datum given the endpoint of its path (``Observation``).

A datum is seen coordinate by coordinate, each through a law that can be divided: the datum is
the value at the time ``a`` of a process ``Y`` with independent increments whose law is tilted
by the coordinate of the endpoint.  ``a`` is the **amount** of the datum (the precision of a
Gaussian, the exposure of a Poisson count, the shape of a Gamma, the trials of a binomial), and

    t = 1 / a

is the **temperature**: the data have the amount of the cold law, and a fit is annealed
through the same family at less of it (CLAUDE.md §2.4).

**The data at a temperature** (``noised``).  Given ``Y_a = y`` the law of the process at an
earlier time ``a' = a / τ`` does not involve the endpoint, so a datum of the cold law can be
made into one of the law at any hotter temperature without knowing the endpoint: for a
Gaussian by adding noise, for a count by keeping each of its events with the chance ``1/τ``.
The law at ``t`` is then the law of the data the walk sees at ``t``, not a kernel put on data
that do not have it.  And since ``E[Y_{a'} | Y_a] = Y_a / τ``, the log-density of the noised
datum is on average the cold one to the power ``1/τ``, up to what does not involve the
endpoint.  One draw per coordinate of a datum (``drawn``) is kept for a whole fit, and the
noised datum is a function of it and the temperature, so the data move with ``t`` and do not
jump.

**What a law gives.**  Its log-density, summed over the coordinates; the first and second
partials of that in every coordinate of the endpoint (``derivatives``), which the metric is
made of (``cascade.dynamics.metric``); the log-density with the endpoint spread about a state
(``around``), which the search of paths weighs a prefix by (``cascade.density.search``); a
datum drawn
(``sample``); and the temperature at which the data say little (``wide``), where a cooling
starts.

``Observation`` is the base; a law is one class: ``Gaussian`` (``cascade.laws.gaussian``),
``Poisson``, ``NegativeBinomial``, ``Binomial`` (``cascade.laws.counts``), ``Gamma``
(``cascade.laws.gamma``).
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import Any, Self

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen
from cascade.base.jx import Scalar
from cascade.base.riemannian import Derivatives
from cascade.laws.data import ObservedData

__all__ = ["Observation"]


class Observation[D: ObservedData = Any](Frozen):
    """The law of a datum ``(…, d)`` given the endpoint, coordinate by coordinate, at a
    temperature (the top of this file)."""

    temperature: float | Scalar
    """``t = 1 / a``, ``a`` the amount of a datum."""

    @property
    def amount(self) -> float | Scalar:
        """``a = 1 / t``."""
        return 1.0 / self.temperature

    def at(self, temperature: float | Scalar) -> Self:
        """The same law at another temperature."""
        return replace(self, temperature=temperature)

    def judged(self, temperature: float | Scalar) -> float | Scalar:
        """The temperature at which a fit made at ``temperature`` is scored on data as they
        are.  That of this law, the law of the data: the law at a hotter ``t`` is one of data
        with less in them, which the data as they are do not have, and its ``−log p`` grows
        as ``t`` falls whatever the fit, so that scores at two ``t`` cannot be compared."""
        return self.temperature

    def holding(self, values: Array) -> Self:
        """This law with room for ``values`` ``(N, d)`` as its data, where a law must know
        of its data what cannot be read off them in compiled code (``Counts.max_count``).
        Itself, for a law that need know nothing."""
        return self

    @abstractmethod
    def observed(self, values: Array) -> D:
        """``values`` ``(N, d)`` as data of the kind this law is a law of."""
        ...

    @abstractmethod
    def log_density(self, datum: Array, endpoint: Array) -> Array:
        """``(…,)``: ``log p_t(y | x)``, summed over the coordinates."""
        ...

    @abstractmethod
    def derivatives(self, datum: Array, endpoint: Array) -> Derivatives:
        """``∂ log p_t(y | x) / ∂x_i`` and ``∂² log p_t(y | x) / ∂x_i²``, each ``(…, d)``."""
        ...

    def constant(self, dimension: int) -> float:
        """What of ``log p_t`` involves neither the datum nor the endpoint, for a datum of
        ``dimension`` coordinates: 0 unless the law says otherwise."""
        return 0.0

    def around(self, datum: Array, state: Array, spread: Array) -> Array:
        """``(…,)``: the log-density of ``datum`` where the endpoint is not ``state`` but
        spread about it, every coordinate with the variance ``spread`` ``(…,)``; up to what is
        the same for every state.  To the second order in the spread, with ``g`` and ``−h``
        the partials of ``derivatives``,

            log p_t(y | x) + Σ_i [ ρ g_i² / 2(1 + ρ h_i) − log(1 + ρ h_i) / 2 ],

        which is the whole of it for a Gaussian."""
        along = self.derivatives(datum, state)
        wide = spread[..., None]
        firm = 1.0 + wide * jnp.maximum(-along.second, 0.0)
        gained = 0.5 * wide * along.first**2 / firm - 0.5 * jnp.log(firm)
        return self.log_density(datum, state) + jnp.sum(gained, axis=-1)

    @abstractmethod
    def drawn(self, key: PRNGKeyArray, data: Array) -> Array:
        """What ``noised`` makes the data of every temperature from: one draw for every
        coordinate of ``data``, kept for a fit."""
        ...

    @abstractmethod
    def noised(self, data: Array, draw: Array, cold: float | Scalar) -> Array:
        """``data``, which have the law at the temperature ``cold``, as data of this law, at
        a temperature above it; a function of ``draw`` (``drawn``)."""
        ...

    @abstractmethod
    def sample(self, key: PRNGKeyArray, endpoint: Array) -> Array:
        """A datum drawn for every endpoint of ``endpoint`` ``(…, d)``."""
        ...

    @abstractmethod
    def wide(self, data: Array) -> Scalar:
        """The temperature at which the law is as wide as ``data`` ``(N, d)``, which have
        this law, are spread: well above it they say little of where the endpoints are.  A
        guess: it is where a cooling is started from, and nothing else."""
        ...

    def spread(self, points: Array) -> Scalar:
        """The largest eigenvalue of the covariance of ``points`` ``(N, d)``."""
        centred = points - jnp.mean(points, axis=0)
        return jx.eigh(centred.T @ centred / points.shape[0])[0][-1]
