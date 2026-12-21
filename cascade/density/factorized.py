"""The E-step with the levels apart: for a datum, a share of every atom of every level, in
place of a share of every path (``cascade.density.expectation``).

A path takes an atom of every level, each on its own (CLAUDE.md §1), and for shifts the
endpoint is the sum ``x_L = Σ_l s_l b_{z_l}``.  The shares of the paths of a datum are a law
on ``Π_l Q_l`` paths; here it is taken as a product over the levels,

    q(z_1, …, z_L) = Π_l q_l(z_l),

the one that makes the most of the bound

    log p_t(y) ≥ Σ_l Σ_i q_l(i) (log w_{l,i} − log q_l(i)) − E / 2t − (d/2) log 2πt,

    E = ‖y − Σ_l s_l m_l‖² + Σ_l s_l² (Σ_i q_l(i) ‖b_{l,i}‖² − ‖m_l‖²),    m_l = Σ_i q_l(i) b_{l,i},

``E`` the mean of ``‖y − x_L‖²`` under ``q``.  With the other levels held the best ``q_l`` is

    q_l(i) ∝ w_{l,i} exp(−‖y − Σ_{m≠l} s_m m_m − s_l b_{l,i}‖² / 2t):

a level shares the datum among its atoms as a mixture would what the mean shifts of the other
levels leave of it.  The levels are gone through ``sweeps`` times, the coarsest first, from
``q_l = w_l``.

No path is listed, so none is left out: atoms that are one have the same share, and the cost
is ``L Q d`` a datum whatever the depth.  What is given up is that the levels of a datum's
path are told apart from one another: the bound is the likelihood where a datum has one
path or its levels do not depend on one another, and less between.

Shifts alone.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.index import PerLevel
from cascade.base.jx import Scalar
from cascade.density.euclidean import Coordinates, Level, Shifts
from cascade.density.model import Model

__all__ = ["Factored", "Factorized"]


class Factored(Frozen):
    """What the E-step with the levels apart finds for a batch of ``B`` data at a point."""

    shares: PerLevel[Array]
    """``(B, Q_l)`` for every level: ``q_l`` of every datum, summing to one over the atoms."""
    bound: Array
    """``(B,)``: the bound of ``log p_t(y_n)`` (the top of this file)."""


class Factorized(Frozen):
    """The E-step of the top of this file."""

    sweeps: int = eqx.field(static=True, default=4)
    """How many times the levels are gone through.  Chosen, not derived: the result must not
    change when it is doubled."""

    @staticmethod
    def shifts(coordinates: Coordinates) -> PerLevel[Array]:
        """``b`` of every level ``(Q_l, d)``; refused for any other rule."""

        def of_level(level: Level) -> Array:
            if not isinstance(level.atoms, Shifts):
                raise NotImplementedError("the levels are taken apart for shifts alone")
            return level.atoms.value

        return coordinates.levels.map(of_level)

    def means(self, coordinates: Coordinates, model: Model, shares: PerLevel[Array]) -> Array:
        """``(L, B, d)``: ``s_l m_l``, the mean shift of every level for every datum."""
        moved = self.shifts(coordinates)
        return jnp.stack(
            [model.scales[level] * (shares[level] @ moved[level]) for level, _ in moved.items()]
        )

    def energy(
        self, coordinates: Coordinates, model: Model, shares: PerLevel[Array], batch: Array
    ) -> Array:
        """``(B,)``: ``E``, the mean of ``‖y − x_L‖²`` under the shares."""
        moved, means = self.shifts(coordinates), self.means(coordinates, model, shares)
        spread = jx.zeros(batch.shape[:1], batch.dtype)
        for level, its in moved.items():
            square = shares[level] @ jnp.sum(its**2, axis=-1)
            spread = (
                spread + model.scales[level] ** 2 * square - jnp.sum(means[level] ** 2, axis=-1)
            )
        return jnp.sum((batch - jnp.sum(means, axis=0)) ** 2, axis=-1) + spread

    def potential(
        self, coordinates: Coordinates, model: Model, found: Factored, batch: Array
    ) -> Scalar:
        """What the bound has of ``coordinates`` with the shares of ``found`` held, its sign
        turned: ``Σ_n (E_n / 2t − Σ_l Σ_i q_l(i) log w_{l,i})``."""
        energy = self.energy(coordinates, model, found.shares, batch)
        logged = coordinates.log_weights()
        weighed = sum(jnp.sum(found.shares[level] @ logged[level]) for level, _ in logged.items())
        return jnp.sum(energy) / (2.0 * model.temperature) - weighed

    def bound(
        self, coordinates: Coordinates, model: Model, shares: PerLevel[Array], batch: Array
    ) -> Array:
        """``(B,)``: the bound of ``log p_t`` of every datum at the shares."""
        t, logged = model.temperature, coordinates.log_weights()
        told = -self.energy(coordinates, model, shares, batch) / (2.0 * t)
        told = told - 0.5 * batch.shape[-1] * jnp.log(2.0 * jnp.pi * t)
        for level, weights in logged.items():
            own = shares[level]
            apart = jnp.where(own > 0.0, own * (weights[None] - jnp.log(own)), 0.0)
            told = told + jnp.sum(apart, axis=-1)
        return told

    def found(self, x: Point[Coordinates], model: Model, batch: Array) -> Factored:
        """The shares of every level for ``batch`` ``(B, d)`` at ``x``, and the bound there."""
        coordinates = x.value
        moved, logged = self.shifts(coordinates), coordinates.log_weights()
        shares = logged.map(
            lambda weights: jnp.broadcast_to(jnp.exp(weights)[None], (batch.shape[0], len(weights)))
        )
        for _ in range(self.sweeps):
            for level, its in moved.items():
                means = self.means(coordinates, model, shares)
                left = batch - jnp.sum(means, axis=0) + means[level]  # what the others leave
                gaps = jnp.sum((left[:, None, :] - model.scales[level] * its[None]) ** 2, axis=-1)
                scores = logged[level][None] - gaps / (2.0 * model.temperature)
                own = jnp.exp(scores - jx.logsumexp_last(scores)[:, None])
                shares = PerLevel(
                    tuple(own if at == level else held for at, held in shares.items())
                )
        return Factored(shares, self.bound(coordinates, model, shares, batch))
