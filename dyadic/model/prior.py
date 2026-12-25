"""The prior of the atoms of a level: a Gaussian on every coordinate of an atom and a
Dirichlet on the weights,

log p(x, w) = −(γ/2) Σ_j |x_j|² + (a − 1) Σ_j log w_j + a constant,

the density of the weights taken on the simplex: it is the same function of the weights
whatever coordinates they are held in.  An atom is a position, or the matrix of a map with
``|x|²`` the sum of the squares of its entries.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from dyadic.model.particles import Particles
from dyadic.numbers import real

__all__ = ["Prior"]


class Prior(eqx.Module):
    """The prior of the top of this file."""

    precision: Float[Array, ""]
    """``γ``: every coordinate of a position is ``N(0, 1/γ)``; 0 for no prior."""
    concentration: Float[Array, ""]
    """``a``: the weights are ``Dirichlet(a, …, a)``; at 1 uniform on the simplex."""

    @classmethod
    def of(cls, precision: float, concentration: float) -> Prior:
        """The prior with ``γ = precision`` and ``a = concentration``."""
        return cls(real(precision), real(concentration))

    def log_density(self, at: Particles) -> Float[Array, ""]:
        """``log p`` at ``at``, up to its constant.  At ``a = 1`` a weight of nothing costs
        nothing; at any other ``a`` it is infinite, as the density is."""
        return self.log_density_of(at.positions, at.log_weights)

    def log_density_of(
        self, atoms: Float[Array, "Q ..."], log_weights: Float[Array, " Q"]
    ) -> Float[Array, ""]:
        """``log p`` of the atoms ``atoms`` with ``log w`` of each, up to its constant."""
        of_atoms = -0.5 * self.precision * jnp.sum(atoms**2)
        spare = self.concentration - 1.0
        return of_atoms + jnp.sum(jnp.where(spare == 0.0, 0.0, spare * log_weights))

    def wanted(self, log_held: Float[Array, " Q"]) -> Float[Array, " Q"]:
        """``log(N_j + a − 1)`` for every atom from ``log N_j``, what it holds of the data:
        the logits of the M-step of the weights, up to one number.  ``−inf`` where
        ``N_j + a − 1`` is not above 0."""
        spare = self.concentration - 1.0
        more = jnp.logaddexp(log_held, jnp.log(jnp.maximum(spare, 0.0)))
        short = jnp.log(jnp.maximum(-spare, 0.0))
        over = log_held > short
        less = log_held + jnp.log1p(-jnp.where(over, jnp.exp(short - log_held), 0.0))
        return jnp.where(spare >= 0.0, more, jnp.where(over, less, -jnp.inf))
