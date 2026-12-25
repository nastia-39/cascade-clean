"""The point of a fit of one level: ``Q`` particles, each a position in ``R^D`` and a logit.

The coordinates are Euclidean: the positions, and the logits ``z`` of the weights
(``dyadic.model.logits``).  A fit moves along straight lines in them (``Particles.toward``).
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from dyadic.model import logits as weighing

__all__ = ["Particles"]


class Particles(eqx.Module):
    """``Q`` particles in ``R^D``."""

    positions: Float[Array, "Q D"]
    logits: Float[Array, " Q"]
    """``z``: the weights are ``w_j = exp(z_j) / Σ_i exp(z_i)``; ``−inf`` for a particle with
    no weight."""

    @classmethod
    def even(cls, positions: Float[Array, "Q D"]) -> Particles:
        """Particles at ``positions`` that weigh the same."""
        return cls(positions, weighing.even(positions.shape[0]))

    @classmethod
    def weighing(cls, positions: Float[Array, "Q D"], weights: Float[Array, " Q"]) -> Particles:
        """Particles at ``positions`` of the weights ``weights``, which sum to 1."""
        return cls(positions, jnp.log(weights))

    @property
    def count(self) -> int:
        """``Q``."""
        return self.positions.shape[0]

    @property
    def dimension(self) -> int:
        """``D``."""
        return self.positions.shape[1]

    @property
    def log_weights(self) -> Float[Array, " Q"]:
        """``log w``."""
        return weighing.held(self.logits)

    @property
    def weights(self) -> Float[Array, " Q"]:
        """``w``; nothing where it is below what a float32 holds."""
        return jnp.exp(self.log_weights)

    @property
    def effective(self) -> Float[Array, ""]:
        """How many particles the weights are spread over: ``exp(−Σ w log w)``."""
        return weighing.spread(self.logits)

    def toward(self, to: Particles, part: float | Float[Array, ""]) -> Particles:
        """The particles the part ``part``, from 0 to 1, of the way from these to ``to``
        along the straight line in the coordinates:

            x  =  (1 − part) x + part x'        z  =  (1 − part) z + part z'

        so that the weights are ``w_j ∝ w_j^(1 − part) w'_j^part``.  A particle with no
        weight at either end has none on the way between them."""
        positions = self.positions + part * (to.positions - self.positions)
        return Particles(positions, weighing.between(self.logits, to.logits, part))
