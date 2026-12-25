"""The atoms of a level after the level 0: ``R`` linear maps of ``R^D``, each a matrix and a
logit.

A map ``A`` of the level ``l`` takes the state ``x`` it reads to ``x + s_l A x``
(``dyadic.model.cascade``).  Its coordinates are Euclidean: the ``D²`` entries of the matrix,
and the logit of its weight (``dyadic.model.logits``).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from dyadic.model import logits as weighing

__all__ = ["Maps"]


class Maps(eqx.Module):
    """``R`` linear maps of ``R^D``."""

    matrices: Float[Array, "R D D"]
    logits: Float[Array, " R"]
    """``z``: the weights are ``v_k = exp(z_k) / Σ_i exp(z_i)``; ``−inf`` for a map with no
    weight."""

    @classmethod
    def even(cls, matrices: Float[Array, "R D D"]) -> Maps:
        """The maps ``matrices``, which weigh the same."""
        return cls(matrices, weighing.even(matrices.shape[0]))

    @classmethod
    def drawn(cls, key: PRNGKeyArray, count: int, dimension: int) -> Maps:
        """``count`` maps that weigh the same, every entry ``N(0, 1/D)``: a state is moved
        by about its own length, ``|A x| ≈ |x|``."""
        entries = jax.random.normal(key, (count, dimension, dimension), jnp.float32)
        return cls.even(entries / jnp.sqrt(dimension))

    @property
    def count(self) -> int:
        """``R``."""
        return self.matrices.shape[0]

    @property
    def dimension(self) -> int:
        """``D``."""
        return self.matrices.shape[1]

    @property
    def log_weights(self) -> Float[Array, " R"]:
        """``log v``."""
        return weighing.held(self.logits)

    @property
    def weights(self) -> Float[Array, " R"]:
        """``v``; nothing where it is below what a float32 holds."""
        return jnp.exp(self.log_weights)

    @property
    def effective(self) -> Float[Array, ""]:
        """How many maps the weights are spread over: ``exp(−Σ v log v)``."""
        return weighing.spread(self.logits)

    def toward(self, to: Maps, part: float | Float[Array, ""]) -> Maps:
        """The maps the part ``part``, from 0 to 1, of the way from these to ``to`` along
        the straight line in the entries and in the logits."""
        matrices = self.matrices + part * (to.matrices - self.matrices)
        return Maps(matrices, weighing.between(self.logits, to.logits, part))
