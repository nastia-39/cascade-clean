"""The logits of the weights of a level: ``w_k = exp(z_k) / Σ_i exp(z_i)``.

They are Euclidean coordinates: what is added to a logit multiplies its weight.  One number
added to every logit changes no weight; they are held with ``Σ_i exp(z_i) = 1``, where
``z = log w``, and ``−inf`` is the logit of no weight.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from dyadic.numbers import zeros

__all__ = ["between", "even", "held", "spread"]


def even(count: int) -> Float[Array, " Q"]:
    """The logits of ``count`` weights that are the same."""
    return zeros(count) - jnp.log(count)


def held(logits: Float[Array, " Q"]) -> Float[Array, " Q"]:
    """``log w``: ``z − log Σ exp z``."""
    return logits - jax.nn.logsumexp(logits)


def _part(of: Float[Array, " Q"], part: float | Float[Array, ""]) -> Float[Array, " Q"]:
    """``part · of`` for logits ``of``, with no part of a logit ``−inf`` nothing."""
    return jnp.where(part > 0.0, part * of, 0.0)


def between(
    here: Float[Array, " Q"], there: Float[Array, " Q"], part: float | Float[Array, ""]
) -> Float[Array, " Q"]:
    """The logits the part ``part``, from 0 to 1, of the way from ``here`` to ``there`` along
    the straight line, ``(1 − part) z + part z'``: the weights are ``w^(1 − part) w'^part``
    over their sum.  No weight at either end is none on the way between them."""
    return held(_part(held(here), 1.0 - part) + _part(held(there), part))


def spread(logits: Float[Array, " Q"]) -> Float[Array, ""]:
    """How many atoms the weights are spread over: ``exp(−Σ w log w)``."""
    logs = held(logits)
    weights = jnp.exp(logs)
    return jnp.exp(-jnp.sum(jnp.where(weights > 0.0, weights * logs, 0.0)))
