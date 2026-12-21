"""The levels that are open at a point: told by the point, not by the temperature.

A level has come apart where its atoms are wider than a part of the kernel in some
direction,

    s_l² λ_max(C_l) > a t,        C_l = Σ_i w_i (b_i − b̄)(b_i − b̄)ᵀ,

the covariance of its atoms under its weights: atoms that are one count once, and atoms
that move together are not apart.  With ``j`` the levels that have come apart from the first
on, one after another, the cascade fitted is that of the levels ``0, …, j``: the level
``j − 1`` is the open one, the last to have come apart, and the level ``j`` waits after it,
all its atoms still one.  When the level ``j`` comes apart it is the open one and the next
waits.  While the first level is one atom it is fitted alone: a level after one atom is the
same level again.

No scale and no temperature says which level is open.  ``a`` is chosen, not derived.

Shifts alone.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Point
from cascade.base.jx import Scalar
from cascade.density.current import Current
from cascade.density.euclidean import Coordinates, Level, Shifts
from cascade.density.model import Model

__all__ = ["Opened"]


class Opened(Current):
    """The rule of the top of this file."""

    apart: float = 0.25
    """``a``: a level has come apart once it is wider than this part of ``t``."""

    def wide(self, level: Level) -> Scalar:
        """``λ_max(C_l)`` of ``level``."""
        atoms = level.atoms
        if not isinstance(atoms, Shifts):
            raise NotImplementedError("how wide a level is, is told of shifts alone")
        weights = jnp.exp(level.logits.log_weights())
        off = atoms.value - weights @ atoms.value
        return jx.eigenvalues(jx.einsum("q,qi,qj->ij", weights, off, off))[-1]

    def count(self, x: Point[Coordinates], model: Model) -> Array:
        """The levels of the cascade fitted at ``x``: those that have come apart from the
        first on, and the one after them."""
        came = jnp.stack(
            [
                model.scales[level] ** 2 * self.wide(its) > self.apart * model.temperature
                for level, its in x.value.levels.items()
            ]
        )
        return jnp.clip(jnp.sum(jnp.cumprod(came.astype(int))) + 1, 1, x.value.depth)
