"""The potential of a fit, and the M-step at a point from the moments there.

    F(x, z) = −Σ_n log q(y_n) + (γ/2) Σ_j |x_j|² − (a − 1) Σ_j log w_j,    w = softmax(z)

a function of the positions and of the logits (``dyadic.model.particles``).  The prior of the
weights, ``a``, is the one choice in it.

**The function of the complete data.**  With the shares of the data held as they are at a
point, where the particles hold ``N_j`` of the data about ``ȳ_j`` (``dyadic.em.moments``),

    C(x, z) = Σ_j (N_j / 2t) |x_j − ȳ_j|² + (γ/2) Σ_j |x_j|² − Σ_j (N_j + a − 1) log w_j

is ``F`` at that point up to a constant, and nowhere below it.  It is convex in the
positions and the logits together, the coordinates of the fit: quadratic in ``x``, and in
``z`` a linear function and ``M log Σ exp z``, ``M = N + Q(a − 1) > 0``.

**The M-step** is where ``C`` is the least:

    x*_j = ρ_j ȳ_j,    ρ_j = (N_j / t) / (N_j / t + γ)
    z*_j = log(N_j + a − 1)    up to one number, the same for every particle

the weights ``w*_j = (N_j + a − 1) / M``.  Under ``a < 1`` a particle that holds no more than
``1 − a`` of the data has ``C`` fall without end as its weight goes to nothing: its M-step
is no weight, ``z*_j = −inf``, and the others share the weight as above.

**The step** of the time ``c`` goes the part ``c`` of the way to the M-step along the
straight line in the coordinates.  With ``g_j = w*_j / w_j``,

    x_j  ←  x_j + c (x*_j − x_j)
    z_j  ←  z_j + c log g_j          the weights:  w_j  ←  w_j g_j^c  over their sum.

**What it is to the slope of F.**  At the point the shares were found at, exactly,

    ∂F/∂x_j = (N_j / t + γ)(x_j − x*_j)
    ∂F/∂z_j = M (w_j − w*_j)

and the second differential of ``C`` is ``N_j / t + γ`` for a position and ``M w_j`` for a
logit.  For a position the way to the M-step is the slope over that: ``C`` is quadratic in
it.  For a logit the slope over that is ``g_j − 1``, which is ``log g_j`` only near where the
weights rest: ``C`` is not quadratic in a logit, the step ``c (g_j − 1)`` goes past the
M-step where ``g_j`` is large, and ``log g_j`` is how far the M-step is.

**Why F does not rise** on the straight line from the point to the M-step: ``C`` is convex
there and the least at its end, so nowhere on the line above what it is at the point; and
``F`` is nowhere above ``C``.

**What the step is not.**  It is not linear in ``N_j``: the mean of the steps over batches of
the data is not the step on all of them.  Under ``a < 1`` a particle whose M-step is no
weight has none after one step, whatever ``c``: any part of the way to ``−inf`` is all of it.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from dyadic.em.moments import Moments
from dyadic.model.kernel import Gaussian
from dyadic.model.particles import Particles
from dyadic.model.prior import Prior

__all__ = ["Objective"]


class Objective(eqx.Module):
    """``F`` of the top of this file, made with its kernel and its prior."""

    kernel: Gaussian
    prior: Prior

    def potential(self, at: Particles, moments: Moments) -> Float[Array, ""]:
        """``F`` at ``at`` less ``N H``, ``H`` the entropy of the kernel: a constant of the
        fit (``dyadic.model.kernel``)."""
        return -moments.excess - self.prior.log_density(at)

    def stiffness(self, moments: Moments) -> tuple[Float[Array, " Q"], Float[Array, " Q"]]:
        """``log(N_j / t + γ)`` for every particle, and the part of the data in it,
        ``ρ_j = (N_j / t) / (N_j / t + γ)``; both from ``log N_j``, so that they are right
        for a particle that holds ``10⁻⁶⁰`` of a datum.  ``−inf`` and nothing for a particle
        that holds no datum under no prior."""
        of_data = moments.log_held - jnp.log(self.kernel.variance)
        whole = jnp.logaddexp(of_data, jnp.log(self.prior.precision))
        return whole, jnp.where(jnp.isfinite(whole), jnp.exp(of_data - whole), 0.0)

    def wanted(self, moments: Moments) -> Float[Array, " Q"]:
        """``log(N_j + a − 1)`` for every particle, from ``log N_j``; ``−inf`` where
        ``N_j + a − 1`` is not above 0."""
        return self.prior.wanted(moments.log_held)

    def best(self, at: Particles, moments: Moments) -> Particles:
        """The M-step from ``at``, ``moments`` the moments there.  A particle that holds no
        datum under no prior has no best position, and is left where it is."""
        whole, part = self.stiffness(moments)
        placed = jnp.isfinite(whole)[:, None]
        positions = jnp.where(placed, part[:, None] * moments.means - at.positions, 0.0)
        logits = self.wanted(moments)
        return Particles(at.positions + positions, logits - jax.nn.logsumexp(logits))
