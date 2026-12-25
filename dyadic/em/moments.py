"""What the data say of every particle at a point, with the shares held.

The share of the particle ``j`` in the datum ``n`` is ``r_nj = w_j k_t(y_n − x_j) / q(y_n)``.
A step needs of the data only

    N_j = Σ_n r_nj            the data the particle holds
    ȳ_j = Σ_n r_nj y_n / N_j   their mean

and the log-likelihood.  These are sums over the data, so they are had a batch at a time:
two ``Moments`` add.

**In logarithms.**  A particle far from every datum holds ``exp(−500)`` of one, which a
float32 holds as nothing; its mean ``ȳ_j`` is as well defined as any other, and without a
prior on the positions it is where the step takes the particle.  So the shares of a particle
are held over their largest: ``peak_j = max_n log r_nj``, and the sums are those of
``r_nj exp(−peak_j)``, of which one term at least is 1.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from dyadic.numbers import whole, zeros

__all__ = ["Moments"]


def _level(peak: Float[Array, " Q"]) -> Float[Array, " Q"]:
    """``peak``, and 0 for a particle that holds nothing at all (``−inf``): what its shares
    are held over."""
    return jnp.where(jnp.isfinite(peak), peak, 0.0)


class Moments(eqx.Module):
    """The sums of the top of this file, over some of the data."""

    peak: Float[Array, " Q"]
    """``max_n log r_nj``; ``−inf`` for a particle with no weight."""
    mass: Float[Array, " Q"]
    """``Σ_n r_nj exp(−peak_j)``."""
    sums: Float[Array, "Q D"]
    """``Σ_n r_nj exp(−peak_j) y_n``."""
    excess: Float[Array, ""]
    """``Σ_n (log q(y_n) + H)``: the log-likelihood in excess of the entropy of the kernel
    (``dyadic.model.kernel``)."""
    count: Int[Array, ""]
    """The data summed over."""

    @classmethod
    def none(cls, particles: int, dimension: int) -> Moments:
        """Of no datum."""
        return cls(
            zeros(particles) - jnp.inf,
            zeros(particles),
            zeros(particles, dimension),
            zeros(),
            whole(0),
        )

    @classmethod
    def of(
        cls,
        log_shares: Float[Array, "B Q"],
        batch: Float[Array, "B D"],
        excess: Float[Array, " B"],
    ) -> Moments:
        """Of the data ``batch``, with ``log r_nj`` and ``log q(y_n) + H`` of each."""
        peak = jnp.max(log_shares, axis=0)
        lifted = jnp.exp(log_shares - _level(peak))
        return cls(
            peak,
            jnp.sum(lifted, axis=0),
            lifted.T @ batch,
            jnp.sum(excess),
            whole(batch.shape[0]),
        )

    def __add__(self, other: Moments) -> Moments:
        """Of the data of both."""
        peak = jnp.maximum(self.peak, other.peak)
        mine = jnp.exp(self.peak - _level(peak))
        theirs = jnp.exp(other.peak - _level(peak))
        return Moments(
            peak,
            mine * self.mass + theirs * other.mass,
            mine[:, None] * self.sums + theirs[:, None] * other.sums,
            self.excess + other.excess,
            self.count + other.count,
        )

    @property
    def log_held(self) -> Float[Array, " Q"]:
        """``log N_j``; ``−inf`` for a particle with no weight."""
        return self.peak + jnp.log(self.mass)

    @property
    def held(self) -> Float[Array, " Q"]:
        """``N_j``; nothing where it is below what a float32 holds."""
        return jnp.exp(self.log_held)

    @property
    def means(self) -> Float[Array, "Q D"]:
        """``ȳ_j``; the origin for a particle with no weight, which holds no datum."""
        return self.sums / jnp.where(self.mass > 0.0, self.mass, 1.0)[:, None]
