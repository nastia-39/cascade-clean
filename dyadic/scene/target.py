"""A scene to fit: a truth drawn at random, and data and held-out data drawn from it.

A truth of one level is a mixture of ``K`` Gaussians of one width,
``Σ_k (1/K) N(y; μ_k, σ² I)``, with every mean ``μ_k ~ N(0, I_D)``.

A truth of several levels is a cascade (``dyadic.model.cascade``): ``K`` shifts
``b_j ~ N(0, I_D)`` and, for every level after, ``K`` maps ``A_k`` with every entry
``N(0, 1/D)``, all of one weight in their level.  A datum takes one atom of every level and
is drawn about the endpoint of that path, ``N(y; e, σ² I)``: a mixture of ``K`` to the
number of levels Gaussians.

Either is particles under a kernel (``Target.particles``, ``Target.kernel``), so it is scored
by the code that scores a fit.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from dyadic.model.cascade import Cascade
from dyadic.model.kernel import Gaussian
from dyadic.model.maps import Maps
from dyadic.model.particles import Particles

__all__ = ["Scene", "Target"]


class Target(eqx.Module):
    """A truth."""

    particles: Particles
    """What the data are drawn about, which weigh the same: the means of a truth of one
    level, the endpoints of a truth of several."""
    kernel: Gaussian
    """Of the variance ``σ²``."""
    levels: Cascade | None = None
    """The levels the endpoints come of; none for a truth of one level."""

    @classmethod
    def drawn(
        cls, key: PRNGKeyArray, count: int, dimension: int, sigma: float, levels: int = 1
    ) -> Target:
        """``count`` means, each ``N(0, I)``, of the width ``sigma``; with ``levels`` above
        1 they are the shifts of a cascade of that many levels, ``count`` maps in each."""
        kernel = Gaussian.of(sigma**2)
        if levels == 1:
            means = jax.random.normal(key, (count, dimension), jnp.float32)
            return cls(Particles.even(means), kernel)
        of_shifts, *of_maps = jax.random.split(key, levels)
        shifts = jax.random.normal(of_shifts, (count, dimension), jnp.float32)
        maps = tuple(Maps.drawn(one, count, dimension) for one in of_maps)
        cascade = Cascade(Particles.even(shifts), maps)
        return cls(cascade.endpoints, kernel, cascade)

    def sampled(self, key: PRNGKeyArray, count: int) -> Float[Array, "N D"]:
        """``count`` data of the truth."""
        which, noise = jax.random.split(key)
        taken = jax.random.randint(which, (count,), 0, self.particles.count)
        return self.kernel.drawn(noise, self.particles.positions[taken])


class Scene(eqx.Module):
    """A truth and what was seen of it."""

    target: Target
    data: Float[Array, "N D"]
    held: Float[Array, "H D"]
    """Held out: a fit is scored on them and never moved by them."""

    @classmethod
    def drawn(
        cls,
        key: PRNGKeyArray,
        means: int,
        dimension: int,
        data: int,
        held: int,
        sigma: float,
        levels: int = 1,
    ) -> Scene:
        """A truth of ``means`` Gaussians of the width ``sigma`` in ``dimension``
        dimensions, or with ``levels`` above 1 of that many levels, with ``data`` data and
        ``held`` held out."""
        of_target, of_data, of_held = jax.random.split(key, 3)
        target = Target.drawn(of_target, means, dimension, sigma, levels)
        return cls(target, target.sampled(of_data, data), target.sampled(of_held, held))
