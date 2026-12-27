"""A scene to fit: a truth drawn at random, and data and held-out data drawn from it.

A truth of one level, drawn on no features, is a mixture of ``K`` Gaussians of one width,
``Σ_k (1/K) N(y; μ_k, σ² I)``, with every mean ``μ_k ~ N(0, I_D)``.

A truth drawn on features is a cascade from the prior (``dyadic.model.cascade``, Definition 5
of the paper): ``K`` atoms in every level, every coefficient of their logits and of their
moves ``N(0, 1)``.  A datum is drawn about the endpoint of a path, ``N(y; e, σ² I)``, the path
drawn a level at a time by the weights at the state it has reached: a mixture of ``K`` to the
number of levels Gaussians, which do not weigh the same.

Either is particles under a kernel (``Target.particles``, ``Target.kernel``), so it is scored
by the code that scores a fit.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from dyadic.model.basis import Basis
from dyadic.model.cascade import Cascade
from dyadic.model.kernel import Gaussian
from dyadic.model.level import Level
from dyadic.model.particles import Particles

__all__ = ["Scene", "Target"]


class Target(eqx.Module):
    """A truth."""

    particles: Particles
    """What the data are drawn about: the means of a truth of one level, which weigh the
    same, or the endpoints of a cascade with the weights of their paths."""
    kernel: Gaussian
    """Of the variance ``σ²``."""
    levels: Cascade | None = None
    """The cascade the endpoints come of; none for a truth drawn on no features."""

    @classmethod
    def drawn(
        cls,
        key: PRNGKeyArray,
        count: int,
        dimension: int,
        sigma: float,
        levels: int = 1,
        of_logits: Basis | None = None,
        of_moves: Basis | None = None,
    ) -> Target:
        """``count`` means, each ``N(0, I)``, of the width ``sigma``; or, on the features
        ``of_logits`` and ``of_moves``, a cascade of ``levels`` levels from the prior with
        ``count`` atoms in each."""
        kernel = Gaussian.of(sigma**2)
        if of_logits is None or of_moves is None:
            if levels != 1:
                raise ValueError("a truth of several levels is drawn on features")
            means = jax.random.normal(key, (count, dimension), jnp.float32)
            return cls(Particles.even(means), kernel)
        cascade = Cascade.none(of_logits, of_moves)
        for one in jax.random.split(key, levels):
            cascade = cascade.opened(Level.drawn(one, count, of_logits, of_moves))
        return cls(cascade.endpoints, kernel, cascade)

    def sampled(self, key: PRNGKeyArray, count: int) -> Float[Array, "N D"]:
        """``count`` data of the truth."""
        which, noise = jax.random.split(key)
        if self.levels is None:
            taken = jax.random.randint(which, (count,), 0, self.particles.count)
            return self.kernel.drawn(noise, self.particles.positions[taken])
        return self.kernel.drawn(noise, self.levels.drawn(which, count))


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
        of_logits: Basis | None = None,
        of_moves: Basis | None = None,
    ) -> Scene:
        """A truth of ``means`` Gaussians of the width ``sigma`` in ``dimension``
        dimensions, or on the features ``of_logits`` and ``of_moves`` a cascade of
        ``levels`` levels with ``means`` atoms in each; with ``data`` data and ``held``
        held out."""
        of_target, of_data, of_held = jax.random.split(key, 3)
        target = Target.drawn(of_target, means, dimension, sigma, levels, of_logits, of_moves)
        return cls(target, target.sampled(of_data, data), target.sampled(of_held, held))
