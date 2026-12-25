"""How far a fit is from the truth of its scene.

    Score       the divergence of the truth from the fit, ``KL(truth ‖ fit)``, as the mean over
                the held-out data of ``log p(y) − log q(y)``: nats a datum
    Recovery    how many means of the truth the particles of a fit of one level have found
    Arrived     how many the paths of a fit of several levels have

The first is the measure of a fit.  The others are readings of it: a mean is found where a
particle that weighs a datum at least, ``w ≥ 1/N``, is within ``σ √D`` of it, the distance a
datum is from its own mean; for a cascade, where the paths that end within that of it weigh
a datum at least together, as two atoms of a level at one place make two paths of one
endpoint.  That rule is chosen, not derived.

A cascade is scored through the prefixes taken for every held-out datum, as it is fitted
(``dyadic.em.paths``): its ``log q`` is then no more than the cascade's own, and the
divergence told no less.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from dyadic.data import Batches
from dyadic.em import paths
from dyadic.em.expectation import Direct
from dyadic.em.paths import Chosen
from dyadic.em.step import Told
from dyadic.model.cascade import Cascade, scale
from dyadic.model.kernel import Gaussian, squared_distances
from dyadic.model.particles import Particles
from dyadic.numbers import real, whole
from dyadic.scene.target import Scene

__all__ = ["Arrived", "Recovery", "Score"]


def log_density(moments: Told, entropy: float) -> float:
    """``log q(y)`` a datum, the mean over the data ``moments`` are of, under a kernel of
    the entropy ``entropy``; in double precision."""
    return float(moments.excess) / int(moments.count) - entropy


def truth_of(scene: Scene, budget: float) -> float:
    """``−log p(y)`` a held-out datum of ``scene`` under its truth, the mean over them."""
    target = scene.target
    own = Direct(Batches.within(scene.held, target.particles.count, budget), target.kernel)
    return -log_density(own(target.particles), target.kernel.entropy(scene.held.shape[1]))


@dataclass(frozen=True)
class Score[P]:
    """The divergence of the truth of a scene from a fit, on its held-out data."""

    seen: Callable[[P], Told]
    """The E-step of the fit on the held-out data."""
    entropy: float
    """Of the kernel of the fit."""
    truth: float
    """``−log p(y)`` a held-out datum under the truth, the mean over them."""

    @staticmethod
    def of(scene: Scene, kernel: Gaussian, particles: int, budget: float) -> Score[Particles]:
        """For fits of ``particles`` particles under ``kernel``, with tables within
        ``budget`` bytes."""
        seen = Direct(Batches.within(scene.held, particles, budget), kernel)
        return Score(seen, kernel.entropy(scene.held.shape[1]), truth_of(scene, budget))

    @staticmethod
    def through(
        scene: Scene, kernels: tuple[Gaussian, ...], prefixes: int, maps: int, budget: float
    ) -> Score[Cascade]:
        """For cascades of ``maps`` maps a level under the kernels ``kernels``, one for
        every level and the last that of the fit, through ``prefixes`` prefixes a datum,
        with tables within ``budget`` bytes."""
        seen = Chosen.within(scene.held, kernels, prefixes, maps, budget)
        return Score(seen, kernels[-1].entropy(scene.held.shape[1]), truth_of(scene, budget))

    def nll(self, at: P) -> float:
        """``−log q(y)`` a held-out datum for the fit ``at``, the mean over them."""
        return -log_density(self.seen(at), self.entropy)

    def divergence(self, at: P) -> float:
        """``KL(truth ‖ fit)`` for the fit ``at``, nats a datum."""
        return self.nll(at) - self.truth


class Recovery(eqx.Module):
    """How many means of a truth a fit of one level has found (the top of this file)."""

    means: Batches
    """The means of the truth."""
    reach: Float[Array, ""]
    """``σ² D``: the square of how near a particle is to be."""
    least: Float[Array, ""]
    """``1/N``: what a particle is to weigh."""

    @classmethod
    def of(cls, scene: Scene, particles: int, budget: float) -> Recovery:
        """For fits of ``particles`` particles, with tables within ``budget`` bytes."""
        target, (count, dimension) = scene.target, scene.data.shape
        return cls(
            Batches.within(target.particles.positions, particles, budget),
            target.kernel.variance * dimension,
            real(1.0 / count),
        )

    @eqx.filter_jit
    def found(self, at: Particles) -> Int[Array, ""]:
        """The means the particles ``at`` have found."""
        weighty = at.weights >= self.least

        def of(batch: Float[Array, "B D"]) -> Int[Array, ""]:
            apart = jnp.where(weighty, squared_distances(batch, at.positions), jnp.inf)
            return jnp.sum(jnp.min(apart, axis=1) <= self.reach, dtype=jnp.int32)

        return self.means.summed(of, whole(0))


class Arrived(eqx.Module):
    """How many means of a truth the paths of a cascade have found (the top of this file):
    for every mean, the paths through the prefixes taken for it as for a datum."""

    means: Batches
    """The means of the truth: its endpoints."""
    near: Float[Array, ""]
    """``σ² D``: the square of how near a path is to end."""
    least: Float[Array, ""]
    """``log (1/N)``: what the paths that end at a mean are to weigh, in logarithms."""
    kernels: tuple[Gaussian, ...]
    """Of every level: those the prefixes of a mean are found under."""
    prefixes: int

    @classmethod
    def of(
        cls, scene: Scene, kernels: tuple[Gaussian, ...], prefixes: int, maps: int, budget: float
    ) -> Arrived:
        """For cascades of ``maps`` maps a level under ``kernels``, through ``prefixes``
        prefixes a mean, with tables within ``budget`` bytes."""
        target, (count, dimension) = scene.target, scene.data.shape
        seen = Chosen.within(target.particles.positions, kernels, prefixes, maps, budget)
        return cls(
            seen.data,
            target.kernel.variance * dimension,
            real(-math.log(count)),
            kernels,
            prefixes,
        )

    @eqx.filter_jit
    def found(self, at: Cascade) -> Int[Array, ""]:
        """The means the paths of ``at`` have found."""
        last, step = at.maps[-1], scale(at.depth)

        def of(batch: Float[Array, "B D"]) -> Int[Array, ""]:
            beam = paths.reach(at, self.kernels, self.prefixes, batch)
            away = paths.apart(batch, beam.states[-1], last.matrices, step)
            weights = beam.logs[:, :, None] + last.log_weights
            together = jax.nn.logsumexp(
                jnp.where(away <= self.near, weights, -jnp.inf), axis=(1, 2)
            )
            return jnp.sum(together >= self.least, dtype=jnp.int32)

        return self.means.summed(of, whole(0))
