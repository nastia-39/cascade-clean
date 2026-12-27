"""How far a fit is from the truth of its scene.

    Score       the divergence of the truth from the fit, ``KL(truth ‖ fit)``, as the mean over
                the held-out data of ``log p(y) − log q(y)``: nats a datum
    Arrived     how many endpoints of the truth the paths of a fit have found

The first is the measure of a fit.  The other is a reading of it: an endpoint of the truth is
found where the paths of the fit that end within ``σ √D`` of it, the distance a datum is from
the endpoint it was drawn about, weigh a datum at least together, ``w ≥ 1/N``: two atoms of a
level at one place make two paths of one endpoint.  That rule is chosen, not derived.

A cascade is scored through the prefixes taken for every held-out datum, as it is fitted
(``dyadic.em.paths``): its ``log q`` is then no more than the cascade's own, and the
divergence told no less.  The truth is scored as the mixture of all its endpoints.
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
from dyadic.model.basis import Basis
from dyadic.model.cascade import Cascade, scale
from dyadic.model.kernel import Gaussian
from dyadic.numbers import real, whole
from dyadic.scene.target import Scene

__all__ = ["Arrived", "Score"]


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
    def through(
        scene: Scene,
        kernels: tuple[Gaussian, ...],
        prefixes: int,
        atoms: int,
        of_logits: Basis,
        of_moves: Basis,
        budget: float,
    ) -> Score[Cascade]:
        """For cascades of ``atoms`` atoms a level on the features ``of_logits`` and
        ``of_moves`` under the kernels ``kernels``, one for every level and the last that of
        the fit, through ``prefixes`` prefixes a datum, with tables within ``budget``
        bytes."""
        seen = Chosen.within(scene.held, kernels, prefixes, atoms, of_logits, of_moves, budget)
        return Score(seen, kernels[-1].entropy(scene.held.shape[1]), truth_of(scene, budget))

    def nll(self, at: P) -> float:
        """``−log q(y)`` a held-out datum for the fit ``at``, the mean over them."""
        return -log_density(self.seen(at), self.entropy)

    def divergence(self, at: P) -> float:
        """``KL(truth ‖ fit)`` for the fit ``at``, nats a datum."""
        return self.nll(at) - self.truth


class Arrived(eqx.Module):
    """How many endpoints of a truth the paths of a cascade have found (the top of this
    file): for every endpoint, the paths through the prefixes taken for it as for a datum."""

    means: Batches
    """The endpoints of the truth."""
    near: Float[Array, ""]
    """``σ² D``: the square of how near a path is to end."""
    least: Float[Array, ""]
    """``log (1/N)``: what the paths that end at an endpoint are to weigh, in logarithms."""
    kernels: tuple[Gaussian, ...]
    """Of every level: those the prefixes of an endpoint are found under."""
    prefixes: int

    @classmethod
    def of(
        cls,
        scene: Scene,
        kernels: tuple[Gaussian, ...],
        prefixes: int,
        atoms: int,
        of_logits: Basis,
        of_moves: Basis,
        budget: float,
    ) -> Arrived:
        """For cascades of ``atoms`` atoms a level on the features ``of_logits`` and
        ``of_moves`` under ``kernels``, through ``prefixes`` prefixes an endpoint, with
        tables within ``budget`` bytes."""
        target, (count, dimension) = scene.target, scene.data.shape
        ends = target.particles.positions
        seen = Chosen.within(ends, kernels, prefixes, atoms, of_logits, of_moves, budget)
        return cls(
            seen.data,
            target.kernel.variance * dimension,
            real(-math.log(count)),
            kernels,
            prefixes,
        )

    @eqx.filter_jit
    def found(self, at: Cascade) -> Int[Array, ""]:
        """The endpoints the paths of ``at`` have found."""
        last, step = at.levels[-1], scale(at.depth - 1)

        def of(batch: Float[Array, "B D"]) -> Int[Array, ""]:
            beam = paths.reach(at, self.kernels, self.prefixes, batch)
            _, states, logs = paths.followed(at, beam, batch.shape[0])
            seen = paths.read(at, at.depth - 1, states)
            away = paths.apart(batch, states, seen.moving, last.moves, step)
            weights = logs[:, :, None] + seen.logs
            together = jax.nn.logsumexp(
                jnp.where(away <= self.near, weights, -jnp.inf), axis=(1, 2)
            )
            return jnp.sum(together >= self.least, dtype=jnp.int32)

        return self.means.summed(of, whole(0))
