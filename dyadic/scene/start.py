"""Where the particles of a fit begin: ``⌈K ln K⌉`` of them or ten times as many, which
weigh the same, drawn at random by one of two laws.

    Normal        every position ``N(0, s² I)``
    DataPoints    at data, no datum taken twice
"""

from __future__ import annotations

import math
from typing import Protocol

import equinox as eqx
import jax
from jaxtyping import PRNGKeyArray

from dyadic.model.particles import Particles
from dyadic.scene.target import Scene

__all__ = ["DataPoints", "Normal", "Start", "enough", "plenty"]


def enough(means: int) -> int:
    """``⌈K ln K⌉`` particles for a truth of ``K = means`` Gaussians, and no fewer than 2."""
    return max(2, math.ceil(means * math.log(means)))


def plenty(means: int) -> int:
    """``⌈10 K ln K⌉`` particles for a level of ``K = means`` atoms, and no fewer than 2."""
    return max(2, math.ceil(10 * means * math.log(means)))


class Start(Protocol):
    """A law of where particles begin."""

    def __call__(self, key: PRNGKeyArray, count: int, scene: Scene) -> Particles:
        """``count`` particles for a fit of ``scene``."""
        ...


class Normal(eqx.Module):
    """Every position ``N(0, s² I)``; at ``s = 1`` the law the means of the truth were drawn
    by."""

    spread: float = 1.0
    """``s``: the width of a coordinate."""

    def __call__(self, key: PRNGKeyArray, count: int, scene: Scene) -> Particles:
        shape = (count, scene.data.shape[1])
        return Particles.even(self.spread * jax.random.normal(key, shape, scene.data.dtype))


class DataPoints(eqx.Module):
    """At data drawn without replacement."""

    def __call__(self, key: PRNGKeyArray, count: int, scene: Scene) -> Particles:
        taken = jax.random.choice(key, scene.data.shape[0], (count,), replace=False)
        return Particles.even(scene.data[taken])
