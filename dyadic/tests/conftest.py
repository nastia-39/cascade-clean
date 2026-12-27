"""What the checks share: a small scene, and its shares written out."""

from __future__ import annotations

import jax
import numpy as np
import numpy.typing as npt
import pytest
from scipy.special import logsumexp

from dyadic.data import Batches
from dyadic.em.blocks import Blocks
from dyadic.em.paths import Chosen, PathMoments
from dyadic.em.step import Step
from dyadic.model.basis import Basis
from dyadic.model.cascade import Cascade
from dyadic.model.level import Level
from dyadic.model.particles import Particles
from dyadic.numbers import real
from dyadic.scene.target import Scene


@pytest.fixture(scope="session")
def scene() -> Scene:
    """5 Gaussians of the width 0.3 in 4 dimensions, 400 data and 300 held out."""
    return Scene.drawn(jax.random.key(3), 5, 4, 400, 300, 0.3)


BASIS = Basis.of(4.0, 4, 2)
"""The features of the small scenes: two orders in 4 dimensions, ``λ = 2 √D``."""
FIELD = Basis.of(4.0, 4, 2, 1)
"""Those of the logits: the same without the degree 0, which is the mass of an atom."""


@pytest.fixture(scope="session")
def single() -> Scene:
    """A truth of one level from the prior, 5 atoms in 4 dimensions under the noise 0.3,
    with 400 data and 300 held out."""
    return Scene.drawn(jax.random.key(3), 5, 4, 400, 300, 0.3, 1, FIELD, BASIS)


def begun(count: int = 9, seed: int = 0) -> Cascade:
    """A cascade of one level of ``count`` atoms at a draw of the prior."""
    level = Level.drawn(jax.random.key(seed), count, FIELD, BASIS)
    return Cascade.none(FIELD, BASIS).opened(level)


def step_on(scene: Scene, pace: float, batch: int = 1 << 20) -> Step[Cascade, PathMoments]:
    """A step of a cascade of one level on the data of ``scene`` under the kernel of its
    truth."""
    seen = Chosen(Batches.cut(scene.data, batch), (scene.target.kernel,), 100)
    return Step(seen, Blocks(), real(pace))


def log_shares(scene: Scene, at: Particles, variance: float) -> npt.NDArray[np.float64]:
    """``log r_nj`` of the data of ``scene`` for the particles ``at`` under a kernel of the
    variance ``variance``, written out in double precision."""
    y, x = np.asarray(scene.data, np.float64), np.asarray(at.positions, np.float64)
    logs = np.asarray(at.log_weights, np.float64)
    scores = logs - ((y[:, None, :] - x[None, :, :]) ** 2).sum(-1) / (2.0 * variance)
    return scores - logsumexp(scores, axis=1)[:, None]


def mean_held(
    scene: Scene, logs: npt.NDArray[np.float64], particle: int
) -> npt.NDArray[np.float64]:
    """``ȳ_j`` of the particle ``particle`` from ``log r_nj``, however little it holds."""
    own = logs[:, particle]
    lifted = np.exp(own - own.max())
    return lifted @ np.asarray(scene.data, np.float64) / lifted.sum()
