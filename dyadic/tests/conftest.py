"""What the checks share: a small scene, and a fit of it put together as a run is."""

from __future__ import annotations

import jax
import numpy as np
import numpy.typing as npt
import pytest
from scipy.special import logsumexp

from dyadic.data import Batches
from dyadic.em.expectation import Direct
from dyadic.em.moments import Moments
from dyadic.em.objective import Objective
from dyadic.em.step import Step
from dyadic.model.particles import Particles
from dyadic.model.prior import Prior
from dyadic.numbers import real
from dyadic.scene.target import Scene


@pytest.fixture(scope="session")
def scene() -> Scene:
    """5 Gaussians of the width 0.3 in 4 dimensions, 400 data and 300 held out."""
    return Scene.drawn(jax.random.key(3), 5, 4, 400, 300, 0.3)


def step_of(
    scene: Scene, pace: float, gamma: float = 1.0, a: float = 1.0, batch: int = 1 << 20
) -> Step[Particles, Moments]:
    """A step on the data of ``scene`` under the kernel of its truth."""
    kernel = scene.target.kernel
    return Step(
        Direct(Batches.cut(scene.data, batch), kernel),
        Objective(kernel, Prior.of(gamma, a)),
        real(pace),
    )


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
