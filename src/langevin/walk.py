"""Langevin dynamics of the atoms and the weights of a cascade, in the words of its geometry.

**The space.**  The walk moves one point of a Euclidean space.  Its ``Coordinates``
(``langevin.euclidean``) are, for every level, the atoms (``Shifts`` or ``AffineMaps``) and the
``Logits`` of their weights.  Three objects have such coordinates and are three types
(``langevin.geometry``),

    x   Point[Coordinates]       where the walk is
    u   Tangent[Coordinates]     a move of it: the drift, the noise, a step
    ξ   Cotangent[Coordinates]   the partials of a function of it: ``dF``

A point and a tangent add to a point; a covector becomes a tangent only through a metric
(``DiagonalMetric.sharp``).  Nothing here can be changed once made.

**One step** (``stepped``), with ``c`` and ``ε`` of ``Pace``: the E-step at the point
(``langevin.expectation``), the differential ``dF`` of the objective with its shares held
(``langevin.objective``), the metric ``G`` there (``langevin.metric``), and

    x ← R(x + u),      u = −c (dF)^# + ε c div G⁻¹ + √(2 ε c) G^{−1/2} ξ,

an Euler step of the diffusion that keeps ``exp(−F / ε)``; ``R`` (``retracted``) shifts the
logits of a level so that ``z = log w``.

**Whether the walk is at rest** (``unrest``).  Over a stretch of steps every coordinate is
moved by the sum of its drifts, ``D``, and by noise of the variance ``v = Σ 2 ε c / G``.
Where the walk samples its law the drift is of the size of the noise, and ``|D| / √v`` is of
the order of one however long the stretch; on its way somewhere it grows with the stretch.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from langevin import jx
from langevin.euclidean import LEAST_LOGIT, Coordinates, Level, Logits
from langevin.expectation import Expected, expected
from langevin.geometry import Frozen, Point, Tangent
from langevin.jx import Scalar
from langevin.metric import Fisher
from langevin.model import Model
from langevin.objective import Objective
from langevin.riemannian import differential
from langevin.search import PathSearch

__all__ = [
    "Pace",
    "Sway",
    "Walk",
    "begun",
    "moved",
    "rested",
    "retracted",
    "stepped",
    "traced",
    "unrest",
]


class Pace(Frozen):
    """How a step is taken."""

    caution: float | Scalar = 0.1
    """``c``: the time of a step.  Chosen, not derived: the result must not change when it is
    halved."""
    noise: float | Scalar = 1.0
    """``ε``: the law the dynamics keep is ``exp(−F / ε)``.  At 1 the posterior."""


class Sway(Frozen):
    """What the steps since ``rested`` have done to every coordinate."""

    drift: Tangent[Coordinates]
    """The sum of the drifts of the steps."""
    variance: Coordinates
    """The sum of the variances of their noise, ``Σ 2 ε c / G``."""


class Walk(Frozen):
    """Where the dynamics are."""

    point: Point[Coordinates]
    time: Scalar
    """``τ``: the time gone by, ``c`` a step."""
    sway: Sway


def begun(x: Point[Coordinates]) -> Walk:
    """The dynamics at ``x``, before any step."""
    still = x.value.zeros()
    dtype = x.value.levels.first.logits.value.dtype
    return Walk(x, jx.zeros((), dtype), Sway(Tangent(still), still))


def rested(walk: Walk) -> Walk:
    """``walk`` with its time and the drift and noise of its steps set to none."""
    return begun(walk.point)


def unrest(walk: Walk) -> Scalar:
    """The largest over the coordinates of the drift of the steps since ``rested`` in
    standard deviations of their noise; 0 for the coordinates without noise."""
    ratios = jx.tree_pair(
        lambda moved, variance: jnp.where(
            variance > 0, jnp.abs(moved) / jnp.sqrt(jnp.maximum(variance, 1e-37)), 0.0
        ),
        walk.sway.drift.value,
        walk.sway.variance,
    )
    return jnp.max(jnp.stack([jnp.max(leaf) for leaf in jx.tree_leaves(ratios)]))


def retracted(x: Point[Coordinates]) -> Point[Coordinates]:
    """The point with the logits of every level shifted so that ``z = log w``, and none left
    below ``LEAST_LOGIT``.  The weights of the point are as they were, but for those so
    held."""

    def shifted(given: Array) -> Array:
        return jnp.maximum(given - jx.logsumexp(given), LEAST_LOGIT)

    levels = tuple(
        Level(level.atoms, Logits(shifted(level.logits.value))) for level in x.value.levels
    )
    return Point(Coordinates(levels))


def moved(
    walk: Walk,
    model: Model,
    found: Expected,
    batch: Array,
    key: PRNGKeyArray,
    objective: Objective,
    pace: Pace,
    fisher: Fisher,
) -> Walk:
    """The walk moved by one step with the E-step ``found`` at its point held: the
    differential of the objective, the metric, and ``x ← R(x + u)`` (the top of this file)."""
    x = walk.point

    def held(coordinates: Coordinates) -> Scalar:
        return objective(coordinates, model, found, batch)

    xi = differential(held, x)[1]
    metric = fisher.at(x, model, found, batch, objective.priors)
    drift = (-pace.caution) * metric.sharp(xi) + (pace.noise * pace.caution) * metric.divergence()
    shake = jnp.sqrt(2.0 * pace.noise * pace.caution) * metric.noise(key)
    sway = Sway(
        walk.sway.drift + drift,
        walk.sway.variance + (2.0 * pace.noise * pace.caution) * metric.cometric(),
    )
    time = walk.time + jx.asarray(pace.caution, walk.time.dtype)
    return Walk(retracted(x + (drift + shake)), time, sway)


def stepped(
    walk: Walk,
    model: Model,
    batch: Array,
    key: PRNGKeyArray,
    objective: Objective,
    pace: Pace,
    search: PathSearch,
    fisher: Fisher,
) -> tuple[Walk, Scalar]:
    """One step on ``batch`` (the top of this file): the E-step at the point, then ``moved``.
    Also the potential at the point the step was taken from."""
    found = expected(walk.point, model, batch, search)
    after = moved(walk, model, found, batch, key, objective, pace, fisher)
    return after, objective.potential(walk.point, model, found)


def traced(
    walk: Walk,
    model: Model,
    batch: Array,
    key: PRNGKeyArray,
    objective: Objective,
    pace: Pace,
    search: PathSearch,
    steps: int,
    fisher: Fisher,
) -> tuple[Walk, Array]:
    """``steps`` steps on ``batch``, and the potential each was taken from, ``(steps,)``."""

    def advanced(present: Walk, step_key: PRNGKeyArray) -> tuple[Walk, Scalar]:
        return stepped(present, model, batch, step_key, objective, pace, search, fisher)

    return jx.scan(advanced, walk, jx.split_key(key, steps))
