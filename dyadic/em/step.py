"""One step of a fit, whole:

    the E-step     the moments of the atoms at the point     ``Step.expectation``
    the M-step     the atoms that are best for them          ``Aim.best``

and the atoms go the part ``c`` of the way from the point to the best, along the straight
line in their coordinates, what an atom is and the logit of its weight:

    x_j  ←  x_j + c (x*_j − x_j)
    z_j  ←  z_j + c (z*_j − z_j)        the weights:  w_j  ←  w_j (w*_j / w_j)^c  over their sum

For a fit of one level (``dyadic.em.objective``) it is at ``c = 1`` a step of EM, whole, and
for every ``c`` from 0 to 1 the potential does not rise.  For a fit of two levels the best is
that of every atom apart (``dyadic.em.blocks``).  The time ``c`` is fixed: no search along the
way, no memory of earlier steps.  A step knows nothing of when a fit is over; what it did is
told in ``StepInfo`` for whoever decides that (``dyadic.fit.settled``).

A step takes any point that has a way toward another (``Point``): the particles of one level,
the cascade of two.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, Self

import equinox as eqx
from jaxtyping import Array, Float, Int

__all__ = ["Aim", "Point", "Step", "StepInfo", "Told"]


class Point(Protocol):
    """Where a fit is: what has a straight way toward another of its kind."""

    def toward(self, to: Self, part: float | Float[Array, ""], /) -> Self:
        """The point the part ``part`` of the way to ``to``."""
        ...


class Told(Protocol):
    """What the moments at a point tell of the fit there."""

    @property
    def excess(self) -> Float[Array, ""]:
        """The log-likelihood of the data summed over, in excess of the entropy of the
        kernel."""
        ...

    @property
    def count(self) -> Int[Array, ""]:
        """The data summed over."""
        ...


class Aim[P, M](Protocol):
    """What a fit goes down, and toward what."""

    def potential(self, at: P, moments: M, /) -> Float[Array, ""]:
        """``F`` at ``at``, up to a constant of the fit."""
        ...

    def best(self, at: P, moments: M, /) -> P:
        """The M-step from ``at``."""
        ...


class StepInfo(eqx.Module):
    """What a step found at the point it was taken from."""

    potential: Float[Array, ""]
    """``F`` there, up to a constant of the fit (``Objective.potential``)."""
    excess: Float[Array, ""]
    """``log q(y) + H`` a datum there, the mean over the data: the log-likelihood in excess
    of the entropy of the kernel (``dyadic.model.kernel``)."""


class Step[P: Point, M: Told](eqx.Module):
    """The step of the top of this file."""

    expectation: Callable[[P], M]
    objective: Aim[P, M]
    pace: Float[Array, ""]
    """``c``: the time of a step, above 0 and no more than 1."""

    def __call__(self, at: P) -> tuple[P, StepInfo]:
        """The point after one step from ``at``, and what the step found there."""
        moments = self.expectation(at)
        info = StepInfo(self.objective.potential(at, moments), moments.excess / moments.count)
        return at.toward(self.objective.best(at, moments), self.pace), info
