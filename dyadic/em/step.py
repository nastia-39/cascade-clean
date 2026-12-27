"""One step of a fit, whole:

    the E-step     the moments of the atoms at the point     ``Step.expectation``
    the aim        where a whole step takes them             ``Aim.best``

and the atoms go the part ``c`` of the way from the point to there, along the straight line
in their coordinates:

    θ  ←  θ + c (θ* − θ)

For a cascade (``dyadic.em.blocks``) ``θ*`` is every atom moved by its own block.  The time
``c`` is fixed: no search along the way, no memory of earlier steps.  A step knows nothing of
when a fit is over; what it did is told in ``StepInfo`` for whoever decides that
(``dyadic.fit.settled``).

A step takes any point that has a way toward another (``Point``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, Self

import equinox as eqx
from jaxtyping import Array, Float, Int

from dyadic.numbers import zeros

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
        """Where a whole step from ``at`` ends."""
        ...

    def moved(self, at: P, after: P, moments: M, /) -> Float[Array, ""]:
        """The mass that went from an atom to another between ``at`` and ``after``, in
        data."""
        ...


class StepInfo(eqx.Module):
    """What a step found at the point it was taken from."""

    potential: Float[Array, ""]
    """``F`` there, up to a constant of the fit (``Aim.potential``)."""
    excess: Float[Array, ""]
    """``log q(y) + H`` a datum there, the mean over the data: the log-likelihood in excess
    of the entropy of the kernel (``dyadic.model.kernel``)."""
    moved: Float[Array, ""]
    """The mass the step took from an atom to another, in data (``Aim.moved``); nothing
    where no step was taken."""


class Step[P: Point, M: Told](eqx.Module):
    """The step of the top of this file."""

    expectation: Callable[[P], M]
    objective: Aim[P, M]
    pace: Float[Array, ""]
    """``c``: the time of a step, above 0 and no more than 1."""

    def __call__(self, at: P) -> tuple[P, StepInfo]:
        """The point after one step from ``at``, and what the step found there."""
        moments = self.expectation(at)
        after = at.toward(self.objective.best(at, moments), self.pace)
        return after, self.told(at, moments, self.objective.moved(at, after, moments))

    def told(self, at: P, moments: M, moved: Float[Array, ""]) -> StepInfo:
        """What the moments ``moments`` at ``at`` tell of the fit there, and of a step that
        moved the mass ``moved``."""
        potential = self.objective.potential(at, moments)
        return StepInfo(potential, moments.excess / moments.count, moved)

    @eqx.filter_jit
    def found(self, at: P) -> StepInfo:
        """What a step from ``at`` would find there, no step taken: the fit as it is begun."""
        return self.told(at, self.expectation(at), zeros())
