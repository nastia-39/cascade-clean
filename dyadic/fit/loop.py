"""A fit: steps (``dyadic.em.step``) until the fit is over (``dyadic.fit.settled``).

The steps are taken on the device, in one compiled loop, until one is due to be kept or the
fit is over (``Fit.until_due``): the script is entered once a row, not once a step.  What is
done with a pass that is kept is not decided here: ``Fit.kept`` hands each to whoever goes
through them, and ``Fit.run`` goes through them all for the last.

A fit is a function of where it starts and of nothing else that changes: the same ``Fit``
may be run from many starts, or on one level after another.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import equinox as eqx
import jax
from jaxtyping import Array, Bool

from dyadic.em.step import Point, Step, StepInfo, Told
from dyadic.fit.settled import Progress, Settled

__all__ = ["Fit", "Kept"]

type Passed[P] = tuple[P, Progress, StepInfo]
"""The point and the progress after a step, and what the step found."""


@dataclass(frozen=True)
class Kept[P]:
    """A step of a fit that is kept."""

    step: int
    """The steps taken, this one among them."""
    particles: P
    """The point after it: the particles of a level, or the cascade of two."""
    info: StepInfo
    """What it found at the point it was taken from."""
    over: bool
    """Whether it is the last of the fit."""
    settled: bool
    """Whether the fit is settled after it (``Settled.reached``); a fit that is over and not
    settled ran out of steps."""


class Fit[P: Point, M: Told](eqx.Module):
    """What every step of a fit is taken with."""

    step: Step[P, M]
    settled: Settled
    every: int
    """A step in this many is kept, and the last."""

    def passed(self, at: P, progress: Progress) -> Passed[P]:
        """One step from ``at``."""
        after, info = self.step(at)
        return after, progress.after(info), info

    @eqx.filter_jit
    def until_due(self, at: P, progress: Progress) -> Passed[P]:
        """Steps from ``at``, one at least, until one is due to be kept or the fit is over."""

        def unkept(carried: Passed[P]) -> Bool[Array, ""]:
            progress = carried[1]
            return ~self.settled.over(progress) & (progress.taken % self.every != 0)

        def again(carried: Passed[P]) -> Passed[P]:
            return self.passed(carried[0], carried[1])

        return jax.lax.while_loop(unkept, again, self.passed(at, progress))

    def kept(self, start: P) -> Iterator[Kept[P]]:
        """The steps of the fit from ``start`` that are kept, as they are taken."""
        at, progress, over = start, self.settled.begun(), False
        while not over:
            at, progress, info = self.until_due(at, progress)
            over = bool(self.settled.over(progress))
            yield Kept(int(progress.taken), at, info, over, bool(self.settled.reached(progress)))

    def run(self, start: P) -> Kept[P]:
        """The last step of the fit from ``start``."""
        *_, last = self.kept(start)
        return last
