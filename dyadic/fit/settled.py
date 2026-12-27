"""When a fit is over.

A fit is settled once, over the last ``window`` steps, its log-likelihood a datum has risen by
less than ``fall`` and less than ``still`` data of mass have gone from an atom to another;
and it is over when it is settled, or has taken ``most`` steps.  The log-likelihood does not
change while copies of an atom trade their mass, so it is not asked alone.  The four numbers
are chosen, not derived.

``Progress`` is what of a fit the rule reads: how many steps were taken, and the
log-likelihood a datum and the mass moved that each of the last few found.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from dyadic.em.step import StepInfo
from dyadic.numbers import whole, zeros

__all__ = ["Progress", "Settled"]


class Progress(eqx.Module):
    """How far a fit has come."""

    taken: Int[Array, ""]
    """The steps taken."""
    recent: Float[Array, " W"]
    """``StepInfo.excess`` of the last ``W`` steps, the step ``k`` at the place ``k mod W``."""

    moved: Float[Array, " W"]
    """``StepInfo.moved`` of the same steps."""

    def after(self, info: StepInfo) -> Progress:
        """With the step that found ``info`` taken too."""
        place = self.taken % self.recent.shape[0]
        return Progress(
            self.taken + 1,
            self.recent.at[place].set(info.excess),
            self.moved.at[place].set(info.moved),
        )

    @property
    def latest(self) -> Float[Array, ""]:
        """What the last step found."""
        return self.recent[(self.taken - 1) % self.recent.shape[0]]

    @property
    def earliest(self) -> Float[Array, ""]:
        """What the earliest step still held found: ``W − 1`` steps before the last, once
        ``W`` were taken."""
        return self.recent[self.taken % self.recent.shape[0]]


class Settled(eqx.Module):
    """The rule of the top of this file."""

    window: int = 50
    fall: float = 1e-3
    """Nats a datum."""
    most: int = 5000
    still: float = 1.0
    """Data of mass."""

    def begun(self) -> Progress:
        """Before any step."""
        return Progress(whole(0), zeros(self.window + 1), zeros(self.window + 1))

    def reached(self, progress: Progress) -> Bool[Array, ""]:
        """Whether the fit is settled."""
        risen = progress.latest - progress.earliest
        still = jnp.sum(progress.moved) < self.still
        return (progress.taken > self.window) & (risen < self.fall) & still

    def over(self, progress: Progress) -> Bool[Array, ""]:
        """Whether no further step is to be taken."""
        return self.reached(progress) | (progress.taken >= self.most)
