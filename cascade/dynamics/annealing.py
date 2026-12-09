"""A fit: steps (``cascade.dynamics.em_step``) at temperatures cooled from a hot ``t`` to a
cold one.

``Annealing`` is the whole of the rule, a step at a time, for a loop that takes the steps
itself (``cascade.loop``): which temperature a step is taken at, its key, whether the point is
then scored, and when the fit is over.

**The temperatures** (``Cooling``).  ``t`` falls from ``hot`` by a fixed factor and ends at
``cold``.

**At rest** (``Rest``, ``Sway``).  The steps at a temperature are taken in blocks, and ``t`` is
lowered at the end of a block whose mean potential fell by no more than ``Rest.fall`` below
that of the block before, and over which no coordinate was moved by the drift by more than
``Rest.within`` standard deviations of its noise.

Over a stretch of steps every coordinate is moved by the sum
of its drifts, ``D``, and by noise of the variance ``v = Σ 2 ε c / G``.  Where the steps sample
their law the drift is of the size of the noise, and ``|D| / √v`` is of the order of one
however long the stretch; on the way somewhere it grows with the stretch.

**The data at ``t``.**  A step at ``t`` sees the data as data of the law at ``t``
(``Model.noised``, ``cascade.density.model``).
"""

from __future__ import annotations

import math
from dataclasses import replace

import jax.numpy as jnp
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point, Tangent
from cascade.base.jx import Count, Flag, Scalar
from cascade.density.euclidean import Coordinates
from cascade.density.evaluation import EvalInfo
from cascade.dynamics.em_step import EMStepInfo

__all__ = ["Annealing", "Cooling", "Rest", "Scored", "Stay", "Sway"]


# ------------------------------------------------------------------------------ the cooling
class Cooling(Frozen):
    """The temperatures of a fit: ``t`` falls from ``hot`` by ``Δ log t = step · log 4``
    (ALGORITHM.md §7.3) for as long as it is above ``cold``, and the last is ``cold``."""

    hot: float
    cold: float
    step: float = 1.0 / 8.0

    @property
    def last(self) -> Count:
        """``k`` of the last temperature, ``cold``."""
        fall = self.step * math.log(4.0)
        return jnp.maximum(0, jnp.ceil(jnp.log(self.hot / self.cold) / fall)).astype(int)

    def at(self, index: Count) -> Scalar:
        """``t_k`` for ``k = index``: ``hot`` for 0, falling, and ``cold`` from the last on."""
        falling = self.hot * jnp.exp(-self.step * math.log(4.0) * index)
        return jnp.where(index < self.last, falling, self.cold)


# ---------------------------------------------------------------------------------- at rest
class Rest(Frozen):
    """When a walk is at rest at a temperature: its steps there are taken in blocks, and it
    is at rest at the end of a block that fell little and swayed little.  All four are
    chosen, not derived."""

    fall: float = 0.1
    """Nats: a block whose mean potential is below that of the block before by no more than
    this may be the last.  The first block at a temperature has none before it, and is
    never the last for this."""
    within: float = 4.0
    """And the last it is, where over it no coordinate was moved by the drift by more than
    this many standard deviations of its noise (``Sway.unrest``)."""
    block: int = 200
    """The steps of a block."""
    most: int = 200
    """The blocks at a temperature at most, whatever the fall and the drift."""

    def ended(self, stay: Stay) -> Flag:
        """Whether the last step of ``stay`` was the last of a block."""
        return stay.since % self.block == 0

    def reached(self, stay: Stay) -> Flag:
        """Whether the walk of ``stay`` is at rest."""
        calm = (stay.fell(self.block) <= self.fall) & (stay.sway.unrest <= self.within)
        return self.ended(stay) & (calm | (stay.since >= self.most * self.block))


class Sway(Frozen):
    """What the steps taken at a temperature have done to every coordinate."""

    drift: Tangent[Coordinates]
    """The sum of the drifts of the steps."""
    variance: Coordinates
    """The sum of the variances of their noise, ``Σ 2 ε c / G``."""

    @classmethod
    def none(cls, x: Point[Coordinates]) -> Sway:
        """Of no step, at ``x``."""
        still = x.value.zeros()
        return cls(Tangent(still), still)

    def after(self, info: EMStepInfo) -> Sway:
        """With the step that did ``info`` taken too."""
        return Sway(self.drift + info.drift, self.variance + info.variance)

    @property
    def unrest(self) -> Scalar:
        """The largest over the coordinates of the drift in standard deviations of the
        noise, ``|D| / √v``; 0 for the coordinates without noise."""
        ratios = jx.tree_pair(
            lambda moved, variance: jnp.where(
                variance > 0, jnp.abs(moved) / jnp.sqrt(jnp.maximum(variance, 1e-37)), 0.0
            ),
            self.drift.value,
            self.variance,
        )
        return jnp.max(jnp.stack([jnp.max(leaf) for leaf in jx.tree_leaves(ratios)]))


class Stay(Frozen):
    """A walk at one temperature of a cooling."""

    index: Count
    """``k``: the temperature is ``t_k``."""
    since: Count
    """The steps taken there."""
    sway: Sway
    """What the steps of the present block did to every coordinate."""
    first: Scalar
    """The potential the first step of the present block was taken from."""
    above: Scalar
    """The sum over the steps of the block of their potentials less ``first``: the mean of
    the block is ``first + above / steps``, to the precision of the differences."""
    before: Scalar
    """The mean potential of the block before (infinite in the first block there)."""

    @classmethod
    def arrived(cls, x: Point[Coordinates], index: Count) -> Stay:
        """At ``t_index``, before any step there, for a walk at ``x``."""
        none = jx.zeros((), x.value.levels.first.logits.value.dtype)
        return cls(index, jx.zeros((), int), Sway.none(x), none + jnp.inf, none, none + jnp.inf)

    def after(self, info: EMStepInfo) -> Stay:
        """With the step that did ``info`` taken too."""
        opens = jnp.isinf(self.first)
        first = jnp.where(opens, info.potential, self.first)
        above = jnp.where(opens, 0.0, self.above + info.potential - first)
        return replace(
            self, since=self.since + 1, sway=self.sway.after(info), first=first, above=above
        )

    def mean(self, block: int) -> Scalar:
        """The mean potential of the present block, of ``block`` steps."""
        return self.first + self.above / block

    def fell(self, block: int) -> Scalar:
        """How far that is below the mean of the block before."""
        return self.before - self.mean(block)

    def turned(self, block: int) -> Stay:
        """At the same temperature with the present block, of ``block`` steps, ended: the
        next has no step yet."""
        return replace(
            self,
            sway=jx.tree_zeros_like(self.sway),
            first=self.first + jnp.inf,
            above=0.0 * self.above,
            before=self.mean(block),
        )

    def onward(self) -> Stay:
        """At the next temperature, before any step there."""
        return replace(
            self.turned(1),
            index=self.index + 1,
            since=jx.tree_zeros_like(self.since),
            before=self.before + jnp.inf,
        )


# ------------------------------------------------------------------------- the whole of it
class Scored(Frozen):
    """The scores of a fit on held-out data, the less the better, one a temperature."""

    best: Scalar
    """The least so far (infinite before the first)."""
    worse: Count
    """The temperatures scored since, none of them below it."""

    @classmethod
    def none(cls, dtype: jx.DTypeLike) -> Scored:
        """Before any score."""
        return cls(jx.zeros((), dtype) + jnp.inf, jx.zeros((), int))

    def given(self, evaluated: EvalInfo) -> Scored:
        """With the score of ``evaluated`` too."""
        better = evaluated.score < self.best
        return Scored(
            jnp.where(better, evaluated.score, self.best), jnp.where(better, 0, self.worse + 1)
        )


class Annealing(Frozen):
    """Where a fit is in its cooling, and all of the rule that moves it on: the temperature
    of the next step, when the walk is at rest there, and when the fit is over.  It holds no
    point: it is told what every step did (``EMStepInfo``) and, where it asks
    (``evaluates``), how the point scores on held-out data (``EvalInfo``).

    **The temperatures** are those of ``cooling``, hot to cold.  **At rest** is ``rest``,
    asked at every step; ``k`` is then raised.  **Over**: the walk came to rest at the cold
    temperature; or the score has been no better than its best for ``patience``
    temperatures in a row (0: never for that)."""

    cooling: Cooling
    rest: Rest
    patience: int
    seed: PRNGKeyArray
    """What the key of every step is made from."""
    taken: Count
    """The steps taken in all."""
    stay: Stay
    scored: Scored

    @classmethod
    def begun(
        cls,
        x: Point[Coordinates],
        key: PRNGKeyArray,
        cooling: Cooling,
        rest: Rest,
        patience: int,
    ) -> Annealing:
        """Before any step, for a walk from ``x``."""
        scored = Scored.none(x.value.levels.first.logits.value.dtype)
        stay = Stay.arrived(x, jx.zeros((), int))
        return cls(cooling, rest, patience, key, jx.zeros((), int), stay, scored)

    @property
    @jx.compiled
    def t(self) -> Scalar:
        """``t_k``, the temperature of the next step."""
        return self.cooling.at(self.stay.index).astype(self.scored.best.dtype)

    @property
    @jx.compiled
    def key(self) -> PRNGKeyArray:
        """The key of the next step."""
        return jx.fold_key(self.seed, self.taken)

    @property
    @jx.compiled
    def unfinished(self) -> Flag:
        """Whether a further step is to be taken."""
        spent = (self.patience > 0) & (self.scored.worse >= self.patience)
        return (self.stay.index <= self.cooling.last) & ~spent

    @jx.compiled
    def evaluates(self, info: EMStepInfo) -> Flag:
        """Whether the step that did ``info`` brings the walk to rest at ``t_k``: the point
        after it is then to be scored, for ``next``."""
        return self.rest.reached(self.stay.after(info))

    @jx.compiled
    def next(self, info: EMStepInfo, evaluated: EvalInfo) -> Annealing:
        """After the step that did ``info``; ``evaluated`` is the score of the point after
        it on held-out data, and is read only where ``evaluates(info)``."""
        stay = self.stay.after(info)
        rested = self.rest.reached(stay)
        further = jx.tree_where(self.rest.ended(stay), stay.turned(self.rest.block), stay)
        return replace(
            self,
            taken=self.taken + 1,
            stay=jx.tree_where(rested, stay.onward(), further),
            scored=jx.tree_where(rested, self.scored.given(evaluated), self.scored),
        )


# ---------------------------------------------------------------------- at one temperature
