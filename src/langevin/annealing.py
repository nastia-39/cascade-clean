"""A fit: the walk (``langevin.walk``) cooled from a hot ``t`` to a cold one.

Three loops, one inside the other,

    a block       ``Sampler.steps`` steps at one ``t``                        ``walk.traced``
    a settling    blocks at one ``t`` until the walk is at rest (``Settle``)  ``Sampler.settled``
    the cooling   a settling at every ``t`` of ``Cooling``, hot to cold       ``annealed``

A settling is one compiled loop: every array in it has a shape fixed by the data and the
coordinates, and ``t`` is a number of the model, so it is compiled once for a fit.  The cooling
is not compiled: ``annealed`` hands each ``Stage`` to whoever reports or scores it, and they may
stop it (``Best``).

**At rest.**  ``t`` is lowered when, over a block, the mean potential fell by no more than
``Settle.fall`` and no coordinate was moved by the drift by more than ``Settle.rest`` standard
deviations of its noise (``walk.unrest``).  Both are chosen, not derived.

**The data at ``t``** (``Heated``).  The walk at ``t`` may see the data as data of the law at
``t`` (``Observation.noised``): for a Gaussian with noise of the variance ``t − σ²`` added, the
same heat flow as the kernel.  One draw per datum is kept for the whole fit.

**The pace of a temperature** (``Stride``).  ``c`` may be chosen at every temperature from how
stiff the function is where the walk arrives (``langevin.stiffness``), ``c = κ · 2 / λ``, and
held for that temperature; the walk is then given the same time ``c × steps`` at every
temperature, in whole blocks and no more than ``Settle.most`` of them, with no test of rest.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from langevin import jx
from langevin.expectation import expected
from langevin.geometry import Frozen
from langevin.jx import Scalar
from langevin.metric import Diagonal, Fisher
from langevin.model import Model
from langevin.objective import Objective
from langevin.observation import Observation
from langevin.search import PathSearch
from langevin.stiffness import stiffest
from langevin.walk import Pace, Walk, rested, traced, unrest

__all__ = [
    "Best",
    "Cooling",
    "Heated",
    "Sampler",
    "Settle",
    "Settling",
    "Stage",
    "Stride",
    "annealed",
]


# ---------------------------------------------------------------------- at one temperature
class Settle(Frozen):
    """When a walk is at rest at a temperature."""

    fall: float | Scalar = 0.1
    """Nats: a block whose mean potential is below that of the block before by no more than
    this may be the last."""
    rest: float | Scalar = 4.0
    """And the last it is, if its ``unrest`` is no more than this."""
    most: int | Scalar = 200
    """The blocks to take at most."""


class Settling(Frozen):
    """A walk as far as it has settled at a temperature."""

    walk: Walk
    """Where it is, with no time gone by (``walk.rested``)."""
    blocks: Array
    """The blocks taken."""
    potential: Scalar
    """The mean over the last block of the potential its steps were taken from (infinite
    before the first)."""
    fell: Scalar
    """How far that is below the mean of the block before (infinite for the first)."""
    unrest: Scalar
    """``walk.unrest`` of the last block."""

    @classmethod
    def at(cls, walk: Walk) -> Settling:
        """No block taken."""
        endless = jx.zeros((), walk.time.dtype) + jnp.inf
        return cls(rested(walk), jx.zeros((), int), endless, endless, jx.zeros((), walk.time.dtype))

    @property
    def finite(self) -> Array:
        """Whether the potential of every step taken was a number."""
        return (self.blocks == 0) | jnp.isfinite(self.potential)

    def settled(self, rule: Settle) -> Array:
        """Whether the walk is at rest."""
        return (self.fell <= rule.fall) & (self.unrest <= rule.rest)

    def unfinished(self, rule: Settle) -> Array:
        """Whether a further block is to be taken."""
        return self.finite & ~self.settled(rule) & (self.blocks < rule.most)


class Sampler(Frozen):
    """What every step of a fit is taken with."""

    objective: Objective
    pace: Pace
    search: PathSearch
    steps: int
    """The steps of a block."""
    fisher: Fisher = Diagonal()
    """The metric of a step."""

    def settled(
        self, walk: Walk, model: Model, batch: Array, key: PRNGKeyArray, rule: Settle
    ) -> Settling:
        """``walk`` taken on at the temperature of ``model``, block by block, until it is at
        rest by ``rule``, or ``rule.most`` blocks are taken, or the potential is no number.
        One compiled loop."""

        def advanced(present: Settling) -> Settling:
            walk, trace = traced(
                present.walk,
                model,
                batch,
                jx.fold_key(key, present.blocks),
                self.objective,
                self.pace,
                self.search,
                self.steps,
                self.fisher,
            )
            potential = trace[0] + jnp.mean(trace - trace[0])
            return Settling(
                rested(walk),
                present.blocks + 1,
                potential,
                present.potential - potential,
                unrest(walk),
            )

        return jx.while_loop(lambda present: present.unfinished(rule), advanced, Settling.at(walk))


# ------------------------------------------------------------------------------ the cooling
class Cooling(Frozen):
    """The temperatures of a fit: ``t`` falls from ``hot`` by ``Δ log t = step · log 4``
    (ALGORITHM.md §7.3) for as long as it is above ``cold``, and the last is ``cold``."""

    hot: float
    cold: float
    step: float = 1.0 / 8.0

    def temperatures(self) -> tuple[float, ...]:
        """Hot to cold."""
        drop = self.step * math.log(4.0)
        count = max(0, math.ceil(math.log(self.hot / self.cold) / drop))
        return (*(self.hot * math.exp(-drop * index) for index in range(count)), self.cold)


class Heated(Frozen):
    """The data as the walk sees them at a temperature."""

    data: Array
    """``(N, d)``, as they are: seen so at ``cold``."""
    draw: Array | None
    """What the data of every temperature are made from (``Observation.drawn``), one draw
    per datum; ``None``: the data are seen as they are at every temperature."""
    cold: float
    """The temperature of the law the data have: ``σ²`` for a Gaussian.  0 where that is not
    known: the noise added at ``t`` then has the variance ``t``."""
    seen: Observation
    """The law the data are made data of; its own temperature is not read."""

    def at(self, temperature: float) -> Array:
        """The data as data of the law at ``temperature``: as they are at ``cold`` and
        below."""
        if self.draw is None or temperature <= self.cold:
            return self.data
        return self.seen.at(temperature).noised(self.data, self.draw, self.cold)


class Stride(Frozen):
    """The pace and the length of a settling chosen at every temperature (the top of this
    file).  All four are chosen, not derived."""

    share: float
    """``κ``: ``c = κ · 2 / λ``, ``λ`` the stiffness where the walk arrives; a step is stable
    below ``κ = 1``."""
    most: float
    """``c`` at most."""
    time: float
    """``c × steps`` at every temperature; the steps are whole blocks, so it is at least this."""
    products: int = 12
    """The steps of Lanczos ``λ`` is found by."""

    def pace(self, stiffness: float, noise: float | Scalar) -> Pace:
        """The pace where the stiffness is ``stiffness``."""
        caution = min(self.share * 2.0 / stiffness, self.most) if stiffness > 0 else self.most
        return Pace(caution, noise)

    def blocks(self, pace: Pace, steps: int, most: int) -> int:
        """The blocks of ``steps`` steps that take the time of a temperature at ``pace``, and
        no more than ``most``: where the function is so stiff that the time would take more,
        the temperature gets less than its time."""
        return min(most, max(1, math.ceil(self.time / (float(pace.caution) * steps) - 1e-9)))


class Stage(Frozen):
    """A walk settled at one temperature of a cooling."""

    temperature: float
    model: Model
    """The model at that temperature."""
    batch: Array
    """The data the walk saw there."""
    settling: Settling
    taken: int
    """The steps taken in all, at this temperature and those before."""
    pace: Pace
    """The pace of its steps."""


def annealed(
    sampler: Sampler,
    walk: Walk,
    model: Model,
    heated: Heated,
    cooling: Cooling,
    rule: Settle,
    key: PRNGKeyArray,
    stride: Stride | None = None,
) -> Iterator[Stage]:
    """``walk`` settled at every temperature of ``cooling`` in turn, each from where the one
    before left it.  With ``stride`` the pace of each temperature is chosen there, and the
    walk is given its time, in no more than ``rule.most`` blocks, and not tested for rest
    (``rule.fall`` is not read).  Raises ``FloatingPointError`` where the potential is no number."""

    def settled(
        walk: Walk, model: Model, batch: Array, key: PRNGKeyArray, rule: Settle, pace: Pace
    ) -> Settling:
        return replace(sampler, pace=pace).settled(walk, model, batch, key, rule)

    def stiffness(walk: Walk, model: Model, batch: Array, key: PRNGKeyArray) -> Scalar:
        assert stride is not None
        found = expected(walk.point, model, batch, sampler.search)
        return stiffest(
            walk.point,
            model,
            found,
            batch,
            sampler.objective,
            sampler.fisher,
            key,
            stride.products,
        )

    settle = jx.compiled(settled)  # the sampler is closed over: all but its pace are constants
    measured = jx.compiled(stiffness)
    temperatures = cooling.temperatures()
    keys = jx.split_key(key, len(temperatures))
    taken = 0
    for index, temperature in enumerate(temperatures):
        batch, model = heated.at(temperature), model.at(jx.asarray(temperature, model.dtype))
        pace, at = sampler.pace, rule
        if stride is not None:
            probe = jx.fold_key(keys[index], 1)
            pace = stride.pace(float(measured(walk, model, batch, probe)), sampler.pace.noise)
            at = Settle(-math.inf, rule.rest, stride.blocks(pace, sampler.steps, int(rule.most)))
        dtype = model.dtype
        held = Pace(jx.asarray(pace.caution, dtype), jx.asarray(pace.noise, dtype))
        settling = settle(walk, model, batch, keys[index], at, held)
        if not bool(settling.finite):
            raise FloatingPointError(f"the potential is not finite at t = {temperature:.3g}")
        walk, taken = settling.walk, taken + int(settling.blocks) * sampler.steps
        yield Stage(temperature, model, batch, settling, taken, pace)


# -------------------------------------------------------------------------- when to stop it
class Best(Frozen):
    """The stage of a cooling with the least score so far."""

    score: float
    stage: Stage | None
    """``None``: no stage has been scored."""
    worse: int
    """The stages scored since, none of them below it."""

    @classmethod
    def none(cls) -> Best:
        return cls(math.inf, None, 0)

    def given(self, stage: Stage, score: float) -> Best:
        """With ``stage``, of the score ``score``, scored too."""
        if score < self.score:
            return Best(score, stage, 0)
        return Best(self.score, self.stage, self.worse + 1)

    def spent(self, patience: int) -> bool:
        """Whether ``patience`` stages in a row have scored no better than the best."""
        return self.stage is not None and self.worse >= patience
