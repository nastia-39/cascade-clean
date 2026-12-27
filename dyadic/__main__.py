"""A fit of a drawn scene:

    python -m dyadic --name "why" --k 20 --d 10 --levels 3 --stages 3

draws a truth from the prior and its data (``dyadic.scene.target``), fits a cascade to them a
level at a time, and keeps a row every so many steps with how far the fit then is from the
truth (``dyadic.scene.score``), in the store the board reads or in a folder
(``dyadic.record``).

**Level by level.**  The fit begins as the cascade of no level.  The level 0 is opened at a
draw of atoms of one mass, every coefficient ``N(0, 1)`` (``Level.drawn``), and steps are taken
(``dyadic.em.paths``, ``dyadic.em.blocks``) until that fit is over (``dyadic.fit.loop``);
then, with ``--stages`` above 1, the level 1 is opened and steps are taken on both, and so
on.  Every level of the fit before stays as it ended and keeps moving.  The fit of the levels
``0 … i`` is under its own kernel (``dyadic.given``), wide enough for the level ``i`` to be
seen and the level after it not.
``--levels`` says how many levels the truth has.

**After the last level.**  With ``--after`` above 0 the fit goes on once its last level is
settled: no level is opened, and steps are taken on every level under the kernel a level
more would have had, a quarter of the one before or near it, as many times as ``--after``
says.  The kernel of a level's own fit is wide, and under it the prior holds the
coefficients of the level short of what the data say; the levels before the last are let go
by the fits of the levels after them, and the last by these.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import jax

from cascade.record.store import Store
from dyadic.em.blocks import Blocks
from dyadic.em.paths import Chosen, PathMoments
from dyadic.em.step import Step
from dyadic.fit.loop import Fit, Kept
from dyadic.fit.settled import Settled
from dyadic.given import Given
from dyadic.model.cascade import Cascade
from dyadic.model.level import Level
from dyadic.numbers import real
from dyadic.record import Lines, Recorder, Row, Stored
from dyadic.scene.score import Arrived, Score
from dyadic.scene.target import Scene
from dyadic.settings import Settings


def recorder(settings: Settings, scene: Scene, given: Given) -> Recorder:
    """What keeps the fit of ``settings``: the store, or a folder of its own."""
    if settings.record == "store":
        return Stored.opened(Store.default(), settings, scene, given)
    named = f"{time.strftime('%Y%m%d-%H%M%S')}-s{settings.seed}-f{settings.start_seed}"
    folder = Path(settings.out) if settings.out else Path("runs") / "dyadic" / named
    return Lines.opened(folder, {**settings.told, **given.told})


def followed(
    fit: Fit[Cascade, PathMoments],
    start: Cascade,
    told: Callable[[Kept[Cascade]], Row],
    record: Recorder,
    last: bool,
) -> Kept[Cascade]:
    """The fit ``fit`` from ``start`` to its end, every step that is kept told by ``told``
    and kept in ``record``; the fit is the last of the run where ``last``.  The step it
    ended at.

    The start is kept first, as the step 0 of the fit: the draw the level is begun at, with
    what a step finds there."""
    begun = Kept(0, start, fit.step.found(start), False, False)
    record.row(row := told(begun), start)
    print(json.dumps(row.told), flush=True)
    for kept in fit.kept(start):
        row = told(kept)
        record.row(row, kept.particles)
        print(json.dumps(row.told), flush=True)
        if kept.over:
            print("settled" if kept.settled else "out of steps", flush=True)
            if last:
                record.finished(row, kept.particles, kept.settled)
            return kept
    raise RuntimeError("a fit ends at a step that is over")


def staged(
    settings: Settings,
    scene: Scene,
    given: Given,
    record: Recorder,
    at: Cascade,
    taken: int,
    stage: int,
) -> tuple[Cascade, int]:
    """The fit of the stage ``stage`` from ``at``, until it is over.  A stage that has a
    level of its own opens it at a draw of the prior; one after the last level opens none
    and goes on from ``at`` under the kernel of the stage.  Every level moves.  ``taken``
    are the steps of the fits before; the cascade it ended at, and the steps taken by then."""
    count, budget = settings.count, settings.budget
    of_logits, of_moves = at.of_logits, at.of_moves
    opens = stage < settings.stages
    level = stage if opens else settings.stages - 1
    kernels = (*given.kernels[:level], given.kernels[stage])
    kernel = kernels[-1]
    key = jax.random.fold_in(jax.random.key(settings.start_seed), level)
    seen = Chosen.within(scene.data, kernels, settings.prefixes, count, of_logits, of_moves, budget)
    fit = Fit(
        Step(seen, Blocks(real(settings.concentration)), real(settings.pace)),
        Settled(settings.window, settings.fall, settings.most, settings.still * settings.n),
        settings.every,
    )
    through = Score.through(scene, kernels, settings.prefixes, count, of_logits, of_moves, budget)
    arrived = Arrived.of(scene, kernels, settings.prefixes, count, of_logits, of_moves, budget)
    entropy, variance = kernel.entropy(settings.d), float(kernel.variance)

    def told(kept: Kept[Cascade]) -> Row:
        return Row(
            taken + kept.step,
            variance,
            entropy - float(kept.info.excess),
            float(kept.info.potential),
            through.nll(kept.particles),
            through.truth,
            int(arrived.found(kept.particles)),
            level,
        )

    start = at.opened(Level.drawn(key, count, of_logits, of_moves)) if opens else at
    last = followed(fit, start, told, record, stage == settings.stages + settings.after - 1)
    return last.particles, taken + last.step


def main() -> None:
    settings = Settings.parsed()
    of_logits, of_moves = settings.of_logits, settings.of_moves
    scene = Scene.drawn(
        jax.random.key(settings.seed),
        settings.k,
        settings.d,
        settings.n,
        settings.held,
        settings.sigma,
        settings.levels,
        of_logits,
        of_moves,
    )
    given = Given.of(settings)
    with recorder(settings, scene, given) as record:
        print(json.dumps({"given": given.told}), flush=True)
        at, taken = Cascade.none(of_logits, of_moves), 0
        for stage in range(settings.stages + settings.after):
            at, taken = staged(settings, scene, given, record, at, taken, stage)


if __name__ == "__main__":
    main()
