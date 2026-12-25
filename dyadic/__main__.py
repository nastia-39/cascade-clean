"""A fit of a drawn scene:

    python -m dyadic --name "why" --k 20 --d 10

draws a truth and its data (``dyadic.scene.target``), starts the particles of the level 0
(``dyadic.scene.start``), takes steps until the fit is over (``dyadic.fit.loop``), and keeps
a row every so many steps with how far the fit then is from the truth
(``dyadic.scene.score``), in the store the board reads or in a folder (``dyadic.record``).

**Level by level.**  With ``--stages`` above 1 the fit goes on once the level 0 is over: the
maps of the level 1 are begun (``Maps.drawn``), and steps are taken on both levels
(``dyadic.em.paths``, ``dyadic.em.blocks``) until that fit is over too; then the level 2,
and so on.  Every level of the fit before stays as it ended and keeps moving.  With
``--theta2`` the kernel of every fit and the priors come of the lengths of the data
(``dyadic.given``).  ``--levels`` draws a truth of several levels.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import jax

from cascade.record.store import Store
from dyadic.data import Batches
from dyadic.em.blocks import Blocks
from dyadic.em.expectation import Direct
from dyadic.em.objective import Objective
from dyadic.em.paths import Chosen
from dyadic.em.step import Step, Told
from dyadic.fit.loop import Fit, Kept
from dyadic.fit.settled import Settled
from dyadic.given import Given
from dyadic.model.cascade import Cascade
from dyadic.model.maps import Maps
from dyadic.model.particles import Particles
from dyadic.numbers import real
from dyadic.record import Lines, Recorder, Row, Stored
from dyadic.scene.score import Arrived, Recovery, Score
from dyadic.scene.target import Scene
from dyadic.settings import Settings


def recorder(settings: Settings, scene: Scene, given: Given) -> Recorder:
    """What keeps the fit of ``settings``: the store, or a folder of its own."""
    if settings.record == "store":
        return Stored.opened(Store.default(), settings, scene, given)
    named = f"{time.strftime('%Y%m%d-%H%M%S')}-s{settings.seed}-f{settings.start_seed}"
    folder = Path(settings.out) if settings.out else Path("runs") / "dyadic" / named
    return Lines.opened(folder, {**settings.told, **given.told})


def followed[P: (Particles, Cascade), M: Told](
    fit: Fit[P, M], start: P, told: Callable[[Kept[P]], Row], record: Recorder, last: bool
) -> Kept[P]:
    """The fit ``fit`` from ``start`` to its end, every step that is kept told by ``told``
    and kept in ``record``; the fit is the last of the run where ``last``.  The step it
    ended at."""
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


def rule(settings: Settings) -> Settled:
    """When a fit of ``settings`` is over."""
    return Settled(settings.window, settings.fall, settings.most)


def deeper(
    settings: Settings,
    scene: Scene,
    given: Given,
    record: Recorder,
    at: Cascade,
    taken: int,
) -> tuple[Cascade, int]:
    """The cascade ``at`` with one level more, fitted until that fit is over: the maps of
    the level are begun at a draw, and every level moves.  ``taken`` are the steps of the
    fits before; the cascade it ended at, and the steps taken by then."""
    level, count, budget, wide = at.depth + 1, settings.count, settings.budget, settings.d
    kernels = given.kernels[: level + 1]
    kernel = kernels[-1]
    key = jax.random.fold_in(jax.random.key(settings.start_seed), level)
    fit = Fit(
        Step(
            Chosen.within(scene.data, kernels, settings.prefixes, count, budget),
            Blocks(kernel, given.of_shifts, given.of_maps),
            real(settings.pace),
        ),
        rule(settings),
        settings.every,
    )
    through = Score.through(scene, kernels, settings.prefixes, count, budget)
    arrived = Arrived.of(scene, kernels, settings.prefixes, count, budget)
    entropy, variance = kernel.entropy(wide), float(kernel.variance)

    def told(kept: Kept[Cascade]) -> Row:
        return Row(
            taken + kept.step,
            variance,
            entropy - float(kept.info.excess),
            float(kept.info.potential),
            through.nll(kept.particles),
            through.truth,
            int(arrived.found(kept.particles)),
            float(kept.particles.shifts.effective),
            level,
            float(kept.particles.maps[-1].effective),
        )

    start = at.opened(Maps.drawn(key, count, wide))
    last = followed(fit, start, told, record, level == settings.stages - 1)
    return last.particles, taken + last.step


def main() -> None:
    settings = Settings.parsed()
    scene = Scene.drawn(
        jax.random.key(settings.seed),
        settings.k,
        settings.d,
        settings.n,
        settings.held,
        settings.sigma,
        settings.levels,
    )
    given = Given.of(settings, scene)
    count, budget, kernel = settings.count, settings.budget, given.kernels[0]
    entropy, variance = kernel.entropy(settings.d), float(kernel.variance)

    start = given.begins(jax.random.key(settings.start_seed), count, scene)
    flat = Fit(
        Step(
            Direct(Batches.within(scene.data, count, budget), kernel),
            Objective(kernel, given.of_shifts),
            real(settings.pace),
        ),
        rule(settings),
        settings.every,
    )
    score = Score.of(scene, kernel, count, budget)
    recovery = Recovery.of(scene, count, budget)

    def told(kept: Kept[Particles]) -> Row:
        return Row(
            kept.step,
            variance,
            entropy - float(kept.info.excess),
            float(kept.info.potential),
            score.nll(kept.particles),
            score.truth,
            int(recovery.found(kept.particles)),
            float(kept.particles.effective),
        )

    with recorder(settings, scene, given) as record:
        print(json.dumps({"given": given.told}), flush=True)
        first = followed(flat, start, told, record, settings.stages == 1)
        at, taken = Cascade(first.particles), first.step
        while at.depth < settings.stages - 1:
            at, taken = deeper(settings, scene, given, record, at, taken)


if __name__ == "__main__":
    main()
