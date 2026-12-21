"""A chain of fits, each of a level more than the one before and begun from a point of it.

    python -m cascade.chain --name "why" --ks 6 6 6 --d 20 --sigma 1e-3 --atoms 100 --held --bare

    the first fit      one level, every atom at the origin, cooled from the hottest
                       temperature to that of the data                    ``cascade.annealed``
    the point chosen   of the points the fit was scored at, one at the end of every
                       temperature, that of the first dip of ``D_t``; ``t*`` its
                       temperature                                        ``Choice``
    made one           its atoms that are one at ``t*``                   ``cascade.density.merged``
    a level added      ``--atoms`` atoms at the origin with equal weights: the level moves
                       no state, so the point is what it was               ``Chain.grown``
    stopped            every fit is over once ``−log p_t`` of the held-out data has risen
                       at ``--rising`` points in a row: colder, it only loses   ``Rising``
    the next fit       from that point at ``t*``, every level moving, cooled to the
                       temperature of the data

and so on, to ``--links`` levels.  ``--branch RUN:STEP`` begins one fit by hand instead: from
the point the fit ``RUN`` of a chain kept at ``STEP``, whatever ``D_t`` was there
(``Chain.branched``), with the settings of its chain and the ``--fan`` said, if any.
With ``--branches`` other than 1 a fit is followed by one
fit for each of its dips of ``D_t``, not for the first alone: the fits are then a tree.
Every fit is a run of the store as any other; the chain and the place of every fit in it
are kept beside (``Store.link``).
"""

from __future__ import annotations

import dataclasses
from collections import deque
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from cascade.annealed import Annealed, Ended, Stable
from cascade.base import jx
from cascade.base.geometry import Point
from cascade.density.euclidean import AffineMaps, Coordinates, Level, Logits, Shifts
from cascade.density.merged import Merge
from cascade.log import Kept
from cascade.record.store import Store
from cascade.scene import Scene
from cascade.settings import Settings

__all__ = ["Chain", "Choice", "Rising"]


@dataclass(frozen=True)
class Rising:
    """Whether a fit has gone past what its levels can tell: ``−log p_t`` of the held-out
    data was more at each of the last ``count`` points it was scored at than at the point
    before.  It falls as ``t`` does for as long as the fit follows the data, and rises once
    the kernel is narrower than what the fit leaves untold; the least ``D_t`` is before."""

    count: int
    """How many rises in a row (0: never).  Chosen, not derived."""

    def __call__(self, stable: tuple[Stable, ...]) -> bool:
        last = [point.held_out for point in stable][-self.count - 1 :]
        return (
            self.count > 0
            and len(last) == self.count + 1
            and all(after > before for before, after in zip(last, last[1:], strict=False))
        )


@dataclass(frozen=True)
class Choice:
    """Which point of a fit the next one starts from: the first dip of ``D_t``, the first of
    the points it was scored at, the first of all apart, where ``D_t`` is less than at the
    point before and no more than at the point after.

    ``D_t`` dips once for every level the fit comes to tell: the first dip is where the
    level the fit was made for is told, and the later ones, which may be as deep, are where
    its atoms have parted further, into what the next level is for.

    Where there is no dip the point is that of the least ``D_t``; where ``D_t`` was not
    told, the last.  Only the points before ``D_t`` is first below nothing are looked at:
    it is told against the fitted data as atoms, which stand for the law of the data only
    while the kernel is wider than what lies between them, and a ``D_t`` below nothing says
    that the data no longer tell at that ``t``."""

    def dips(self, ended: Ended) -> list[Stable]:
        """Every dip of ``D_t`` of a fit, the hottest first; the point of the least ``D_t``
        alone where there is none, and the last point where ``D_t`` was not told."""
        told = [stable for stable in ended.stable if stable.resolved is not None]
        if not told:
            return [ended.stable[-1]]
        values = [stable.resolved or 0.0 for stable in told]
        below = [place for place, value in enumerate(values) if value < 0]
        last = below[0] if below else len(values)
        dips = [
            told[place]
            for place in range(1, last)
            if values[place] < values[place - 1]
            and (place + 1 == last or values[place] <= values[place + 1])
        ]
        return dips or [told[min(range(max(last, 1)), key=lambda place: values[place])]]

    def __call__(self, ended: Ended) -> Stable:
        return self.dips(ended)[0]


@dataclass(frozen=True)
class Chain:
    """The chain of the top of this file."""

    annealed: Annealed
    choice: Choice
    merge: Merge
    rising: Rising

    @property
    def settings(self) -> Settings:
        return self.annealed.settings

    def level(self) -> Level:
        """A level to add: ``--atoms`` atoms at the origin, of equal weights."""
        atoms, d = self.settings.atoms, self.settings.d
        shifts = jx.zeros((atoms, d), jnp.float32)
        even = Logits(jx.zeros((atoms,), jnp.float32) - jnp.log(jx.asarray(atoms, jnp.float32)))
        return Level(shifts_or_maps(shifts, self.settings.affine), even)

    def grown(self, x: Point[Coordinates]) -> Point[Coordinates]:
        """``x`` with a level added after its own."""
        return Point(Coordinates((*x.value.levels, self.level())))

    def __call__(self) -> None:
        """The fits made from the origin, and kept in the store with their places among them.

        A fit of a level less than ``--links`` is followed by one fit for each of its
        first ``--branches`` dips of ``D_t`` (all of them where that is 0): a chain where
        it is 1, a tree otherwise.  The fits of a depth are all made before those of the
        next, each depth in the order its fits were begun from."""
        settings, store = self.settings, self.annealed.store
        shown = dataclasses.asdict(settings)
        chain_id = store.chain_begun(settings.name, {**shown, "ks": list(settings.ks)})
        print(f"the chain {chain_id}", flush=True)
        origin = Point(
            Coordinates.centred(1, settings.atoms, settings.d, jnp.float32, settings.affine)
        )
        first = Begun(origin, self.annealed.hottest, 0, None, [], [])
        self.made(chain_id, deque([first]), settings.links or settings.depth)

    def extended(self, chain_id: str) -> None:
        """A level added to a chain that is over: a fit from the dips of ``D_t`` of every
        fit of it that none was begun from.  The points are those the
        store keeps of those fits, one at every step they were scored at."""
        settings, store = self.settings, self.annealed.store
        links = store.links(chain_id)
        begun_from = {link["from_run"] for link in links}
        waiting = deque[Begun]()
        for link in links:
            if link["run_id"] in begun_from:
                continue
            stable = tuple(
                Stable(
                    row["seq"],
                    row["t"],
                    row["eval_nll"],
                    row["d_t"],
                    Kept.read(store.kept(link["run_id"], row["seq"])).point(
                        settings.d, settings.affine
                    ),
                )
                for row in store.steps(link["run_id"])
                if row["eval_nll"] is not None
            )
            waiting.extend(self.following(Ended(link["run_id"], stable), link["position"]))
        store.chain_resumed(chain_id)
        self.made(chain_id, waiting, max(link["position"] for link in links) + 2)

    def branched(self, run_id: str, step: int) -> None:
        """One fit of a level more, begun by hand: from the point the fit ``run_id`` of a
        chain kept at ``step``, at the temperature of that step, its atoms that are one made
        one and a level added.  Nothing follows it."""
        settings, store = self.settings, self.annealed.store
        link = store.link_of(run_id)
        if link is None:
            raise ValueError(f"the run {run_id} is no fit of a chain")
        rows = [row for row in store.steps(run_id) if row["seq"] == step]
        if not rows or not (store.folder(run_id) / f"{step:06d}.npz").is_file():
            kept = [
                row["seq"]
                for row in store.steps(run_id)
                if (store.folder(run_id) / f"{row['seq']:06d}.npz").is_file()
            ]
            raise ValueError(f"the run {run_id} kept no point at step {step}; it kept {kept}")
        t, depth = float(rows[0]["t"]), int(link["position"])
        point = Kept.read(store.kept(run_id, step)).point(settings.d, settings.affine)
        scales = [float(scale) for scale in self.annealed.scene.cascade.scales]
        merged = self.merge(point, scales[: depth + 1], t)
        sizes = (counted(point), counted(merged))
        print(
            f"{run_id}: the point of step {step}, t* = {t:.4g}, atoms {sizes[0]} made {sizes[1]}",
            flush=True,
        )
        begun = Begun(self.grown(merged), t, depth + 1, (run_id, step), *sizes)
        store.chain_resumed(link["chain_id"])
        self.made(link["chain_id"], deque([begun]), depth + 2)

    def following(self, ended: Ended, depth: int) -> list[Begun]:
        """The fits that follow one of ``depth``: from its dips of ``D_t``, each with its
        atoms that are one made one and a level added."""
        scales = [float(scale) for scale in self.annealed.scene.cascade.scales]
        follow = list[Begun]()
        for chosen in self.choice.dips(ended)[: self.settings.branches or None]:
            merged = self.merge(chosen.point, scales[: depth + 1], chosen.t)
            sizes = (counted(chosen.point), counted(merged))
            source = (ended.run_id, chosen.step)
            follow.append(Begun(self.grown(merged), chosen.t, depth + 1, source, *sizes))
            print(
                f"{ended.run_id}: the point of step {chosen.step}, t* = {chosen.t:.4g},"
                f" D_t = {chosen.resolved}, atoms {sizes[0]} made {sizes[1]}",
                flush=True,
            )
        return follow

    def made(self, chain_id: str, waiting: deque[Begun], links: int) -> None:
        """The fits ``waiting`` made, and those that follow them, to ``links`` levels; the
        chain is then over."""
        settings, store = self.settings, self.annealed.store
        try:
            while waiting:
                begun = waiting.popleft()

                def kept(run_id: str, begun: Begun = begun) -> None:
                    store.link(
                        chain_id,
                        begun.depth,
                        run_id,
                        begun.hot,
                        begun.source,
                        begun.before,
                        begun.after,
                    )

                ended = self.annealed(
                    begun.start,
                    begun.hot,
                    f"{settings.name} · level {begun.depth}{begun.said}",
                    kept,
                    self.rising,
                )
                if begun.depth + 1 < links:
                    waiting.extend(self.following(ended, begun.depth))
        except KeyboardInterrupt:
            store.chain_ended(chain_id, stopped=True)
            raise
        except BaseException as error:
            store.chain_ended(chain_id, repr(error) or type(error).__name__)
            raise
        store.chain_ended(chain_id)


@dataclass(frozen=True)
class Begun:
    """A fit of a chain that is to be made: where it starts, and where that is from."""

    start: Point[Coordinates]
    hot: float
    """The temperature it starts at."""
    depth: int
    """The fits before it on its way from the first: it has one level more."""
    source: tuple[str, int] | None
    """The run and the step its start is a point of; ``None`` for the first fit."""
    before: list[int]
    """The atoms of every level of that point."""
    after: list[int]
    """The same once those that are one were made one."""

    @property
    def said(self) -> str:
        """Where it is from, for its name."""
        return "" if self.source is None else f" from {self.source[0]} at {self.source[1]}"


def shifts_or_maps(shifts: jx.Array, affine: bool) -> Shifts | AffineMaps:
    """Atoms at the origin: shifts, or under the affine rule maps that turn nothing."""
    if not affine:
        return Shifts(shifts)
    count, d = shifts.shape
    return AffineMaps(shifts, jx.zeros((count, d, d), shifts.dtype))


def counted(x: Point[Coordinates]) -> list[int]:
    """The atoms of every level of ``x``."""
    return [level.atoms.count for level in x.value.levels]


def stored(chain_id: str, **changed: Any) -> Settings:
    """The settings the chain ``chain_id`` was made with, with ``changed``."""
    found = Store.default().chain(chain_id)
    if found is None:
        raise SystemExit(f"there is no chain {chain_id}")
    names = {setting.name for setting in dataclasses.fields(Settings)}
    params: dict[str, Any] = {
        name: value for name, value in found["params"].items() if name in names
    }
    params.update({"ks": tuple(params["ks"]), "extend": "", "branch": "", **changed})
    return Settings(**params)


if __name__ == "__main__":
    told = Settings.parsed()
    run_id, _, step = told.branch.partition(":")
    if told.branch:
        if not step.isdigit():
            raise SystemExit("--branch is RUN:STEP, a fit of a chain and a step it was kept at")
        link = Store.default().link_of(run_id)
        if link is None:
            raise SystemExit(f"the run {run_id} is no fit of a chain")
        told = stored(
            link["chain_id"], branch=told.branch, **({"fan": told.fan} if told.fan else {})
        )
    elif told.extend:
        told = stored(told.extend, extend=told.extend)
    chain = Chain(
        Annealed(told, Scene.drawn(told), Store.default()),
        Choice(),
        Merge(told.merge),
        Rising(told.rising),
    )
    if told.branch:
        chain.branched(run_id, int(step))
    elif told.extend:
        chain.extended(told.extend)
    else:
        chain()
