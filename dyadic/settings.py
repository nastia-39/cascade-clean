"""The settings of a fit: every number a run of ``python -m dyadic`` is given, in one place.

A setting is a field with its default and what it means; the command line is read off the
fields (``Settings.parsed``), a flag for each, so that a setting is said once.

**How many atoms a level of the fit has.**  ``⌈10 K ln K⌉`` for a truth of ``K`` atoms a
level: chosen, not derived.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from dyadic.model.basis import Basis

__all__ = ["Settings", "enough", "plenty"]

SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
"""What the store takes for the slug of an experiment."""

KINDS: dict[str, Callable[[str], Any]] = {"str": str, "int": int, "float": float}
"""What reads a setting off the command line, by the kind of its default."""


def enough(atoms: int) -> int:
    """``⌈K ln K⌉`` atoms for a level of ``K = atoms`` atoms of the truth, and no fewer than
    2."""
    return max(2, math.ceil(atoms * math.log(atoms)))


def plenty(atoms: int) -> int:
    """``⌈10 K ln K⌉`` atoms for a level of ``K = atoms`` atoms of the truth, and no fewer
    than 2."""
    return max(2, math.ceil(10 * atoms * math.log(atoms)))


def said(default: Any, means: str) -> Any:
    """A setting with its default and what it means."""
    return field(default=default, metadata={"means": means})


@dataclass(frozen=True)
class Settings:
    """Every setting of a fit."""

    name: str = said("", "why the fit is made, in a few words: what it is shown under")
    record: str = said("store", "where the fit is kept: store (runs/runs.db) or lines (a folder)")
    experiment: str = said("", "with store: the experiment (its slug) the fit is put in")
    label: str = said("", "with --experiment: what tells the fit from the others there")
    out: str = said("", "with lines: the folder (default: runs/dyadic/<when>-<seeds>)")
    # the scene
    seed: int = said(0, "of the truth and of its data")
    k: int = said(20, "K: the atoms of a level of the truth, every coefficient N(0, 1)")
    levels: int = said(1, "the levels of the truth, a cascade from the prior")
    d: int = said(10, "D: the dimension")
    n: int = said(2000, "N: the data")
    held: int = said(1000, "the held-out data a fit is scored on")
    sigma: float = said(0.2, "σ: the width of the noise of the data about an endpoint")
    # the fields
    orders: int = said(
        2, "the orders the moves are cut at: 1 a shift, 2 affine, 3 quadratic, under the envelope"
    )
    logit_orders: int = said(
        0, "the orders the logits are cut at, the degree 0 the mass of the atom (0: as --orders)"
    )
    length: float = said(0.0, "λ: the length of the fields (0: 2 √D)")
    # the fit
    start_seed: int = said(0, "of the draw every level of the fit begins at")
    particles: int = said(0, "R: the atoms of every level of the fit (0: ⌈10 K ln K⌉)")
    pace: float = said(0.1, "c: the part of a whole step taken, above 0 and no more than 1")
    concentration: float = said(
        0.0, "a: of the Dirichlet of the masses of a level; below 1 copies of an atom lose theirs"
    )
    # the levels
    stages: int = said(
        1,
        "the levels fitted, opened one after the other, each once the fit before is settled; "
        "a level begins at a draw of the prior, every coefficient N(0, 1), and the fit of "
        "the levels 0 … i is under the kernel t_i = D 4⁻ⁱ κ / (4 ln K), no less than what lies "
        "below the level i",
    )
    after: int = said(
        0,
        "the fits after the last level: no level is opened, every level moves, each under "
        "the kernel a level more would have had",
    )
    prefixes: int = said(5, "P: the prefixes a datum's paths go through, its largest shares")
    # when it is over
    window: int = said(50, "settled once the log-likelihood a datum rose by less than --fall")
    fall: float = said(1e-3, "nats, over the last --window steps")
    still: float = said(
        0.005, "and less than this part of the data went from atom to atom as mass over them"
    )
    most: int = said(5000, "the steps of a fit at most")
    # the record
    every: int = said(50, "a row is kept every so many steps, and the last")
    memory: float = said(8.0, "GB the tables of a pass over the data may take: sets the batch")

    @classmethod
    def parsed(cls, given: Sequence[str] | None = None) -> Settings:
        """The settings of a command line (that of the process where ``given`` is ``None``):
        ``--a-setting value`` for each."""
        parser = argparse.ArgumentParser(prog="python -m dyadic", description=cls.__doc__)
        for setting in dataclasses.fields(cls):
            default: Any = setting.default
            flag, kind = "--" + setting.name.replace("_", "-"), KINDS[type(default).__name__]
            means = f"{setting.metadata['means']} [{default}]"
            parser.add_argument(flag, type=kind, default=default, help=means)
        read: dict[str, Any] = vars(parser.parse_args(given))
        return cls(**read).checked()

    def checked(self) -> Settings:
        """Itself, where its settings go together; ``SystemExit`` says which do not."""
        if not self.name:
            raise SystemExit("--name says why the fit is made")
        counts = (self.k, self.d, self.n, self.held, self.window, self.most, self.every)
        if min(*counts, self.levels, self.stages, self.prefixes, self.orders) < 1:
            raise SystemExit("the counts of a fit are 1 at least")
        if min(self.logit_orders, self.length, self.concentration, self.after) < 0.0:
            raise SystemExit(
                "--logit-orders, --length, --concentration and --after are not below 0"
            )
        block = self.of_moves.count * self.d
        if self.stages > 1 and 3 * 4 * self.count * block**2 > self.budget:
            raise SystemExit(
                "the blocks of the moves before the last level are R × (F D)² numbers each "
                f"level, {4e-9 * self.count * block**2:.0f} GB: they do not fit --memory"
            )
        if self.k < 2:
            raise SystemExit("--k is 2 at least: the kernel of a level is of the atoms it has")
        if min(self.sigma, self.pace, self.memory, self.still) <= 0.0:
            raise SystemExit("--sigma, --pace, --memory and --still are above 0")
        if self.pace > 1.0:
            raise SystemExit("--pace is no more than 1: a step is a whole one at the furthest")
        if self.record not in ("store", "lines"):
            raise SystemExit("--record is store or lines")
        if self.experiment and not SLUG.fullmatch(self.experiment):
            raise SystemExit("--experiment is a slug: a-z, 0-9 and -, 48 letters at most")
        return self

    @property
    def count(self) -> int:
        """``R``: the atoms of every level of the fit."""
        return self.particles or plenty(self.k)

    @property
    def reach(self) -> float:
        """``λ``: the length of the fields, ``2 √D`` where none is said.  Under the prior
        the square of a state is ``4D/3`` at the most, and at ``|x|² / λ² = 1/3`` two orders
        hold 0.955 of a field (``dyadic.model.basis``): chosen, not derived."""
        return self.length or 2.0 * math.sqrt(self.d)

    @property
    def of_moves(self) -> Basis:
        """The features the moves are sums of."""
        return Basis.of(self.reach, self.d, self.orders)

    @property
    def of_logits(self) -> Basis:
        """The features the fields of the logits are sums of: none of the degree 0, which
        is the mass of an atom (``dyadic.model.level``)."""
        return Basis.of(self.reach, self.d, self.logit_orders or self.orders, 1)

    @property
    def budget(self) -> float:
        """The bytes the tables of a pass may take."""
        return self.memory * 2**30

    @property
    def told(self) -> dict[str, Any]:
        """The settings under their names, with ``R``, ``λ`` and the orders of the logits as
        the fit has them."""
        return {
            **dataclasses.asdict(self),
            "particles": self.count,
            "length": self.reach,
            "logit_orders": self.logit_orders or self.orders,
        }
