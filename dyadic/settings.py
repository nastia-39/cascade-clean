"""The settings of a fit: every number a run of ``python -m dyadic`` is given, in one place.

A setting is a field with its default and what it means; the command line is read off the
fields (``Settings.parsed``), a flag for each, so that a setting is said once.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from dyadic.scene.start import DataPoints, Normal, Start, enough, plenty

__all__ = ["Settings"]

STARTS: dict[str, Start] = {"normal": Normal(), "data": DataPoints()}
"""The laws of where the particles begin, by the names they are asked for."""


SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
"""What the store takes for the slug of an experiment."""
KINDS: dict[str, Callable[[str], Any]] = {"str": str, "int": int, "float": float}
"""What reads a setting off the command line, by the kind of its default."""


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
    k: int = said(20, "K: the atoms of a level of the truth; of the level 0, every mean N(0, I)")
    levels: int = said(
        1, "the levels of the truth: above 1 a cascade, K maps a level, every entry N(0, 1/D)"
    )
    d: int = said(10, "D: the dimension")
    n: int = said(2000, "N: the data")
    held: int = said(1000, "the held-out data a fit is scored on")
    sigma: float = said(0.2, "σ: the width of every Gaussian of the truth")
    # the fit
    start_seed: int = said(0, "of where the particles begin")
    start: str = said("normal", "where they begin: normal (every position N(0, I)) or data")
    particles: int = said(
        0, "Q: the particles of every level (0: ⌈K ln K⌉, or ⌈10 K ln K⌉ with --theta2)"
    )
    width: float = said(1.0, "the width of the kernel in σ: t = (width · σ)²")
    pace: float = said(
        0.1,
        "c: the time of a step, above 0 and no more than 1; at 1 a step is one of EM",
    )
    gamma: float = said(1.0, "γ: the prior of a position, N(0, I/γ) (0: none)")
    a: float = said(1.0, "a: the prior of the weights, Dirichlet(a); at 1 uniform")
    # the levels
    stages: int = said(
        1,
        "the levels fitted, opened one after the other, each once the fit before is settled; "
        "the maps of a level begin with every entry N(0, 1/D)",
    )
    theta2: float = said(
        0.0,
        "θ²: with it the kernel of the fit of the levels 0 … i is t_i = θ² ℓ_i² / (2 ln K), "
        "ℓ_i = 2⁻ⁱ ℓ_0 and ℓ_0² the trace of the covariance of the data, and the priors and "
        "where the level 0 begins are those of the lengths; between ¼ and 1 "
        "(0: the kernel is --width at every level, the prior --gamma, the start --start)",
    )
    prefixes: int = said(5, "P: the prefixes a datum's paths go through, its largest shares")
    # when it is over
    window: int = said(50, "settled once the log-likelihood a datum rose by less than --fall")
    fall: float = said(1e-3, "nats, over the last --window steps")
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
        if min(*counts, self.levels, self.stages, self.prefixes) < 1:
            raise SystemExit("the counts of a fit are 1 at least")
        if self.theta2 < 0.0 or (self.theta2 > 0.0 and self.k < 2):
            raise SystemExit("--theta2 is not below 0, and needs K of 2 at least")
        if self.stages > 1 and self.theta2 == 0.0 and self.gamma <= 0.0:
            raise SystemExit(
                "a fit of several levels needs the prior of the atoms: --gamma above 0"
            )
        if self.stages > 2 and 3 * 4 * self.count * self.d**4 > self.budget:
            raise SystemExit(
                "the blocks of the maps before the last level are Q × D² × D² numbers each "
                f"level, {4e-9 * self.count * self.d**4:.0f} GB: they do not fit --memory"
            )
        if self.k < 2 and self.particles == 0:
            raise SystemExit("⌈K ln K⌉ is nothing at K = 1: say --particles")
        if min(self.sigma, self.width, self.pace, self.memory) <= 0.0 or self.gamma < 0.0:
            raise SystemExit("--sigma, --width, --pace and --memory are above 0, --gamma not below")
        if self.pace > 1.0:
            raise SystemExit("--pace is no more than 1: a step ends at the M-step at the furthest")
        if self.record not in ("store", "lines"):
            raise SystemExit("--record is store or lines")
        if self.experiment and not SLUG.fullmatch(self.experiment):
            raise SystemExit("--experiment is a slug: a-z, 0-9 and -, 48 letters at most")
        if self.start not in STARTS:
            raise SystemExit(f"--start is one of {', '.join(STARTS)}")
        if self.start == "data" and self.count > self.n:
            raise SystemExit(f"{self.count} particles cannot begin at {self.n} data")
        if self.n + self.count * (self.a - 1.0) <= 0.0:
            raise SystemExit("the M-step of the weights needs N + Q(a − 1) > 0: raise --a")
        return self

    @property
    def count(self) -> int:
        """``Q``: the particles of every level of the fit."""
        return self.particles or (plenty(self.k) if self.theta2 > 0.0 else enough(self.k))

    @property
    def variance(self) -> float:
        """``t``: the variance of the kernel as ``--width`` says it."""
        return (self.width * self.sigma) ** 2

    @property
    def begins(self) -> Start:
        """The law of where the particles begin."""
        return STARTS[self.start]

    @property
    def budget(self) -> float:
        """The bytes the tables of a pass may take."""
        return self.memory * 2**30

    @property
    def told(self) -> dict[str, Any]:
        """The settings under their names, with ``Q`` and ``t`` as the fit has them."""
        return {**dataclasses.asdict(self), "particles": self.count, "t": self.variance}
