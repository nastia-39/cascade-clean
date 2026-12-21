"""The settings of a fit: every number a run of ``cascade.fit`` is given, in one place.

A setting is a field with its default and what it means; the command line is read off the
fields (``Settings.parsed``), a flag for each, so that a setting is said once.  The keys of
the randomness of a fit are made from the seed here (``Settings.keys``).
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from jaxtyping import PRNGKeyArray

from cascade.base import jx

__all__ = ["Keys", "Settings"]


def said(default: Any, means: str) -> Any:
    """A setting with its default and what it means."""
    return field(default=default, metadata={"means": means})


@dataclass(frozen=True)
class Keys:
    """The keys of the randomness of a fit."""

    walk: PRNGKeyArray
    """Of the noise of the steps."""
    noise: PRNGKeyArray
    """Of the draw the data of every temperature are made from."""
    seen: PRNGKeyArray
    """Of the data drawn from the endpoints, under a law that is no Gaussian."""


@dataclass(frozen=True)
class Settings:
    """Every setting of a fit."""

    name: str = said("", "why the fit is made, in a few words: what it is shown under")
    experiment: str = said("", "the experiment (its slug) the fit is put in; made if there is none")
    label: str = said("", "with --experiment: what tells the fit from the others there")
    seed: int = said(0, "of the scene, and of the randomness of the fit")
    # the scene
    ks: tuple[int, ...] = said((4, 4, 4), "the truth: atoms per level")
    equal_weights: bool = said(
        False, "the truth: the atoms of a level weigh the same (default: uniform on the simplex)"
    )
    affine: bool = said(False, "the affine rule, x ← x + s_l (b + A x); with --equal-weights")
    exact: bool = said(
        False,
        "every level of the truth has its mean at the origin and adds its scale squared to "
        "the endpoint law, Σ w b = 0 and Σ w ‖b‖² = 1 (shifts alone)",
    )
    d: int = said(50, "the dimension")
    n: int = said(2000, "the data")
    observation: str = said(
        "gaussian", "how an endpoint is seen: gaussian, poisson, negative-binomial, binomial, gamma"
    )
    sigma: float = said(0.0, "with the Gaussian law: the noise of the data")
    amount: float = said(
        0.0, "with any other law: a, the amount of a datum; its temperature is 1/a"
    )
    # the fit
    levels: int = said(0, "the levels of the fit (0: as many as the truth has)")
    atoms: int = said(8, "Q: the atoms of every level of the fit")
    no_scales: bool = said(
        False,
        "the fit has no scales: every level adds what its atoms are, x ← x + b, and none is "
        "told from another (the truth keeps its own); not with --current or --budget",
    )
    paths: int = said(16, "S: the paths listed per datum")
    width: int = said(0, "W: the prefixes kept per datum at every level (0: twice --paths)")
    fan: int = said(
        0,
        "the prefixes listed per datum, each with every atom of the last level "
        "(0: the --paths heaviest paths)",
    )
    current: bool = said(
        False,
        "a step is of the one level fitted at t, the finest with s_l² ≥ t: the --fan heaviest "
        "prefixes of the coarser levels, each with every atom of it, the finer levels left "
        "out (cascade.density.current)",
    )
    drawn: bool = said(
        False,
        "the --paths paths of a datum are drawn from the law of its paths, from the coarsest "
        "level down, in place of the heaviest (cascade.density.drawn)",
    )
    sweeps: int = said(
        0,
        "the E-step takes the levels apart, going through them this many times: no path is "
        "listed (cascade.density.factorized; shifts alone; 0: paths)",
    )
    all_paths: bool = said(False, "keep every path of the cascade for each datum, Q^L of them")
    blocks: bool = said(False, "the metric keeps the whole block of every row of an atom")
    held_out: int = said(0, "the held-out data (0: a quarter of --n, 200 at least)")
    held: bool = said(
        False,
        "the metric is that of the data an atom holds, s² n_k / t for the only level of a "
        "Gaussian fit, in place of the sum of the squares of the partials (cascade.dynamics.held)",
    )
    prior: float = said(1.0, "γ: the weight of the Gaussian prior of the atoms in the potential")
    budget: bool = said(
        False,
        "no level adds more than its scale squared to the endpoint law, Σ w ‖b‖² ≤ 1: its "
        "atoms are drawn in to that after every step (cascade.density.budget; shifts alone)",
    )
    open: bool = said(
        False,
        "two levels are open: the last to have come apart, with every atom, and the one "
        "after it, with every atom; --fan prefixes of the levels before; the level after "
        "is the open one once it comes apart (cascade.density.opened; shifts alone)",
    )
    apart: float = said(
        0.25, "with --open: a level has come apart once its atoms are wider than this part of t"
    )
    dirichlet: float = said(1.0, "α: the prior of the weights, −α Σ log w")
    caution: float = said(0.1, "c: the time of a step")
    noise: float = said(1.0, "ε: the law the steps keep is exp(−F/ε); at 1 the posterior")
    bare: bool = said(False, "the data are not noised: the fit sees them as they are at every t")
    links: int = said(
        0,
        "with cascade.chain: the fits of the chain, each of a level more "
        "(0: the levels of the truth)",
    )
    extend: str = said(
        "",
        "with cascade.chain: the chain to add a level to, with its own settings: a fit "
        "from the dips of every fit of it that none was begun from",
    )
    branch: str = said(
        "",
        "with cascade.chain: RUN:STEP, a fit of a chain and a step it was kept at: one fit "
        "of a level more is begun from that point, with the settings of its chain",
    )
    branches: int = said(
        1,
        "with cascade.chain: a fit is followed by one for each of this many of its first "
        "dips of D_t (1: a chain; 0: every dip, a tree)",
    )
    rising: int = said(
        3,
        "with cascade.chain: a fit is over once −log p of the held-out "
        "data has risen at this "
        "many points in a row (0: every fit is cooled to the end)",
    )
    merge: float = said(
        0.1,
        "with cascade.chain: atoms of a level nearer than this many √t are made one before "
        "a level is added (cascade.density.merged)",
    )
    # the cooling
    hot: float = said(
        1.0, "the starting t, in the largest eigenvalue of the covariance of the data"
    )
    step: float = said(1.0 / 8.0, "Δ log t = step · log 4 from a temperature to the next")
    steps: int = said(200, "the steps of a block: a temperature is left at the end of one")
    settle: float = said(
        0.1, "nats: at rest where the mean potential of a block fell by no more than this"
    )
    rest: float = said(4.0, "and no coordinate drifted more deviations of its noise over it")
    most: int = said(200, "the blocks at a temperature at most")
    patience: int = said(
        0, "stop once the held-out score has not bettered so many t in a row (0: never)"
    )
    # the record
    every: int = said(200, "a row is kept every so many steps, and at every step that is scored")

    @classmethod
    def parsed(cls, given: Sequence[str] | None = None) -> Settings:
        """The settings of a command line (that of the process where ``given`` is ``None``):
        ``--a-setting value`` for each, a setting that is a yes or no said by its flag alone."""
        parser = argparse.ArgumentParser(description=cls.__doc__)
        for setting in dataclasses.fields(cls):
            flag, default = "--" + setting.name.replace("_", "-"), setting.default
            means = str(setting.metadata["means"])
            if isinstance(default, bool):
                parser.add_argument(flag, action="store_true", help=means)
            elif isinstance(default, tuple):
                parser.add_argument(flag, type=int, nargs="+", default=default, help=means)
            elif isinstance(default, int):
                parser.add_argument(flag, type=int, default=default, help=means)
            elif isinstance(default, float):
                parser.add_argument(flag, type=float, default=default, help=means)
            else:
                parser.add_argument(flag, type=str, default=default, help=means)
        read: dict[str, Any] = vars(parser.parse_args(given))
        told: dict[str, Any] = {**read, "ks": tuple(read["ks"])}
        return cls(**told).checked()

    def checked(self) -> Settings:
        """Itself, where its settings go together; ``SystemExit`` says which do not."""
        if not self.name:
            raise SystemExit("--name says why the fit is made")
        if self.held and self.blocks:
            raise SystemExit("--held and --blocks are two metrics: one of them")
        if self.levels < 0:
            raise SystemExit("--levels is the levels of the fit, or 0 for those of the truth")
        if (self.sigma if self.gaussian else self.amount) <= 0.0:
            raise SystemExit("the Gaussian law goes with --sigma, any other with --amount")
        if not self.equal_weights and (self.affine or not self.gaussian):
            raise SystemExit("--affine and a law that is no Gaussian go with --equal-weights")
        if self.drawn and (self.fan or self.sweeps or self.all_paths):
            raise SystemExit("--drawn is one E-step: not with --fan, --sweeps or --all-paths")
        if self.current and (not self.fan or self.drawn or self.sweeps or self.all_paths):
            raise SystemExit("--current goes with --fan, and with no other E-step")
        alone = self.drawn or self.sweeps or self.all_paths or self.current or self.budget
        if self.open and (not self.fan or alone or self.affine or not self.gaussian):
            raise SystemExit(
                "--open goes with --fan, shifts and the Gaussian law, and with no other E-step"
            )
        if self.no_scales and (self.current or self.budget):
            raise SystemExit("--current and --budget are told by the scales: not with --no-scales")
        if self.affine and (self.exact or self.budget):
            raise SystemExit("--exact and --budget are of shifts alone: not with --affine")
        return self

    @property
    def gaussian(self) -> bool:
        """Whether an endpoint is seen through the Gaussian law."""
        return self.observation == "gaussian"

    @property
    def depth(self) -> int:
        """``L``: the levels of the truth."""
        return len(self.ks)

    @property
    def fitted(self) -> int:
        """The levels of the fit: ``--levels``, or those of the truth."""
        return self.levels or self.depth

    @property
    def cold(self) -> float:
        """The temperature of the data: ``σ²``, or ``1 / a``."""
        return self.sigma**2 if self.gaussian else 1.0 / self.amount

    @property
    def keys(self) -> Keys:
        """The keys of the fit, each made from the seed."""
        return Keys(jx.key(self.seed), jx.key(self.seed + 7), jx.key(self.seed + 11))
