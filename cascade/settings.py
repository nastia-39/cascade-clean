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
    paths: int = said(16, "S: the paths listed per datum")
    width: int = said(0, "W: the prefixes kept per datum at every level (0: twice --paths)")
    all_paths: bool = said(False, "keep every path of the cascade for each datum, Q^L of them")
    blocks: bool = said(False, "the metric keeps the whole block of every row of an atom")
    held: bool = said(
        False,
        "the metric is that of the data an atom holds, s² n_k / t for the only level of a "
        "Gaussian fit, in place of the sum of the squares of the partials (cascade.dynamics.held)",
    )
    prior: float = said(1.0, "γ: the weight of the Gaussian prior of the atoms in the potential")
    dirichlet: float = said(1.0, "α: the prior of the weights, −α Σ log w")
    caution: float = said(0.1, "c: the time of a step")
    noise: float = said(1.0, "ε: the law the steps keep is exp(−F/ε); at 1 the posterior")
    bare: bool = said(False, "the data are not noised: the fit sees them as they are at every t")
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
