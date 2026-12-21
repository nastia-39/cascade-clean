"""A scene to fit: a truth drawn from the prior, and data and held-out data drawn from it.

The truth is a cascade of the page (CLAUDE.md §1): on every level atoms with every coordinate
``N(0, 1/d)``, with weights uniform on the simplex or all equal; an endpoint is a path from the
origin, ``x_{l+1} = x_l + s_l φ(x_l; θ)``; a datum is an endpoint seen through the law of the
settings.  With ``--exact`` the truth is of the prior of ``cascade.density.budget``: the atoms
drawn so are moved and scaled, level by level, to a mean at the origin and a mean square of
one.  The truth and the endpoints are drawn with the generator of NumPy, as they have been, so
that a seed gives the scene it gave before.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.density.euclidean import AffineMaps, Coordinates, Level, Logits, Shifts
from cascade.density.model import Model
from cascade.laws.counts import Binomial, NegativeBinomial, Poisson
from cascade.laws.data import ObservedData
from cascade.laws.gamma import Gamma
from cascade.laws.gaussian import Gaussian
from cascade.laws.observation import Observation
from cascade.settings import Settings

__all__ = ["Scene"]

type Reals = npt.NDArray[np.floating[Any]]


def law_of(settings: Settings) -> Observation:
    """How an endpoint is seen, at the temperature of the data; a law of counts with room
    for none yet (``Observation.holding``)."""
    cold = jx.asarray(settings.cold, jnp.float32)
    match settings.observation:
        case "gaussian":
            return Gaussian(cold)
        case "poisson":
            return Poisson(cold, 0)
        case "negative-binomial":
            return NegativeBinomial(cold, 0)
        case "binomial":
            return Binomial(cold, 0)
        case "gamma":
            return Gamma(cold)
        case other:
            raise SystemExit(f"no law is called {other}")


class Scene(Frozen):
    """A truth and what was seen of it."""

    truth: Point[Coordinates]
    cascade: Model
    """The scales and the law of the data, at the temperature of the data: the model of the
    truth, and of a fit of as many levels."""
    data: ObservedData
    eval_data: ObservedData
    """Held out: a quarter as many as the data, and no fewer than 200."""

    @staticmethod
    def exactly(atoms: Reals, shares: Reals) -> Reals:
        """The shifts ``(K, d, 1)`` of a level with the weights ``shares``, moved so that
        their mean is the origin and scaled so that their mean square is one
        (``cascade.density.budget``).  A level of one atom has it at the origin: it adds
        nothing."""
        own = np.asarray(shares, np.float64)[:, None, None]
        about = atoms - np.sum(own * atoms, axis=0)
        if len(atoms) == 1:
            return np.zeros_like(atoms, np.float32)
        return (about / np.sqrt(np.sum(own * about**2))).astype(np.float32)

    @classmethod
    def drawn(cls, settings: Settings) -> Scene:
        """The scene of ``settings``."""
        rng = np.random.default_rng(settings.seed)
        ks, d, affine = settings.ks, settings.d, settings.affine
        scales = np.array([0.5 ** (level + 1) for level in range(len(ks))], np.float32)
        wide = d + 1 if affine else 1  # [b A], or b alone
        drawn = [rng.normal(size=(k, d, wide)).astype(np.float32) / np.sqrt(d) for k in ks]
        # level 0 moves x_0 = 0: its A is no parameter of the model
        atoms = [
            np.concatenate([own[:, :, :1], 0.0 * own[:, :, 1:]], axis=2) if level == 0 else own
            for level, own in enumerate(drawn)
        ]
        uneven = [rng.dirichlet(np.ones(k)).astype(np.float32) for k in ks]
        shares = [np.full(k, 1.0 / k, np.float32) for k in ks] if settings.equal_weights else uneven
        if settings.exact:  # the mean of a level at the origin, its mean square one
            atoms = [cls.exactly(own, share) for own, share in zip(atoms, shares, strict=True)]

        def taken(level: int, count: int) -> Reals:
            if settings.equal_weights:
                return atoms[level][rng.choice(ks[level], size=count)].astype(np.float64)
            chances = shares[level] / shares[level].sum()
            return atoms[level][rng.choice(ks[level], size=count, p=chances)].astype(np.float64)

        def endpoints(count: int) -> Reals:
            x = np.zeros((count, d))
            for level in range(len(ks)):
                own = taken(level, count)
                turned = np.einsum("nij,nj->ni", own[:, :, 1:], x) if affine else 0.0
                x = x + scales[level] * (own[:, :, 0] + turned)
            return x

        def seen(count: int) -> Reals:
            ends = endpoints(count)
            if settings.gaussian:
                return (ends + settings.sigma * rng.normal(size=(count, d))).astype(np.float32)
            return ends.astype(np.float32)

        law = law_of(settings)
        fitted = seen(settings.n)
        held = seen(settings.held_out or max(settings.n // 4, 200))
        if settings.gaussian:
            data, eval_data = jx.asarray(fitted), jx.asarray(held)
        else:  # the endpoints were drawn: the data are seen through the law
            keys = jx.split_key(settings.keys.seen, 2)
            data = law.sample(keys[0], jx.asarray(fitted))
            eval_data = law.sample(keys[1], jx.asarray(held))

        def level_of(index: int) -> Level:
            offset = jx.asarray(atoms[index][:, :, 0])
            moves = (
                AffineMaps(offset, jx.asarray(atoms[index][:, :, 1:]))
                if affine and index > 0
                else Shifts(offset)
            )
            return Level(moves, Logits(jnp.log(jx.asarray(shares[index]))))

        law = law.holding(jnp.concatenate([data, eval_data]))
        truth = Point(Coordinates(tuple(level_of(index) for index in range(len(ks)))))
        cascade = Model.geometric(len(ks), law, dtype=jnp.float32)
        return cls(truth, cascade, law.observed(data), law.observed(eval_data))
