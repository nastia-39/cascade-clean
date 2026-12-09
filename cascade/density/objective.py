"""The objective of the walk, ``F``, a function of the coordinates of the point:

    F(x) = −Σ_n Σ_κ r_{n,κ} (log π_κ + log k_t(y_n − e_κ)) + (γ d / 2) Σ ‖θ‖² − α Σ log w(z),

with the paths and the shares ``r`` of an E-step held (``cascade.density.expectation``).  Its
differential at the point the shares were found at is that of the likelihood on the paths
found.  It is made with its ``PriorTerms``, ``γ`` and ``α``; the law the walk keeps is
``exp(−F / ε)``.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.jx import Scalar
from cascade.base.riemannian import DiagonalForm
from cascade.density.euclidean import Coordinates, Level, Logits
from cascade.density.expectation import Expected
from cascade.density.model import Model

__all__ = ["Objective", "PriorTerms"]


class PriorTerms(Frozen):
    """The weights of the priors in ``F``."""

    prior: float | Scalar = 1.0
    """``γ``: the prior of the atoms, ``(γ d / 2) Σ ‖θ‖²``.  At 1 every coordinate is
    ``N(0, 1/d)``."""
    dirichlet: float | Scalar = 1.0
    """``α``: the prior of the weights, ``−α Σ log w(z)``.  At 1 uniform on the simplex.  It
    must be positive: it is in the metric of the logits."""

    def form(self, x: Point[Coordinates]) -> DiagonalForm[Coordinates]:
        """What the priors give the metric at ``x`` (``cascade.dynamics.metric``): ``γ d`` for every
        coordinate of an atom, which does not change with it, and ``α (1 + Q w)`` for the
        logit of a weight ``w``, whose partial in the logit is ``α Q w (1 − w)``."""
        firm = self.prior * x.value.dimension

        def of_level(level: Level) -> DiagonalForm[Level]:
            has, room = jnp.exp(level.logits.log_weights()), level.logits.count
            stiff = jx.tree_map(lambda held: jx.zeros(held.shape, held.dtype) + firm, level.atoms)
            return DiagonalForm(
                Level(stiff, Logits(self.dirichlet * (1.0 + room * has))),
                Level(level.atoms.zeros(), Logits(self.dirichlet * room * has * (1.0 - has))),
            )

        return Coordinates.form(x.value.levels.map(of_level))


class Objective(Frozen):
    """``F`` (the top of this file), made with the weights of its priors.  Called, it is ``F``
    with the paths and the shares of an E-step held: the function of the coordinates a step
    takes the differential of."""

    priors: PriorTerms = eqx.field(default_factory=PriorTerms)

    def __call__(
        self, coordinates: Coordinates, model: Model, found: Expected, batch: Array
    ) -> Scalar:
        """``F`` at ``coordinates`` with the paths and the shares of ``found`` held."""
        scores = model.log_joint(coordinates, found.paths, batch)
        return -jnp.sum(found.shares * scores) - self.log_priors(coordinates)

    def potential(self, x: Point[Coordinates], model: Model, found: Expected) -> Scalar:
        """``F`` at ``x`` with the shares its own: the likelihood on the paths of ``found``,
        which is to be the E-step at ``x``, with the priors; up to a constant that depends
        on the numbers of atoms alone."""
        return -jnp.sum(found.log_likelihood) - self.log_priors(x.value)

    def log_priors(self, coordinates: Coordinates) -> Scalar:
        """``γ log p(θ) + α Σ log w``, up to a constant: ``−(γ d / 2) Σ ‖θ‖² + α Σ log w``."""
        squares = jx.zeros((), coordinates.levels.first.logits.value.dtype)
        for level in coordinates.levels:
            squares = squares + level.atoms.norm2()
        of_weights = jnp.sum(jnp.stack([jnp.sum(logged) for logged in coordinates.log_weights()]))
        return (
            -0.5 * self.priors.prior * coordinates.dimension * squares
            + self.priors.dirichlet * of_weights
        )
