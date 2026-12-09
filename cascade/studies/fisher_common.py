"""What the scripts on the metric of the walk share: the points they start from, and the whole
empirical Fisher metric, which the walk itself does not have.

**The whole metric** (``Whole``).  ``G = D + AᵀA``: ``D`` the diagonal of the priors
(``PriorTerms.form``) and ``A`` ``(N, m)`` the partials of ``log p(y_n)`` on the paths of the
E-step in every one of the ``m`` coordinates, one row per datum.  There are fewer data than
coordinates, so ``G`` is never formed or inverted: with ``K = I + A D⁻¹ Aᵀ`` ``(N, N)``,

    G⁻¹ = D⁻¹ − D⁻¹ Aᵀ K⁻¹ A D⁻¹,

and a draw with the covariance ``G⁻¹`` is ``G⁻¹ (D^{1/2} ζ + Aᵀ η)`` for standard normal ``ζ``
``(m,)`` and ``η`` ``(N,)``.  ``div G⁻¹`` is not worked out and is given as zero: a walk with
noise in this metric does not keep its law exactly.

**The Gauss–Newton metric** (``Gauss``).  A datum gives the whole metric one direction,
``a_n``, whatever ``d``; it gives the Hessian ``d`` of them for every path.  With ``J_κ``
``(d, m)`` the partials of the endpoint of the path ``κ`` in the coordinates of the atoms,

    G = D + Σ_n Σ_κ r_κ J_κᵀ J_κ / t        (and for the logits the diagonal of ``Diagonal``),

which is what ``Σ_κ r_κ g_κ g_κᵀ`` is on average over ``y`` given the path: the Hessian of
the function of the M-step without the part that the residuals multiply.  It is a matrix
``(m, m)``, formed and inverted as one: a reference for small scenes, not a step of a fit.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Cotangent, Frozen, Point, Tangent
from cascade.base.index import Paths
from cascade.base.riemannian import DiagonalMetric
from cascade.density.euclidean import AffineMaps, Coordinates, Level, Logits, Shifts
from cascade.density.expectation import Expected
from cascade.density.model import Model
from cascade.density.objective import PriorTerms
from cascade.dynamics.metric import BlockedMetric, Blocks, Diagonal
from cascade.laws.gaussian import Gaussian


# ----------------------------------------------------------------------------- the points
def drawn_scene(
    d: int, ks: list[int], n: int, t: float, away: float, seed: int, real: jx.DTypeLike
) -> tuple[Model, Point[Coordinates], Array]:
    """A truth of the prior under the affine rule with equal weights, data drawn from it at
    ``t``, and the point: the truth with every coordinate of its atoms moved by ``away`` of
    its own size."""
    rng = np.random.default_rng(seed)
    model = Model.geometric(len(ks), Gaussian(jx.asarray(t, real)), dtype=real)

    def level(index: int, atoms: int, off: float) -> Level:
        b = rng.normal(size=(atoms, d)) / np.sqrt(d)
        a = rng.normal(size=(atoms, d, d)) / np.sqrt(d)
        b = b + off * rng.normal(size=b.shape) / np.sqrt(d)
        a = a + off * rng.normal(size=a.shape) / np.sqrt(d)
        held = Shifts(jx.asarray(b, real)) if index == 0 else AffineMaps(jx.asarray(b, real), jx.asarray(a, real))  # fmt: skip
        return Level(held, Logits(jx.full((atoms,), -math.log(atoms), real)))

    state = rng.bit_generator.state
    truth = Coordinates(tuple(level(i, k, 0.0) for i, k in enumerate(ks)))
    rng.bit_generator.state = state  # the same draws, then moved
    start = Coordinates(tuple(level(i, k, away) for i, k in enumerate(ks)))
    paths = Paths(jx.asarray(np.stack([rng.integers(0, k, n) for k in ks], axis=-1)))
    ends = model.reached(truth, paths).endpoint
    data = ends + np.sqrt(t) * jx.asarray(rng.normal(size=ends.shape), real)
    return model, Point(start), data


def recorded_scene(
    snapshot: str, scene: str, t: float, sigma: float, seed: int, real: jx.DTypeLike
) -> tuple[Model, Point[Coordinates], Array]:
    """The point of a snapshot of a recorded run (``cascade/fit.py``), and the data
    its walk saw at ``t``: the same draw of the blur as the run's."""
    held, given = np.load(snapshot), np.load(scene)
    scales, data = given["scales"], jx.asarray(given["data"], real)
    d = data.shape[1]
    blur = jx.normal(jx.key(seed + 7), data.shape, jnp.float32)
    data = data + np.sqrt(max(t - sigma**2, 0.0)) * blur.astype(real)

    def level(index: int) -> Level:
        atoms, weights = held[f"atoms_{index}"], held[f"weights_{index}"]
        b = jx.asarray(atoms[:, :d], real)
        turns = jx.asarray(atoms[:, d:].reshape(len(atoms), d, d), real)
        logits = Logits(jx.asarray(np.log(np.maximum(weights, 1e-35)), real))
        return Level(Shifts(b) if index == 0 else AffineMaps(b, turns), logits)

    levels = tuple(level(index) for index in range(len(scales)))
    return (
        Model(jx.asarray(scales, real), Gaussian(jx.asarray(t, real)), jx.asarray(t, real)),
        Point(Coordinates(levels)),
        data,
    )


# ----------------------------------------------------------------------- the whole metric
def marginal_scores(x: Point[Coordinates], model: Model, found: Expected, batch: Array) -> Array:
    """``A`` ``(N, m)``: for every datum the partials of ``log p(y_n)`` on its paths of
    ``found`` in every coordinate."""
    flat, shaped = jx.ravel(x.value)

    def log_p(vector: Array, paths: Array, datum: Array) -> jx.Scalar:
        return jx.logsumexp(model.log_joint(shaped(vector), Paths(paths[None]), datum[None])[0])

    return jx.vmap(jx.grad(log_p), (None, 0, 0))(flat, found.paths.value, batch)


class WholeMetric(Frozen):
    """``G = D + AᵀA`` at a point (the top of this file): the same four maps as
    ``DiagonalMetric``, and ``lowered``."""

    scores: Array
    """``A`` ``(N, m)``."""
    prior: Array
    """``D`` ``(m,)``."""
    root: Array
    """``(N, N)`` lower, ``root rootᵀ = I + A D⁻¹ Aᵀ``."""
    like: Coordinates

    def inverse(self, flat: Array) -> Array:
        """``G⁻¹`` of a vector of the coordinates."""
        eased = flat / self.prior
        within = jx.solve_triangular(self.root, self.scores @ eased)
        return eased - (self.scores.T @ jx.solve_triangular(self.root, within, True)) / self.prior

    def sharp(self, xi: Cotangent[Coordinates]) -> Tangent[Coordinates]:
        flat, shaped = jx.ravel(xi.value)
        return Tangent(shaped(self.inverse(flat)))

    def lowered(self, u: Tangent[Coordinates]) -> Cotangent[Coordinates]:
        """``G u``."""
        flat, shaped = jx.ravel(u.value)
        return Cotangent(shaped(self.prior * flat + self.scores.T @ (self.scores @ flat)))

    def cometric(self) -> Coordinates:
        """The diagonal of ``G⁻¹``."""
        half = jx.solve_triangular(self.root, self.scores / self.prior)
        return jx.ravel(self.like)[1](1.0 / self.prior - jnp.sum(half**2, axis=0))

    def divergence(self) -> Tangent[Coordinates]:
        """Zero: not worked out (the top of this file)."""
        return Tangent(self.like.zeros())

    def noise(self, key: PRNGKeyArray) -> Tangent[Coordinates]:
        """A tangent drawn with the covariance ``G⁻¹``."""
        of_prior, of_data = jx.split_key(key, 2)
        dtype = self.prior.dtype
        drawn = jnp.sqrt(self.prior) * jx.normal(of_prior, self.prior.shape, dtype)
        drawn = drawn + self.scores.T @ jx.normal(of_data, self.scores.shape[:1], dtype)
        return Tangent(jx.ravel(self.like)[1](self.inverse(drawn)))


class Whole(Frozen):
    """The whole empirical Fisher metric with the priors (the top of this file)."""

    def at(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, priors: PriorTerms
    ) -> WholeMetric:
        """The metric at ``x``, with ``found`` the E-step there."""
        scores = marginal_scores(x, model, found, batch)
        prior = jx.ravel(priors.form(x).weight)[0]
        within = jx.eye(scores.shape[0], scores.dtype) + (scores / prior) @ scores.T
        return WholeMetric(scores, prior, jx.cholesky(within), x.value)


# ---------------------------------------------------------------- the Gauss–Newton metric
class DenseMetric(Frozen):
    """A metric at a point held by the whole matrix of its inverse."""

    inverse: Array
    """``G⁻¹`` ``(m, m)``."""
    root: Array
    """``(m, m)`` lower, ``root rootᵀ = G⁻¹``."""
    like: Coordinates

    def sharp(self, xi: Cotangent[Coordinates]) -> Tangent[Coordinates]:
        flat, shaped = jx.ravel(xi.value)
        return Tangent(shaped(self.inverse @ flat))

    def cometric(self) -> Coordinates:
        return jx.ravel(self.like)[1](jx.diagonal(self.inverse))

    def divergence(self) -> Tangent[Coordinates]:
        """Zero: not worked out."""
        return Tangent(self.like.zeros())

    def noise(self, key: PRNGKeyArray) -> Tangent[Coordinates]:
        drawn = jx.normal(key, self.inverse.shape[:1], self.inverse.dtype)
        return Tangent(jx.ravel(self.like)[1](self.root @ drawn))


class Gauss(Frozen):
    """The Gauss–Newton metric with the priors (the top of this file)."""

    chunk: int = 50
    """The data whose ``J`` are held at once."""

    def at(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, priors: PriorTerms
    ) -> DenseMetric:
        """The metric at ``x``, with ``found`` the E-step there."""
        flat, shaped = jx.ravel(x.value)
        size = flat.shape[0]

        def ends(vector: Array, paths: Array) -> Array:
            return model.reached(shaped(vector), Paths(paths)).endpoint  # (S, d)

        def added(total: Array, some: tuple[Array, Array]) -> tuple[Array, None]:
            paths, shares = some  # (C, S, L), (C, S)
            partials = jx.vmap(jx.jacobian_reverse(ends), (None, 0))(flat, paths)  # (C, S, d, m)
            rows = (jnp.sqrt(shares)[..., None, None] * partials).reshape(-1, size)
            return total + rows.T @ rows, None

        whole = (batch.shape[0] // self.chunk) * self.chunk
        if whole != batch.shape[0]:
            raise ValueError(f"the data are to come in chunks of {self.chunk}")

        def split(held: Array) -> Array:
            return held.reshape(-1, self.chunk, *held.shape[1:])

        of_data = (
            jx.scan(
                added,
                jx.zeros((size, size), flat.dtype),
                (split(found.paths.value), split(found.shares)),
            )[0]
            / model.seen.temperature
        )
        diagonal = jx.ravel(Diagonal().at(x, model, found, batch, priors).weight)[0]
        prior = jx.ravel(priors.form(x).weight)[0]
        marked = tuple(
            Level(level.atoms.zeros(), Logits(jx.ones((level.logits.count,), flat.dtype)))
            for level in x.value.levels
        )
        is_logit = jx.ravel(Coordinates(marked))[0]
        matrix = of_data + jnp.diag(jnp.where(is_logit > 0, diagonal, prior))
        inverted = jx.inverse(matrix)
        inverse = 0.5 * (inverted + inverted.T)
        return DenseMetric(inverse, jx.cholesky(inverse), x.value)


type Studied = Diagonal | Blocks | Whole | Gauss
"""A metric of the studies: the two of the walk and the two references of this file."""

type StudiedAt = DiagonalMetric[Coordinates] | BlockedMetric | WholeMetric | DenseMetric
"""What a metric of the studies is at a point."""
