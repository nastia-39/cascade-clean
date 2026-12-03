"""The metrics that come from the model: the Fisher information of its parameters.

With the responsibilities frozen (ALGORITHM.md §3), the two updates of the descent are each
one step of length one along the gradient of the frozen objective, in the metric of this file
that belongs to the parameter:

* weights of a level, ``FisherRao``: ``w + ∇ℓ`` is ``w_k ← (1/N) Σ_n ρ_{n,k}`` (§3 step 2);
* atoms, ``Fisher``: ``θ + ∇Q`` is the minimizer of the least-squares problem of §3 step 3,
  exactly when the endpoints are affine in the atoms that move (one level of the affine rule
  with the others held; every level of the translation rule at once).

The data reach the atoms through the endpoints only, so both the metric and the differential
of ``Q`` are written once, for any rule, on ``clear.endpoints.Endpoints``:

    g_θ(u, v) = Σ_κ N_κ h(J u, J v) + λ ⟨u, v⟩          Fisher.inner
    dQ_θ      = Jᵀ ξ − λ θ                              frozen_differential

They are as fast as the ``push`` and ``pull`` of the endpoints they are given.  ``sharp`` is
left to the subclasses.  What a fit runs on is the closed form of its rule
(``TranslationFisher``).  ``SolvedFisher`` solves the system as it stands, one pass of ``flat``
per coordinate: it is what the closed forms are tested against and is not to be used in a fit.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .endpoints import Endpoints, JointEndpoints, LevelEndpoints, TranslationEndpoints
from .geometry import Cotangent, Point, Tangent
from .jx import Scalar
from .metric import Metric, conjugate_sharp, solved_sharp
from .observation import Gaussian

__all__ = [
    "ConjugateFisher",
    "Fisher",
    "FisherRao",
    "SolvedFisher",
    "TranslationFisher",
    "frozen_differential",
    "joint_information",
    "level_information",
    "translation_information",
]


class FisherRao(Metric[Array]):
    """The Fisher information of the weights of one level, ``g_w(u, v) = Σ_k u_k v_k / w_k``.

    A point is the weights ``w`` ``(slots,)``; a tangent is a change of them that keeps their
    sum and is zero where the weight is.  It is the information of the law of the atom drawn:
    ``E_k[(∂ log w_k · u)(∂ log w_k · v)]`` with ``k`` drawn by ``w``."""

    def inner(self, x: Point[Array], u: Tangent[Array], v: Tangent[Array]) -> Scalar:
        held = x.value > 0
        return jnp.sum(jnp.where(held, u.value * v.value / jnp.where(held, x.value, 1.0), 0.0))

    def sharp(self, x: Point[Array], xi: Cotangent[Array]) -> Tangent[Array]:
        """``w_k (ξ_k − ξ̄)`` with ``ξ̄ = Σ_j w_j ξ_j / Σ_j w_j``: the sum of the weights is
        kept, and a slot without weight is not moved."""
        mean = jnp.sum(x.value * xi.value) / jnp.sum(x.value)
        return Tangent(x.value * (xi.value - mean))


class Fisher[P](Metric[P]):
    """The Fisher information about parameters ``θ`` of type ``P`` that move the endpoints of
    paths, with the paths' share of the data frozen, plus the precision of a Gaussian prior:

        g_θ(u, v) = Σ_κ N_κ h(J_κ u, J_κ v) + λ ⟨u, v⟩,        J_κ = ∂e_κ / ∂θ,

    with ``h`` the information a datum carries about the endpoint it is seen from
    (``Observation.information``) and ``N_κ = Σ_n r_{n,κ}`` the data on the path ``κ``.  It is
    the metric ``h`` on the endpoints pulled back to the parameters by ``θ ↦ e_κ(θ)``, summed
    over the data.

    ``sharp`` is left to the subclasses: the closed form of a rule, or ``SolvedFisher``."""

    endpoints: Endpoints[P]
    """``θ ↦ e``, with ``J`` and ``Jᵀ``."""
    masses: Array
    """``(paths,)``: ``N_κ``."""
    observed: Metric[Array]
    """``h``: the information about one endpoint."""
    precision: float | Scalar
    """``λ``: the precision of the prior on every coordinate of ``θ``."""

    def inner(self, x: Point[P], u: Tangent[P], v: Tangent[P]) -> Scalar:
        at = Point(self.endpoints.at(x.value))
        along_u, along_v = self.endpoints.push(x, u), self.endpoints.push(x, v)
        seen = jx.vmap(self.observed.inner)(at, along_u, along_v)
        return jnp.sum(self.masses * seen) + self.precision * jx.tree_vdot(u.value, v.value)

    def flat(self, x: Point[P], u: Tangent[P]) -> Cotangent[P]:
        """``Jᵀ (N_κ h♭(J u))_κ + λ u``."""
        at = Point(self.endpoints.at(x.value))
        lowered = jx.vmap(self.observed.flat)(at, self.endpoints.push(x, u))
        seen = self.endpoints.pull(x, Cotangent(self.masses[:, None] * lowered.value))
        return Cotangent(jx.tree_add(seen.value, jx.tree_scale(self.precision, u.value)))


def frozen_differential[P](metric: Fisher[P], x: Point[P], score: Cotangent[Array]) -> Cotangent[P]:
    """``dQ_θ = Jᵀ ξ − λ θ``: the differential of the frozen objective of §3 step 3,

        Q(θ) = Σ_n Σ_κ r_{n,κ} log p(y_n | e_κ(θ)) − (λ/2) ‖θ‖²,

    from ``score``, ``ξ_κ = Σ_n r_{n,κ} ∂_e log p(y_n | e_κ)`` ``(paths, d)``: what the data on
    each path say about its endpoint (``Observation.score``, summed).  ``metric.gradient`` of
    ``Q`` is then ``metric.sharp`` of this, with no pass of autodiff through ``Q``."""
    seen = metric.endpoints.pull(x, score)
    return Cotangent(jx.tree_add(seen.value, jx.tree_scale(-metric.precision, x.value)))


class SolvedFisher[P](Fisher[P]):
    """``Fisher`` with ``sharp`` solved from ``flat`` alone (``metric.solved_sharp``), for any
    rule and any observation.  One pass per coordinate and a dense solve: the reference the
    closed forms are tested against, far too slow for a fit."""

    def sharp(self, x: Point[P], xi: Cotangent[P]) -> Tangent[P]:
        return solved_sharp(self, x, xi)


class ConjugateFisher[P](Fisher[P]):
    """``Fisher`` with ``sharp`` by conjugate gradients on ``flat`` (``metric.conjugate_sharp``),
    for any rule and any observation: the matrix of the metric is never formed, only applied,
    at the cost of one ``push`` and one ``pull`` of the endpoints per product."""

    tolerance: float = eqx.field(static=True)
    """The iteration stops when the residual is below this fraction of the covector."""
    most: int = eqx.field(static=True)
    """Or after this many products."""

    def sharp(self, x: Point[P], xi: Cotangent[P]) -> Tangent[P]:
        return conjugate_sharp(self, x, xi, self.tolerance, self.most)[0]


class TranslationFisher(Fisher[tuple[Array, ...]]):
    """``Fisher`` for the atoms of every level of the translation rule at once, seen through
    Gaussian noise of variance ``t``, with ``sharp`` in closed form (ALGORITHM.md §3.3).

    The endpoints are linear in the atoms (``TranslationEndpoints``), so the metric is one
    small matrix, the same for every coordinate of the atoms:

        g(u, v) = Σ_i u_iᵀ (C / t + λ I) v_i,        C = Σ_κ N_κ c_κ c_κᵀ.

    ``sharp`` solves with it through the singular values of ``√N_κ c_κ``, as the update it
    replaces does: the scales put the eigenvalues of ``C`` orders of magnitude apart, and from
    ``C`` itself the small ones would be lost in float32."""

    linear: TranslationEndpoints
    """``e = c B``: ``endpoints``, with its type visible."""
    variance: float | Scalar
    """``t``."""

    def __init__(
        self,
        endpoints: TranslationEndpoints,
        masses: Array,
        observed: Metric[Array],
        precision: float | Scalar,
        variance: float | Scalar,
    ) -> None:
        self.endpoints = endpoints
        self.masses = masses
        self.observed = observed
        self.precision = precision
        self.linear = endpoints
        self.variance = variance

    def weighted_incidence(self) -> Array:
        """``√N_κ c_κ``, ``(paths, atoms)`` with at least as many rows as columns: the factor
        ``F`` of ``C = Fᵀ F``."""
        factor = jnp.sqrt(self.masses)[:, None] * self.linear.incidence
        return jx.pad_rows(factor, max(0, factor.shape[1] - factor.shape[0]))

    def sharp(
        self, x: Point[tuple[Array, ...]], xi: Cotangent[tuple[Array, ...]]
    ) -> Tangent[tuple[Array, ...]]:
        values, vectors = jx.singular(self.weighted_incidence())
        spectrum = values * values / self.variance + self.precision
        covector = self.linear.stacked(xi.value)
        raised = vectors.T @ ((vectors @ covector) / spectrum[:, None])
        return Tangent(self.linear.unstacked(raised))


def level_information[A, Y](
    cascade: Cascade[A, Y], level: int, paths: Array, masses: Array
) -> SolvedFisher[A]:
    """The reference ``Fisher`` for the atoms of one level, those of the other levels held (the
    step of §3 for the affine rule).  ``paths`` ``(paths, L)`` with the data ``masses``
    ``(paths,)`` on them."""
    endpoints = LevelEndpoints(cascade, level, paths)
    information = cascade.observation.information()
    return SolvedFisher(endpoints, masses, information, cascade.prior_precision)


def joint_information[A, Y](
    cascade: Cascade[A, Y], paths: Array, masses: Array
) -> SolvedFisher[tuple[A, ...]]:
    """The reference ``Fisher`` for the atoms of every level at once (the step of §3 for the
    translation rule)."""
    endpoints = JointEndpoints(cascade, paths)
    information = cascade.observation.information()
    return SolvedFisher(endpoints, masses, information, cascade.prior_precision)


def translation_information[Y](
    cascade: Cascade[Array, Y], paths: Array, masses: Array
) -> TranslationFisher:
    """``TranslationFisher`` for a cascade of the translation rule seen through Gaussian noise:
    what a fit runs on.  ``paths`` ``(paths, L)`` with the data ``masses`` ``(paths,)``."""
    observation = cascade.observation
    if not isinstance(observation, Gaussian):
        raise TypeError("the closed form is that of Gaussian noise")
    return TranslationFisher(
        TranslationEndpoints.along(cascade, paths),
        masses,
        observation.information(),
        cascade.prior_precision,
        observation.variance,
    )
