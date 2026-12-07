"""Langevin dynamics of the atoms and the weights of a cascade, in the words of its geometry.

**The space.**  The walk moves one point of a Euclidean space.  Its ``Coordinates``
(``langevin.euclidean``) are, for every level, the atoms (``Shifts`` or ``AffineMaps``) and the
``Logits`` of their weights.  Three objects have such coordinates and are three types
(``clear.geometry``),

    x   Point[Coordinates]       where the walk is
    u   Tangent[Coordinates]     a move of it: the drift, the noise, a step
    ξ   Cotangent[Coordinates]   the partials of a function of it: ``dF``

A point and a tangent add to a point; a covector becomes a tangent only through a metric
(``EmpiricalFisher.sharp``).  Nothing here can be changed once made.

**The model** (CLAUDE.md §1).  A path takes one atom of every level and moves a state from the
origin, ``x_0 = 0``, ``x_{l+1} = x_l + s_l φ(x_l; θ)``, with ``φ = b`` for a shift and
``φ = b + A x`` for an affine map (``moves``); a datum is the endpoint seen through ``k_t``.
The rule is the type of the atoms.  Level 0 moves ``x_0 = 0``, so ``A x_0 = 0`` whatever ``A``
is: under the affine rule its atoms are ``Shifts``.  What does not move is the ``Model``
(``langevin.model``): the scales and ``t``.

**The E-step** (``expected``) is a function of the point and the data alone: for every datum
it finds its paths (``PathSearch`` of ``langevin.search``: a beam from the coarsest level
down, or every path) and their shares.  Nothing is carried from one step to the next but the
point, so a step can be taken on any batch of the data.

**The objective** (``objective``), with the shares held:

    F(x) = −Σ_n Σ_κ r_{n,κ} (log π_κ + log k_t(y_n − e_κ)) + (γ d / 2) Σ ‖θ‖² − α Σ log w(z),

whose differential at the point the shares were found at is that of the listed likelihood.
``Terms`` holds ``γ`` and ``α``.

**The metric** (``EmpiricalFisher``) is diagonal: for every coordinate, the sum over the data
of the squares of the partials of ``log p(y_n)`` in it, with the prior's own curvature,

    G^θ = γ d + Σ_n a_n²,        G^z = α (1 + Q w) + Σ_n (r_n − w)².

The sums over the data (``EmpiricalFisher.sums``).  Along a path the endpoint is affine in the
atom of level ``l`` with the others held: ``∂e/∂b_i = s_l M[:, i]`` and
``∂e/∂A_{ij} = s_l M[:, i] x_j``, with ``x`` the input state of the level and
``M = Π_{m > l} (I + s_m A_m)`` what the later levels do to a move of the state.  So for a path
``κ`` through the atom, with ``φ_j`` one of ``1`` (for ``b``) and ``x_j`` (for ``A``),
``g_κ = (s_l / t) (Mᵀ(y − e_κ))_i φ_j`` and ``h_κ = −(s_l² / t) ‖M[:, i]‖² φ_j²`` are the first
and second derivatives of ``log k_t(y − e_κ)``, and

    a = Σ_{κ ∋ k} r_κ g_κ,        ∂a/∂θ = Σ_{κ ∋ k} r_κ (g_κ² + h_κ) − a².

Which coordinates an atom has, and what its level does to ``M``, are asked of the atoms
(``gathered``, ``backed``).

**One step** (``stepped``), with ``c`` and ``ε`` of ``Pace``:

    x ← R(x + u),      u = −c (dF)^# + ε c div G⁻¹ + √(2 ε c) G^{−1/2} ξ,

an Euler step of the diffusion that keeps ``exp(−F / ε)``; ``R`` (``retracted``) shifts the
logits of a level so that ``z = log w``.

**Whether the walk is at rest** (``unrest``).  Over a stretch of steps every coordinate is
moved by the sum of its drifts, ``D``, and by noise of the variance ``v = Σ 2 ε c / G``.
Where the walk samples its law the drift is of the size of the noise, and ``|D| / √v`` is of
the order of one however long the stretch; on its way somewhere it grows with the stretch.

``as_cascade`` and ``parted`` are the way to and from the cascades of ``clear``, for scoring
and recording; no step takes it.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from clear import jx
from clear.cascade import Cascade
from clear.geometry import Cotangent, Frozen, Point, Tangent
from clear.jx import Scalar
from clear.measure import AtomicMeasure
from clear.metric import differential
from clear.observation import Gaussian
from clear.rule import Affine, Translation
from langevin.euclidean import AffineMaps, Atoms, Coordinates, Level, Logits, Shifts
from langevin.index import Paths
from langevin.model import Model
from langevin.search import Beam, PathSearch, Whole

__all__ = [
    "LEAST_LOGIT",
    "Beam",
    "EmpiricalFisher",
    "Expected",
    "Model",
    "Pace",
    "PathSearch",
    "Sway",
    "Terms",
    "Walk",
    "Whole",
    "as_cascade",
    "begun",
    "expected",
    "from_prior",
    "objective",
    "parted",
    "potential",
    "rested",
    "retracted",
    "stepped",
    "traced",
    "unrest",
]


LEAST_LOGIT = -80.0
"""No logit is left below this: ``exp(−80) ≈ 2·10⁻³⁵`` is a float32 that is not subnormal, so a
weight is never zero and its logarithm never ``−inf``."""


# ------------------------------------------------------------------------------ the model
def from_prior(
    key: PRNGKeyArray,
    depth: int,
    atoms: int,
    dimension: int,
    variance: float | Scalar,
    dtype: jx.DTypeLike = None,
    rho: float = 0.5,
    affine: bool = False,
) -> tuple[Model, Point[Coordinates]]:
    """A model at ``variance`` with the scales ``s_l = ρ^l``, and a point drawn from the prior:
    ``atoms`` atoms on each of ``depth`` levels, every coordinate ``N(0, 1/d)``, with equal
    weights (CLAUDE.md §1).  ``affine``: affine maps past level 0."""
    width = jnp.sqrt(jx.asarray(dimension, dtype))

    def level(index: int, level_key: PRNGKeyArray) -> Level:
        if affine and index > 0:
            shape = AffineMaps(
                jx.zeros((atoms, dimension), dtype), jx.zeros((atoms, dimension, dimension), dtype)
            )
        else:
            shape = Shifts(jx.zeros((atoms, dimension), dtype))
        even = jx.zeros((atoms,), dtype) - jnp.log(jx.asarray(atoms, dtype))
        return Level((1.0 / width) * shape.normal(level_key), Logits(even))

    keys = jx.split_key(key, depth)
    levels = tuple(level(index, keys[index]) for index in range(depth))
    return Model.geometric(depth, variance, rho, dtype), Point(Coordinates(levels))


# ----------------------------------------------------------------------------- the E-step
class Expected(Frozen):
    """What the E-step finds for a batch of ``B`` data at a point."""

    paths: Paths
    """``(B, S, L)``: for every datum, the atom its paths take on every level."""
    shares: Array
    """``(B, S)``: ``r_{n,κ}``, summing to one over a datum's paths."""
    log_likelihood: Array
    """``(B,)``: ``log Σ_κ π_κ k_t(y_n − e_κ)`` over a datum's paths."""


def expected(x: Point[Coordinates], model: Model, batch: Array, search: PathSearch) -> Expected:
    """The E-step at ``x`` for ``batch`` ``(B, d)``: the paths of every datum, found anew, and
    their shares.  A function of the point and the data, of nothing before them."""
    paths = search.found(x.value, model, batch)
    scores = model.log_joint(x.value, paths, batch)
    total = jx.logsumexp_last(scores)
    return Expected(paths, jnp.exp(scores - total[:, None]), total)


# --------------------------------------------------------------------------- the objective
class Terms(Frozen):
    """The weights of the terms of ``F``."""

    prior: float | Scalar = 1.0
    """``γ``: the prior of the atoms, ``(γ d / 2) Σ ‖θ‖²``.  At 1 every coordinate is
    ``N(0, 1/d)``."""
    dirichlet: float | Scalar = 1.0
    """``α``: the prior of the weights, ``−α Σ log w(z)``.  At 1 uniform on the simplex.  It
    must be positive: it is in the metric of the logits."""


def _log_priors(coordinates: Coordinates, terms: Terms) -> Scalar:
    """``γ log p(θ) + α Σ log w``, up to a constant: ``−(γ d / 2) Σ ‖θ‖² + α Σ log w``."""
    squares = jx.zeros((), coordinates.levels.first.logits.value.dtype)
    for level in coordinates.levels:
        squares = squares + level.atoms.norm2()
    of_weights = jnp.sum(jnp.stack([jnp.sum(odd) for odd in coordinates.log_weights()]))
    return -0.5 * terms.prior * coordinates.dimension * squares + terms.dirichlet * of_weights


def objective(
    coordinates: Coordinates, model: Model, found: Expected, batch: Array, terms: Terms
) -> Scalar:
    """``F`` at ``coordinates`` with the paths and the shares of ``found`` held (the top of
    this file)."""
    scores = model.log_joint(coordinates, found.paths, batch)
    held = jnp.sum(found.shares * scores)
    return -held - _log_priors(coordinates, terms)


def potential(x: Point[Coordinates], model: Model, found: Expected, terms: Terms) -> Scalar:
    """``F`` at ``x`` with the shares its own: the listed likelihood of ``found``, which is to
    be the E-step at ``x``, with the priors; up to a constant that depends on the
    numbers of atoms alone."""
    return -jnp.sum(found.log_likelihood) - _log_priors(x.value, terms)


# ------------------------------------------------------------------------------ the metric
class EmpiricalFisher(Frozen):
    """The metric at one point: diagonal in the coordinates, ``g(u, v) = Σ G u v`` (the top of
    this file).  Made once at the point (``at``), since ``G`` is a pass over the data."""

    weight: Coordinates
    """``G``, positive, for every coordinate."""
    slope: Coordinates
    """For every coordinate, the partial of its ``G`` in itself."""

    @staticmethod
    def sums(
        x: Point[Coordinates], model: Model, found: Expected, batch: Array
    ) -> tuple[Coordinates, Coordinates]:
        """What the data give the metric at ``x``, with ``found`` the E-step there: for every
        coordinate of every atom ``Σ_n a_n²``, and for every logit ``Σ_n (r_n − w)²``; and for
        every coordinate the partial of its sum in itself (the top of this file)."""
        coordinates = x.value
        odds = coordinates.log_weights()
        variance = model.variance
        states = model.reached(coordinates, found.paths)
        pulled = batch[:, None, :] - states.endpoint  # Mᵀ(y − e), from the last level back
        lengths = jx.ones(pulled.shape, batch.dtype)  # ‖M[:, i]‖²
        carried: Array | None = None  # M, (B, S, d, d); none: the identity
        sums: list[Level] = []
        slopes: list[Level] = []
        for level, its in coordinates.levels.reversed_items():
            atoms, through = its.atoms, found.paths[level]
            room, scale = atoms.count, model.scales[level]
            weights = jnp.exp(odds[level])
            first = (scale / variance) * pulled  # (B, S, d): g for b
            second = -(scale**2 / variance) * lengths  # h for b

            def squared(
                slope: Array, bend: Array, room: int = room, through: Array = through.value
            ) -> tuple[Array, Array]:
                """``Σ_n a²`` and its partial, from ``g`` and ``h`` of every path ``(B, S, …)``."""

                def of_datum(
                    share: Array, own: Array, curve: Array, passed: Array
                ) -> tuple[Array, Array]:
                    wide = share.reshape(share.shape + (1,) * (own.ndim - 1))
                    mean = jx.segment_sum(wide * own, passed, room)
                    curved = jx.segment_sum(wide * (own**2 + curve), passed, room) - mean**2
                    return mean**2, 2.0 * mean * curved

                each = jx.vmap(of_datum)(found.shares, slope, bend, through)
                return jnp.sum(each[0], axis=0), jnp.sum(each[1], axis=0)

            def tilted(
                share: Array, passed: Array, room: int = room, weights: Array = weights
            ) -> tuple[Array, Array]:
                held = jx.segment_sum(share, passed, room)
                off = held - weights
                turn = held * (1.0 - held) - weights * (1.0 - weights)
                return off**2, 2.0 * off * turn

            apart, turn = jx.vmap(tilted)(found.shares, through.value)
            of_logits = Logits(jnp.sum(apart, axis=0)), Logits(jnp.sum(turn, axis=0))
            square, slope = atoms.gathered(first, second, states.into(level), squared)
            sums.append(Level(square, of_logits[0]))
            slopes.append(Level(slope, of_logits[1]))
            if not coordinates.levels.is_first(level):  # one level back
                pulled, carried = atoms.backed(through, scale, pulled, carried)
                if carried is not None:
                    lengths = jnp.sum(carried**2, axis=-2)
        return Coordinates(tuple(reversed(sums))), Coordinates(tuple(reversed(slopes)))

    @classmethod
    def at(
        cls, x: Point[Coordinates], model: Model, found: Expected, batch: Array, terms: Terms
    ) -> EmpiricalFisher:
        """The metric at ``x``, with ``found`` the E-step there."""
        seen, turned = cls.sums(x, model, found, batch)
        firm = terms.prior * x.value.dimension
        odds = x.value.log_weights()
        weights: list[Level] = []
        slopes: list[Level] = []
        for level, its in seen.levels.items():
            has, room = jnp.exp(odds[level]), its.logits.count
            stiff = terms.dirichlet * (1.0 + room * has) + its.logits.value
            leans = terms.dirichlet * room * has * (1.0 - has)
            weights.append(Level(jx.tree_map(lambda held: firm + held, its.atoms), Logits(stiff)))
            bent = turned.levels[level]
            slopes.append(Level(bent.atoms, Logits(leans + bent.logits.value)))
        return cls(Coordinates(tuple(weights)), Coordinates(tuple(slopes)))

    def flat(self, u: Tangent[Coordinates]) -> Cotangent[Coordinates]:
        """``g(u, ·)``: ``G u``."""
        return Cotangent(jx.tree_pair(lambda held, value: held * value, self.weight, u.value))

    def sharp(self, xi: Cotangent[Coordinates]) -> Tangent[Coordinates]:
        """``ξ^#`` with ``g(ξ^#, v) = ⟨ξ, v⟩``: ``ξ / G``."""
        return Tangent(jx.tree_pair(lambda held, value: value / held, self.weight, xi.value))

    def inner(self, u: Tangent[Coordinates], v: Tangent[Coordinates]) -> Scalar:
        """``g(u, v)``."""
        return self.flat(u).value.dot(v.value)

    def spread(self) -> Coordinates:
        """The diagonal of ``G⁻¹``: the variance ``noise`` gives every coordinate."""
        return jx.tree_map(lambda held: 1.0 / held, self.weight)

    def correction(self) -> Tangent[Coordinates]:
        """``div G⁻¹``: for every coordinate the partial of ``1 / G`` in itself,
        ``−∂G / G²``.  What the drift of a diffusion with the covariance ``G⁻¹`` needs beside
        ``−(dF)^#`` to keep ``exp(−F)``."""
        return Tangent(
            jx.tree_pair(lambda held, turned: -turned / held**2, self.weight, self.slope)
        )

    def noise(self, key: PRNGKeyArray) -> Tangent[Coordinates]:
        """A tangent drawn with the covariance ``G⁻¹``: ``ξ / √G``, ``ξ`` standard normal."""
        standard = self.weight.normal(key)
        return Tangent(
            jx.tree_pair(lambda held, drawn: drawn / jnp.sqrt(held), self.weight, standard)
        )


# -------------------------------------------------------------------------------- the walk
class Pace(Frozen):
    """How a step is taken."""

    caution: float | Scalar = 0.1
    """``c``: the time of a step.  Chosen, not derived: the result must not change when it is
    halved."""
    noise: float | Scalar = 1.0
    """``ε``: the law the dynamics keep is ``exp(−F / ε)``.  At 1 the posterior."""


class Sway(Frozen):
    """What the steps since ``rested`` have done to every coordinate."""

    drift: Tangent[Coordinates]
    """The sum of the drifts of the steps."""
    variance: Coordinates
    """The sum of the variances of their noise, ``Σ 2 ε c / G``."""


class Walk(Frozen):
    """Where the dynamics are."""

    point: Point[Coordinates]
    time: Scalar
    """``τ``: the time gone by, ``c`` a step."""
    sway: Sway


def begun(x: Point[Coordinates]) -> Walk:
    """The dynamics at ``x``, before any step."""
    still = x.value.zeros()
    dtype = x.value.levels.first.logits.value.dtype
    return Walk(x, jx.zeros((), dtype), Sway(Tangent(still), still))


def rested(walk: Walk) -> Walk:
    """``walk`` with its time and the drift and noise of its steps set to none."""
    return begun(walk.point)


def unrest(walk: Walk) -> Scalar:
    """The largest over the coordinates of the drift of the steps since ``rested`` in
    standard deviations of their noise; 0 for the coordinates without noise."""
    ratios = jx.tree_pair(
        lambda moved, variance: jnp.where(
            variance > 0, jnp.abs(moved) / jnp.sqrt(jnp.maximum(variance, 1e-37)), 0.0
        ),
        walk.sway.drift.value,
        walk.sway.variance,
    )
    return jnp.max(jnp.stack([jnp.max(leaf) for leaf in jx.tree_leaves(ratios)]))


def retracted(x: Point[Coordinates]) -> Point[Coordinates]:
    """The point with the logits of every level shifted so that ``z = log w``, and none left
    below ``LEAST_LOGIT``.  The weights of the point are as they were, but for those so
    held."""

    def shifted(given: Array) -> Array:
        return jnp.maximum(given - jx.logsumexp(given), LEAST_LOGIT)

    levels = tuple(
        Level(level.atoms, Logits(shifted(level.logits.value))) for level in x.value.levels
    )
    return Point(Coordinates(levels))


def stepped(
    walk: Walk,
    model: Model,
    batch: Array,
    key: PRNGKeyArray,
    terms: Terms,
    pace: Pace,
    search: PathSearch,
) -> tuple[Walk, Scalar]:
    """One step on ``batch`` (the top of this file), and the potential at the point the step
    was taken from."""
    x = walk.point
    found = expected(x, model, batch, search)

    def held(coordinates: Coordinates) -> Scalar:
        return objective(coordinates, model, found, batch, terms)

    xi = differential(held, x)[1]
    metric = EmpiricalFisher.at(x, model, found, batch, terms)
    drift = (-pace.caution) * metric.sharp(xi) + (pace.noise * pace.caution) * metric.correction()
    shake = jnp.sqrt(2.0 * pace.noise * pace.caution) * metric.noise(key)
    after = retracted(x + (drift + shake))
    sway = Sway(
        walk.sway.drift + drift,
        walk.sway.variance + (2.0 * pace.noise * pace.caution) * metric.spread(),
    )
    time = walk.time + jx.asarray(pace.caution, walk.time.dtype)
    return Walk(after, time, sway), potential(x, model, found, terms)


def traced(
    walk: Walk,
    model: Model,
    batch: Array,
    key: PRNGKeyArray,
    terms: Terms,
    pace: Pace,
    search: PathSearch,
    steps: int,
) -> tuple[Walk, Array]:
    """``steps`` steps on ``batch``, and the potential each was taken from, ``(steps,)``."""

    def advanced(present: Walk, step_key: PRNGKeyArray) -> tuple[Walk, Scalar]:
        return stepped(present, model, batch, step_key, terms, pace, search)

    return jx.scan(advanced, walk, jx.split_key(key, steps))


# ------------------------------------------------------------- to and from ``clear``
def as_cascade(model: Model, x: Point[Coordinates]) -> Cascade[Array, Array]:
    """The cascade of ``clear`` with the atoms and the weights of ``x``, for scoring and
    recording: the translation rule where every level is of shifts, else the affine rule with
    an atom held as ``[b A]`` and ``A = 0`` for a shift."""
    coordinates = x.value
    dimension = coordinates.dimension
    rule = Translation(dimension) if coordinates.translated else Affine(dimension)

    def held(atoms: Atoms) -> Array:
        if isinstance(atoms, AffineMaps):
            return Affine.atom(atoms.offset, atoms.matrix)
        if coordinates.translated:
            return atoms.value
        still = jx.zeros((atoms.count, dimension, dimension), atoms.value.dtype)
        return Affine.atom(atoms.value, still)

    levels = tuple(
        AtomicMeasure[Array](held(level.atoms), jnp.exp(odd), jx.ones(odd.shape, bool))
        for level, odd in zip(coordinates.levels, coordinates.log_weights(), strict=True)
    )
    scales = jnp.stack(tuple(model.scales))
    return Cascade(levels, rule, Gaussian(model.variance), scales)


def parted(cascade: Cascade[Array, Array]) -> tuple[Model, Point[Coordinates]]:
    """A cascade of ``clear`` as what stays and what moves.  ``as_cascade`` gives it back, but
    for the ``A`` of level 0 under the affine rule, which the model does not read and is left
    out."""
    if not isinstance(cascade.observation, Gaussian):
        raise TypeError("the closed forms here are those of Gaussian noise")
    if not isinstance(cascade.rule, Translation | Affine):
        raise TypeError("the rule is a translation or affine")
    affine = isinstance(cascade.rule, Affine)

    def placed(index: int, atoms: Array) -> Atoms:
        if affine and index > 0:
            return AffineMaps(Affine.offset(atoms), Affine.matrix(atoms))
        return Shifts(Affine.offset(atoms) if affine else atoms)

    levels = tuple(
        Level(
            placed(index, level.atoms),
            Logits(jnp.maximum(jnp.log(jnp.maximum(level.weights, 1e-37)), LEAST_LOGIT)),
        )
        for index, level in enumerate(cascade.levels)
    )
    return Model(cascade.scales, cascade.observation.variance), Point(Coordinates(levels))
