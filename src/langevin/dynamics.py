"""Langevin dynamics of the atoms and their weights on lists of paths, under Gaussian noise,
for the translation rule and the affine rule: the support is fixed and the atoms and the
weights are sampled, not fitted.

**The model.**  Every level holds ``Q`` atoms from the start; nothing is created or removed.
The weights of level ``l`` are ``w_l = softmax(z_l)`` of logits ``z_l``, one for each atom.  A
path takes one atom of every level and moves the state from ``x_0 = 0`` by
``x_{l+1} = x_l + s_l φ(x_l; θ)``, ``φ = b`` for a translation and ``φ = b + A x`` for an affine
atom ``[b A]`` (``reached``).  Each datum sums over its list of paths (``clear.lists``), kept as
its heaviest and brought up to date after every step.

**One objective** (``surface``).  With the paths of the lists and their responsibilities ``r``
held, everything that moves the walk is the gradient of one function of the atoms and the
logits,

    F(θ, z) = −Σ_n Σ_κ r_{n,κ} [log k_t(y_n − e_κ(θ)) + Σ_l log w_{l,κ_l}(z)]
              + (γ d / 2) Σ ‖θ‖² − α Σ_l Σ_k log w_{l,k}(z),

the gradient of ``−Σ_n log Σ_κ π_κ k_t(y_n − e_κ)`` on the lists, the prior of the atoms (every
coordinate ``N(0, 1/d)``, at the weight ``γ``, ``Pace.prior``) and the prior of the weights
(``Pace.dirichlet``).  The logits of a level, up
to their common shift, which changes nothing, have the volume ``Π_k w_k dz`` for ``dw`` on the
simplex, so the law ``exp(−F / ε)`` of the logits is the law ``Π_k w_k^(α/ε − 1) p_t(y | w)^(1/ε)``
of the weights: at ``α = ε = 1`` the posterior under the uniform prior on the simplex.  The
gradient is taken by automatic differentiation of ``surface``.

**The step** (``stepped``).  For any positive ``D(x)`` the dynamics
``dx = [−D ∇F + ε ∇·D] dτ + √(2 ε D) dB`` keep ``exp(−F / ε)``: the density moves by
``∂p = ∇·(D (p ∇F + ε ∇p))``, of which the bracket is none at that law.  Every coordinate ``x``,
of an atom or a logit, takes the Euler step of these with its own ``D = c / G``
(``Pace.caution``):

    x ← x − D ∂F/∂x + ε ∂D/∂x + √(2 ε D) ξ,        ξ ~ N(0, 1).

After it the logits of a level are shifted so that ``z = log w``, which takes out the part of
the noise along the common shift, and none is left below ``LEAST_LOGIT``.  The time of the walk
is counted ``c`` a step.

**The metric of the data that are there** (``observed``).  ``G`` is the diagonal of the Fisher
information with the data that are there in place of the mean over the model, and the
curvature of the priors.  With ``a_n = ∂ log p_t(y_n) / ∂θ`` for a coordinate ``θ`` of an atom,
and ``r_{nk}`` the responsibility of the atom ``k`` for the datum ``n``,

    G_θ = γ d + Σ_n a_n²,      G_z[k] = α (1 + Q w_k) + Σ_n (r_{nk} − w_k)²,

sums of the squares of the gradients of ``log p(y_n)``, and the curvature of the priors (for
the logits a bound on it, and ``α`` more).  For a translation
``a_{nk} = (s_l / t) Σ_{κ ∋ k} r_{nκ} (y_n − e_κ)``; for an affine atom the residual is pulled back
through the later levels and multiplied by ``(1, x_l)`` (``observed``).  ``∂G/∂x`` is in closed
form from the same sums.  Where the data are as the model draws them this is the Fisher
information; an atom of weight ``10⁻⁵`` that 200 data are on has ``G_z ≈ 200`` for a slope of
200.  ``G`` is a function of where the walk is and of nothing drawn, so the law is kept.

**The affine rule.**  Level 0 moves ``x_0 = 0``, so the ``A`` of its atoms is no parameter of the
model: it is zero and is not walked (``_read``).

**Whether the walk is at rest** (``Sway``, ``unrest``).  Under the law the walk keeps the mean
of ``∂F/∂x`` is none for every coordinate ``x``, an atom's or a logit, though ``F`` does not
fall and the gradient is not small: the drift is balanced by the noise.  Over a stretch of
steps a coordinate is moved ``D = −Σ h ∂F/∂x`` by the drift and has the variance
``v = Σ 2 ε h`` from the noise, ``h`` its step; it has gone ``D`` and the noise, and in the law
it stays within the law's width, so ``D`` is the noise back, about ``N(0, v)``, once the stretch
is long, and less for a coordinate that is slow.  ``unrest`` is the largest ``|D| / √v`` over
the coordinates: of the order of the largest of that many standard normals at rest, and
growing as the root of the number of steps where a coordinate has a mean drift.  Without noise
there is none to measure by and it is 0.

**Paths found from the coarsest level down** (``sought``): the lists a walk starts from, and
those of data scored against a fit.

**The amplitude of the noise.**  The noise is ``√(2 ε D) ξ`` and the stationary law
``exp(−F / ε)`` (``Pace.noise``).  ``ε = 1`` samples the posterior, and at a hot ``t``
that is the prior: atoms at radius 1.  ``ε < 1`` is for the search: at a hot ``t`` the atoms of
a level are then within ``√ε`` of one point, and they part as ``t`` falls.  Chosen, not derived.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from clear import jx
from clear.cascade import Cascade
from clear.em import Responsibilities, e_step
from clear.geometry import Point
from clear.jx import Scalar
from clear.lists import PathLists, updated
from clear.measure import AtomicMeasure
from clear.observation import Gaussian
from clear.rule import Affine, Rule, Translation

__all__ = [
    "LEAST_LOGIT",
    "Pace",
    "Sway",
    "Walk",
    "begun",
    "every",
    "cooled",
    "force",
    "from_prior",
    "observed",
    "potential",
    "reached",
    "rested",
    "sought",
    "stepped",
    "surface",
    "traced",
    "unrest",
    "weight_prior",
]


class Pace(eqx.Module):
    """How a step is taken."""

    caution: float | Scalar = 0.1
    """``c``: every coordinate moves with ``D = c / G`` (the top of this file).  Chosen, not
    derived: the result must not change when it is halved."""
    prior: float | Scalar = 1.0
    """``γ``: the weight of the prior of the atoms in the objective, ``(γ d / 2) Σ ‖θ‖²``.  At 1
    it is the prior, every coordinate ``N(0, 1/d)``."""
    noise: float | Scalar = 1.0
    """``ε``: the law the dynamics keep is ``exp(−F / ε)``.  At 1 that is the posterior of the
    atoms and the weights; below 1 it is sharper, and the noise is a device of the search."""
    dirichlet: float | Scalar = 1.0
    """``α``: the weight of the prior of the weights in the objective, ``−α Σ log w(z)``.  At 1
    it is uniform on the simplex.  It must be positive: it is in ``G`` of the logits."""


class Sway(eqx.Module):
    """What the drift has moved every coordinate by, and the variance the noise has given it,
    over the steps since they were last set to none (``unrest``)."""

    atoms: tuple[Array, ...]
    """For each level, of the shape of its atoms: ``−Σ D ∂F/∂θ``."""
    logits: tuple[Array, ...]
    """For each level ``(slots,)``: ``−Σ D ∂F/∂z``."""
    shaken: tuple[Array, ...]
    """For each level, of the shape of its atoms: the variance of the noise of each coordinate,
    ``Σ 2 ε D``."""
    tossed: tuple[Array, ...]
    """For each level ``(slots,)``: the variance of the noise of the logit, ``Σ 2 ε D``."""


class Walk(eqx.Module):
    """Where the dynamics are."""

    cascade: Cascade[Array, Array]
    lists: PathLists
    """The lists, up to date with the cascade."""
    found: Responsibilities
    """The E-step at this cascade on these lists."""
    time: Scalar
    """``τ``: the time gone by, ``c`` a step."""
    logits: tuple[Array, ...] | None = None
    """For each level ``(slots,)``: ``z_l = log w_l``, of which the weights of the cascade are
    the ``softmax``.  ``None``: the logarithms of those weights."""
    sway: Sway | None = None
    """The drift and the noise of the steps so far; ``None``: none yet."""


def from_prior(
    key: PRNGKeyArray,
    depth: int,
    atoms: int,
    dimension: int,
    variance: float | Scalar,
    dtype: jx.DTypeLike = None,
    rho: float = 0.5,
    affine: bool = False,
) -> Cascade[Array, Array]:
    """``atoms`` atoms on each of ``depth`` levels, drawn from the prior (every coordinate
    ``N(0, 1/d)``) with equal weights, under the translation rule, the scales of the page and
    Gaussian noise of ``variance``.  The prior is where the dynamics rest when ``t`` is high.
    ``rho``: the scales are ``s_l = ρ^l``; at 1 there are none, an atom is its shift of the
    state, ``x_l = x_{l−1} + b``, and the levels are alike.  ``affine``: the affine rule, an
    atom ``[b A]``; the ``A`` of level 0 is zero and stays so (``_read``)."""
    keys = jx.split_key(key, depth)
    width = jnp.sqrt(jx.asarray(dimension, dtype))

    def level(index: int) -> AtomicMeasure[Array]:
        shape = (atoms, dimension, dimension + 1) if affine else (atoms, dimension)
        drawn = jx.normal(keys[index], shape, dtype) / width
        if affine and index == 0:
            drawn = drawn * _read(dimension, dtype)
        return AtomicMeasure[Array].full(drawn, jx.ones((atoms,), dtype))

    levels = tuple(level(index) for index in range(depth))
    scales = jx.asarray([rho ** (level + 1) for level in range(depth)], dtype)
    rule = Affine(dimension) if affine else Translation(dimension)
    return Cascade(levels, rule, Gaussian(variance), scales)


def _read(dimension: int, dtype: jx.DTypeLike = None) -> Array:
    """Which coordinates of a level-0 atom ``[b A]`` of the affine rule the model reads,
    ``(d + 1,)``: 1 for ``b``, 0 for ``A``.  Level 0 moves ``x_0 = 0``, so ``A x_0 = 0`` whatever
    ``A`` is: its ``A`` is no parameter of the model, and the walk holds it at zero (no drift,
    no noise, and so out of ``unrest``)."""
    return jnp.concatenate([jx.ones((1,), dtype), jx.zeros((dimension,), dtype)])


def _still(cascade: Cascade[Array, Array]) -> Sway:
    """No step taken."""
    dtype = cascade.scales.dtype
    return Sway(
        tuple(jx.zeros(level.atoms.shape, dtype) for level in cascade.levels),
        tuple(jx.zeros(level.weights.shape, dtype) for level in cascade.levels),
        tuple(jx.zeros(level.atoms.shape, dtype) for level in cascade.levels),
        tuple(jx.zeros(level.weights.shape, dtype) for level in cascade.levels),
    )


def rested(walk: Walk) -> Walk:
    """``walk`` with its time and the drift and noise of its steps set to none."""
    time = jx.zeros((), walk.time.dtype)
    return Walk(walk.cascade, walk.lists, walk.found, time, walk.logits, _still(walk.cascade))


def unrest(walk: Walk) -> Scalar:
    """The largest over the coordinates of ``|D| / √v`` (the top of this file) for the steps
    since ``rested``; 0 for the coordinates without noise."""
    sway = walk.sway if walk.sway is not None else _still(walk.cascade)
    worst = jx.zeros((), walk.cascade.scales.dtype)
    for index in range(walk.cascade.depth):
        for moved, variance in (
            (jnp.abs(sway.atoms[index]), sway.shaken[index]),
            (jnp.abs(sway.logits[index]), sway.tossed[index]),
        ):
            ratio = moved / jnp.sqrt(jnp.maximum(variance, 1e-37))
            worst = jnp.maximum(worst, jnp.max(jnp.where(variance > 0, ratio, 0.0)))
    return worst


def begun(cascade: Cascade[Array, Array], lists: PathLists, data: Array) -> Walk:
    """The dynamics at ``cascade`` on ``lists``, before any step."""
    found = e_step(cascade, lists, data)
    return Walk(cascade, lists, found, jx.zeros((), data.dtype), _logits(cascade), _still(cascade))


def cooled(walk: Walk, variance: float | Scalar, data: Array) -> Walk:
    """The same atoms and lists seen at another temperature (CLAUDE.md §2.4): ``t`` enters the
    potential, and through it the force; the noise of the dynamics is as it was."""
    cascade = walk.cascade.with_observation(Gaussian(variance))
    found = e_step(cascade, walk.lists, data)
    return Walk(cascade, walk.lists, found, walk.time, walk.logits, walk.sway)


LEAST_LOGIT = -80.0
"""No logit is left below this: ``exp(−80) ≈ 2·10⁻³⁵`` is a float32 that is not subnormal, so a
weight is never zero and its logarithm never ``−inf``.  Such a weight is on no path."""


def _logits(cascade: Cascade[Array, Array]) -> tuple[Array, ...]:
    """``log w`` of every level, and ``LEAST_LOGIT`` where that is below it."""
    return tuple(
        jnp.maximum(jnp.log(jnp.maximum(level.weights, 1e-37)), LEAST_LOGIT)
        for level in cascade.levels
    )


def every(cascade: Cascade[Array, Array], count: int) -> PathLists:
    """Every path of the cascade for each of ``count`` data, ``Π_l Q_l`` of them: with these
    kept, ``V_t`` and its gradient are those of the whole sum over paths.
    ``stepped`` leaves lists of that size as they are."""
    rooms = [level.slots for level in cascade.levels]
    grid = jnp.meshgrid(*[jx.arange(room) for room in rooms], indexing="ij")
    paths = jnp.stack([axis.reshape(-1) for axis in grid], axis=-1)
    slots = jnp.broadcast_to(paths[None], (count, *paths.shape))
    return PathLists(slots, jx.ones(slots.shape[:2], bool))


def weight_prior(cascade: Cascade[Array, Array]) -> Scalar:
    """``Σ_l Σ_k log w_{l,k}``: the logarithm of the prior of the weights at ``α = 1``, in the
    logits (``Pace.dirichlet``), up to a constant."""
    terms = [
        jnp.sum(jnp.where(level.support, jnp.log(jnp.maximum(level.weights, 1e-37)), 0.0))
        for level in cascade.levels
    ]
    return jnp.sum(jnp.stack(terms))


def potential(walk: Walk, pace: Pace) -> Scalar:
    """``F``: ``V_t`` on the lists with the prior of the atoms at the weight ``pace.prior``, that
    of the weights at ``pace.dirichlet``, up to a constant that depends on ``t`` and the numbers
    of atoms alone."""
    held = (
        jnp.sum(walk.found.log_likelihood)
        + pace.prior * walk.cascade.log_prior
        + pace.dirichlet * weight_prior(walk.cascade)
    )
    return -held


def _variance(cascade: Cascade[Array, Array]) -> float | Scalar:
    """``t``."""
    if not isinstance(cascade.rule, Translation):
        raise TypeError("the closed forms here are those of the translation rule")
    if not isinstance(cascade.observation, Gaussian):
        raise TypeError("the closed forms here are those of Gaussian noise")
    return cascade.observation.variance


def _kernel(cascade: Cascade[Array, Array]) -> float | Scalar:
    """``t``, for either rule."""
    if not isinstance(cascade.rule, Translation | Affine):
        raise TypeError("the rule is a translation or affine")
    if not isinstance(cascade.observation, Gaussian):
        raise TypeError("the closed forms here are those of Gaussian noise")
    return cascade.observation.variance


def reached(
    rule: Rule[Array], scales: Array, atoms: tuple[Array, ...], slots: Array
) -> tuple[Array, ...]:
    """``(x_0, …, x_L)`` along every listed path, each ``(N, S, d)``: the input state of every
    level, then the endpoint, from ``x_0 = 0`` by ``x_{l+1} = x_l + s_l φ(x_l; θ)`` with the
    atom of ``slots`` ``(N, S, L)`` on each level.  For the translation rule ``φ = b``; for the
    affine rule ``φ = b + A x``."""
    states = [jx.zeros((*slots.shape[:-1], rule.dimension), scales.dtype)]
    for index, placed in enumerate(atoms):
        taken = placed[slots[..., index]]
        if isinstance(rule, Affine):
            move = Affine.offset(taken) + (Affine.matrix(taken) @ states[-1][..., None])[..., 0]
        else:
            move = taken
        states.append(states[-1] + scales[index] * move)
    return tuple(states)


def sought(cascade: Cascade[Array, Array], points: Array, size: int, width: int) -> PathLists:
    """Lists of ``size`` paths for ``points`` ``(N, d)`` found from the coarsest level down,
    keeping ``width ≥ size`` prefixes a datum at every level (a beam).  A prefix that has
    reached the state ``x`` after level ``l`` with mass ``π`` is scored as if everything finer
    were one Gaussian with the prior's spread about ``x``:

        log π − |y − x|² / 2(t + ρ) − (d/2) log(t + ρ),      ρ = Σ_{m>l} s_m² v(x),

    ``v`` the prior variance of one coordinate of an increment, ``1/d`` for a translation and
    ``(1 + |x|²)/d`` for an affine atom at ``x``; after the last level ``ρ = 0`` and the score
    is the path's own ``log π k_t(y − e)``.  Unlike a search that changes one level of one
    path at a time (``updated``), this does not depend on where it starts: from the path
    through the first atom of every level, which may be an atom without data far from all of
    them, that search leaves a share of the data on paths whose coarse levels are wrong."""
    rule, scales, variance = cascade.rule, cascade.scales, _kernel(cascade)
    dimension, depth = rule.dimension, cascade.depth
    spread = 1.0 / cascade.prior.precision
    finer = jnp.concatenate([jnp.cumsum(scales[::-1] ** 2)[::-1][1:], jx.zeros((1,), scales.dtype)])

    def one(point: Array) -> tuple[Array, Array]:
        states = jx.zeros((width, dimension), scales.dtype)
        masses = jnp.where(jx.arange(width) == 0, 0.0, -jnp.inf).astype(scales.dtype)
        paths = jx.zeros((width, depth), int)
        marks = masses
        for index, level in enumerate(cascade.levels):
            atoms = level.atoms
            if isinstance(rule, Affine):
                turned = jnp.swapaxes(Affine.matrix(atoms) @ states.T, 1, 2)  # (Q, width, d)
                move = Affine.offset(atoms)[None, :, :] + jnp.swapaxes(turned, 0, 1)
            else:
                move = jnp.broadcast_to(atoms[None, :, :], (width, *atoms.shape))
            placed = states[:, None, :] + scales[index] * move  # (width, Q, d)
            mass = masses[:, None] + jnp.log(level.weights)[None, :]
            wide = spread * finer[index]
            if isinstance(rule, Affine):
                wide = wide * (1.0 + jnp.sum(placed**2, axis=-1))
            around = variance + wide
            apart = jnp.sum((point - placed) ** 2, axis=-1)
            mark = mass - 0.5 * apart / around - 0.5 * dimension * jnp.log(around)
            marks, best = jx.top_k(mark.reshape(-1), width)
            before, taken = best // level.slots, best % level.slots
            states, masses = placed[before, taken], mass[before, taken]
            paths = paths[before].at[:, index].set(taken)
        return paths[:size], jnp.isfinite(marks[:size])

    slots, listed = jx.vmap(one)(points)
    return PathLists(slots, listed)


def force(
    cascade: Cascade[Array, Array], lists: PathLists, shares: Array, data: Array
) -> tuple[Array, ...]:
    """``∇ℓ_t`` per level, ``(slots, d)``: for the atom ``k`` of level ``l``,
    ``s_l Σ_n Σ_{κ ∋ k} r_{n,κ} (y_n − e_κ) / t``, with ``shares`` ``(N, S)`` the
    responsibilities of the data for their listed paths at ``cascade``."""
    _variance(cascade)
    observation = cascade.observation
    endpoints = sum(
        (
            cascade.scales[index] * level.atoms[lists.slots[..., index]]
            for index, level in enumerate(cascade.levels)
        ),
        jx.zeros((*lists.listed.shape, cascade.rule.dimension), data.dtype),
    )

    def scores(datum: Array, reached: Array) -> Array:
        def score(endpoint: Array) -> Array:
            return observation.score(datum, Point(endpoint)).value

        return jx.vmap(score)(reached)

    pulls = (shares[:, :, None] * jx.vmap(scores)(data, endpoints)).reshape(-1, data.shape[-1])
    slots = lists.slots.reshape(-1, cascade.depth)
    return tuple(
        cascade.scales[index] * jx.segment_sum(pulls, slots[:, index], level.slots)
        for index, level in enumerate(cascade.levels)
    )


def surface(
    atoms: tuple[Array, ...],
    logits: tuple[Array, ...],
    cascade: Cascade[Array, Array],
    lists: PathLists,
    shares: Array,
    data: Array,
    pace: Pace,
) -> Scalar:
    """``F(θ, z)`` (the top of this file): the potential with the paths of ``lists`` held at
    the ``shares`` ``(N, S)`` of their data, as a function of the ``atoms`` of every level and
    of the ``logits`` of their weights; ``cascade`` gives the rest."""
    odds = tuple(given - jx.logsumexp(given) for given in logits)
    here = cascade.with_levels(
        tuple(
            level.with_atoms(placed).with_weights(jnp.exp(odd))
            for level, placed, odd in zip(cascade.levels, atoms, odds, strict=True)
        )
    )
    _kernel(here)
    observation = here.observation
    endpoints = reached(here.rule, here.scales, atoms, lists.slots)[-1]

    def seen(datum: Array, ends: Array) -> Array:
        def of_endpoint(endpoint: Array) -> Scalar:
            return observation.log_density(datum, Point(endpoint))

        return jx.vmap(of_endpoint)(ends)

    weights = sum(
        (odd[lists.slots[..., index]] for index, odd in enumerate(odds)),
        jx.zeros(lists.listed.shape, data.dtype),
    )
    held = jnp.sum(shares * (jx.vmap(seen)(data, endpoints) + weights))
    priors = pace.prior * here.log_prior + pace.dirichlet * sum(
        (
            jnp.sum(jnp.where(level.support, odd, 0.0))
            for level, odd in zip(here.levels, odds, strict=True)
        ),
        jx.zeros((), data.dtype),
    )
    return -held - priors


def observed(
    cascade: Cascade[Array, Array], lists: PathLists, shares: Array, data: Array
) -> tuple[tuple[Array, Array, Array, Array], ...]:
    """For each level, from the data that are there (the top of this file):
    ``Σ_n a_n²``, shaped like the atoms of the level, with ``a_n`` the derivative of
    ``log p(y_n)`` in each coordinate of each atom, and its derivative in that coordinate; and
    ``Σ_n (r − w)²`` ``(slots,)`` and its derivative in the atom's own logit.  ``shares``
    ``(N, S)``: the responsibilities of the data for their listed paths.

    Along a path the endpoint is affine in the atom of level ``l`` with the others held:
    ``∂e/∂θ_{ij} = s_l M[:, i] φ_j``, with ``φ = (1, x_l)`` the input state of the level under
    the affine rule (``φ = 1`` under the translation rule) and ``M = Π_{m > l} (I + s_m A_m)``
    what the later levels do to a move of the state (``I`` under the translation rule).  So for
    a path ``κ`` through the atom, ``g_κ = (s_l / t) (Mᵀ(y − e_κ))_i φ_j`` and
    ``h_κ = −(s_l² / t) ‖M[:, i]‖² φ_j²`` are the first and second derivatives of
    ``log k_t(y − e_κ)``, and

        a = Σ_{κ ∋ k} r_κ g_κ,        ∂a/∂θ = Σ_{κ ∋ k} r_κ (g_κ² + h_κ) − a²."""
    variance = _kernel(cascade)
    rule, depth, dimension = cascade.rule, cascade.depth, cascade.rule.dimension
    affine = isinstance(rule, Affine)
    states = reached(rule, cascade.scales, cascade.atoms, lists.slots)
    pulled = data[:, None, :] - states[-1]  # Mᵀ(y − e), from the last level back
    lengths = jx.ones(pulled.shape, data.dtype)  # ‖M[:, i]‖²
    carried = None  # M, (N, S, d, d), under the affine rule
    found: list[tuple[Array, Array, Array, Array]] = []
    for index in range(depth - 1, -1, -1):
        level = cascade.levels[index]
        room, weights = level.slots, level.weights
        scale = cascade.scales[index]
        through = lists.slots[..., index]
        if affine:
            ones = jx.ones((*through.shape, 1), data.dtype)
            features = jnp.concatenate([ones, states[index]], axis=-1)  # φ, (N, S, d + 1)
            first = (scale / variance) * pulled[..., :, None] * features[..., None, :]
            second = -(scale**2 / variance) * lengths[..., :, None] * features[..., None, :] ** 2
        else:
            first = (scale / variance) * pulled
            second = -(scale**2 / variance) * lengths

        def of_datum(
            share: Array,
            slope: Array,
            bend: Array,
            passed: Array,
            room: int = room,
            weights: Array = weights,
        ) -> tuple[Array, Array, Array, Array]:
            wide = share.reshape(share.shape + (1,) * (slope.ndim - 1))
            held = jx.segment_sum(share, passed, room)
            mean = jx.segment_sum(wide * slope, passed, room)
            curved = jx.segment_sum(wide * (slope**2 + bend), passed, room) - mean**2
            off = held - weights
            turn = held * (1.0 - held) - weights * (1.0 - weights)
            return mean**2, 2.0 * mean * curved, off**2, 2.0 * off * turn

        each = jx.vmap(of_datum)(shares, first, second, through)
        found.append(
            (
                jnp.sum(each[0], axis=0),
                jnp.sum(each[1], axis=0),
                jnp.sum(each[2], axis=0),
                jnp.sum(each[3], axis=0),
            )
        )
        if affine and index > 0:  # one level back: M ← M (I + s_l A), Mᵀ(y − e) likewise
            turned = scale * Affine.matrix(level.atoms)[through]  # (N, S, d, d)
            pulled = pulled + (pulled[..., None, :] @ turned)[..., 0, :]
            if carried is None:
                carried = jnp.broadcast_to(
                    jx.eye(dimension, data.dtype), (*through.shape, dimension, dimension)
                )
            carried = carried + carried @ turned
            lengths = jnp.sum(carried**2, axis=-2)
    return tuple(reversed(found))


def stepped(walk: Walk, data: Array, key: PRNGKeyArray, pace: Pace) -> Walk:
    """One Euler step of the Langevin dynamics of ``F`` (``surface``) in every atom and every
    logit at once, on the lists as they are, each coordinate with ``D = c / G`` of the data
    that are there (``observed``; the top of this file):

        x ← x − D ∂F/∂x + ε ∂D/∂x + √(2 ε D) ξ,

    and the logits shifted so that ``z = log w``.  Then the lists brought up to date with the
    atoms as they now are (lists of every path are left), and the E-step there."""
    cascade = walk.cascade
    _kernel(cascade)
    precision = cascade.prior.precision
    # three keys, the first unused: a seed gives the walk it gave when paths could be drawn
    _, atom_key, logit_key = jx.split_key(key, 3)
    logits = walk.logits if walk.logits is not None else _logits(cascade)
    present, shares = walk.lists, walk.found.shares

    def value(given: tuple[tuple[Array, ...], tuple[Array, ...]]) -> Scalar:
        return surface(given[0], given[1], cascade, present, shares, data, pace)

    down, tilt = jx.value_and_grad(value)((cascade.atoms, logits))[1]
    there = observed(cascade, present, shares, data)
    atom_keys = jx.split_key(atom_key, cascade.depth)
    logit_keys = jx.split_key(logit_key, cascade.depth)
    before = walk.sway if walk.sway is not None else _still(cascade)
    tipped: list[Array] = []
    levels: list[AtomicMeasure[Array]] = []
    pushed: list[Array] = []
    leaned: list[Array] = []
    shaken: list[Array] = []
    tossing: list[Array] = []
    for index, level in enumerate(cascade.levels):
        atoms, given = level.atoms, logits[index]
        has = jnp.exp(given - jx.logsumexp(given))
        square, slope, apart, turn = there[index]
        firm = pace.prior * precision + square
        pace_of_atoms = pace.caution / firm
        curl = -pace.noise * pace.caution * slope / firm**2
        if isinstance(cascade.rule, Affine) and index == 0:
            read = _read(atoms.shape[-2], data.dtype)
            pace_of_atoms, curl = pace_of_atoms * read, curl * read
        stiff = pace.dirichlet * (1.0 + level.slots * has) + apart
        pace_of_logits = pace.caution / stiff
        leans = pace.dirichlet * level.slots * has * (1.0 - has) + turn
        bent = -pace.noise * pace.caution * leans / stiff**2
        drift = curl - pace_of_atoms * down[index]
        pushed.append(before.atoms[index] + drift)
        shaken.append(before.shaken[index] + 2.0 * pace.noise * pace_of_atoms + 0.0 * atoms)
        placed = (
            atoms
            + drift
            + jnp.sqrt(2.0 * pace.noise * pace_of_atoms)
            * jx.normal(atom_keys[index], atoms.shape, atoms.dtype)
        )
        lean = bent - pace_of_logits * tilt[index]
        leaned.append(before.logits[index] + lean)
        tossing.append(before.tossed[index] + 2.0 * pace.noise * pace_of_logits)
        tossed = (
            given
            + lean
            + jnp.sqrt(2.0 * pace.noise * pace_of_logits)
            * jx.normal(logit_keys[index], given.shape, given.dtype)
        )
        shifted = jnp.maximum(tossed - jx.logsumexp(tossed), LEAST_LOGIT)
        tipped.append(shifted)
        levels.append(level.with_atoms(placed).with_weights(jnp.exp(shifted)))
    after = cascade.with_levels(tuple(levels))
    sway = Sway(tuple(pushed), tuple(leaned), tuple(shaken), tuple(tossing))
    time = walk.time + jx.asarray(pace.caution, data.dtype)
    whole = 1
    for level in cascade.levels:
        whole *= level.slots
    lists = present if present.size == whole else updated(after, present, data)
    return Walk(after, lists, e_step(after, lists, data), time, tuple(tipped), sway)


def traced(
    walk: Walk, data: Array, key: PRNGKeyArray, pace: Pace, steps: int
) -> tuple[Walk, Array]:
    """``steps`` steps from ``walk``, in one compiled loop; and ``V_t`` after each of them,
    ``(steps,)``."""

    def advanced(present: Walk, step_key: PRNGKeyArray) -> tuple[Walk, Scalar]:
        after = stepped(present, data, step_key, pace)
        return after, potential(after, pace)

    sway = walk.sway if walk.sway is not None else _still(walk.cascade)
    logits = walk.logits if walk.logits is not None else _logits(walk.cascade)
    start = Walk(walk.cascade, walk.lists, walk.found, walk.time, logits, sway)
    return jx.scan(advanced, start, jx.split_key(key, steps))
