"""Langevin dynamics of the atoms on lists of paths, for the translation rule under Gaussian
noise: a variation of the algorithm in which the support is fixed and the atoms are sampled,
not fitted.

**The model.**  Every level holds ``Q`` atoms from the start, each with the weight ``1/Q``;
nothing is created or removed, and the weights stay unless ``Pace.mass`` moves them (the end of
this page).  Each datum sums over its list
of paths (``clear.lists``), and the potential is ``F_t`` of ALGORITHM.md §2 on the lists:

    V_t(θ) = −Σ_n log Σ_{κ listed} π_κ k_t(y_n − e_κ) + (d/2) Σ ‖θ‖².

**The dynamics.**  Every atom of every level has the same prior, every coordinate ``N(0, 1/d)``
(CLAUDE.md §1), so the prior's metric is ``d · I`` on every level and the mobility is ``1/d``:

    dθ = [−θ + (1/d) ∇ℓ_t(θ)] dτ + √(2/d) dB,        ℓ_t = Σ_n log Σ_{κ listed} π_κ k_t(y_n − e_κ).

Its stationary law is ``exp(−V_t)``.  Without data it is the same Ornstein–Uhlenbeck process on
every level, which keeps the prior and relaxes in time 1.  The noise depends on neither the
level nor ``t``: the scales and the temperature enter through ``∇ℓ_t`` alone.  All levels move
at once (``stepped``), by one Euler step

    θ ← θ + h [−θ + (1/d) ∇ℓ_t] + √(2h/d) ξ,        ξ ~ N(0, I).

**The force.**  With the responsibilities ``r`` of the data for their listed paths at the
present atoms, ``∇ℓ_t`` is the gradient of the frozen objective of §3 (``force``):

    ∇_{l,k} ℓ_t = s_l Σ_n Σ_{κ ∋ (l,k)} r_{n,κ} (y_n − e_κ) / t.

**The step.**  With the responsibilities held, the curvature of ``V_t`` is at most
``(d I + C / t) ⊗ I_d`` with ``C = Σ_κ N_κ c_κ c_κᵀ`` of ALGORITHM.md §3.3 (``path_masses``):
what it leaves out, from the data undecided between paths, is negative.  In the units of the
dynamics the fastest direction therefore relaxes at the rate (``stiffness``)

    Λ = 1 + λ_max(C) / (t d),

and the step is ``h = c / Λ`` (``Pace.caution``).  An Euler step is stable for ``c < 2``, and
in that direction it widens the stationary law by the factor ``1 / (1 − c/2)``.  ``c`` is
chosen, not derived; ``Λ`` is measured at every step, so ``h`` follows the state.

**Without the prior.**  ``Pace.prior`` is the weight ``γ`` of the quadratic term: the drift is
``−γ θ + (1/d) ∇ℓ_t`` and ``Λ = γ + λ_max(C) / (t d)``.  At ``γ = 0`` the potential is the listed
likelihood alone; the mobility ``1/d`` and the noise are as they were.  ``C`` is singular along
a shift of one level against another and for atoms on no list, and there the dynamics are then
a free diffusion.

**Paths drawn, not kept** (``Pace.drawn``).  The force is a mean over the posterior of the paths,
``∇ log p_t(y_n) = E_{κ | y_n} ∇ log k_t(y_n − e_κ)``, so paths drawn from ``p(κ | y_n)`` with
equal shares give the force of the sum over every path, without bias.  That posterior cannot
be enumerated, but one level of it can: with a path's atoms on the other levels held, its atom
on a level is drawn among the ``Q`` there in proportion to ``π_κ k_t(y_n − e_κ)``.  ``swept``
does that for every level in turn, for each of a datum's ``S`` paths, which are carried from
step to step (``chains``); a step is then a sweep, and an Euler step with the paths held.
Paths and atoms together are a Markov chain that keeps their joint law, of which ``exp(−V_t)``
with the whole sum over paths is the law of the atoms.  At a hot ``t`` the draw is uniform, so
every atom holds data and the data alone pull the atoms of a level together; kept as the
heaviest, the lists of all data hold the same few atoms there.  With the paths held the
potential is quadratic in the atoms and ``Λ`` is its largest rate, not only a bound.

**A mobility for each level** (``Pace.mobility``).  With the mobility ``m^l / d`` on level ``l``
the drift is ``m^l [−γ θ + (1/d) ∇ℓ_t]`` and the noise ``√(2 ε m^l / d) dB``: the same law is
kept, at another pace on each level.  An instability of level ``l`` grows at a rate in
proportion to ``m^l s_l²``, so ``m`` sets which level is ahead: ``m = 1`` leaves the coarser
level ahead by ``(s_l / s_{l+1})²``.

**The amplitude of the noise.**  With ``√(2ε/d) dB`` in place of ``√(2/d) dB`` the stationary
law is ``exp(−V_t / ε)`` (``Pace.noise``).  ``ε = 1`` samples the posterior, and at a hot ``t``
that is the prior: atoms at radius 1.  ``ε < 1`` is for the search: at a hot ``t`` the atoms of
a level are then within ``√ε`` of one point, and they part as ``t`` falls.  Chosen, not derived.

**A bound on the spread of a level** (``Pace.spring``).  With ``v_l = (1/Q) Σ_k ‖b_k − b̄‖²`` the
spread of the atoms of level ``l`` about their mean, in the units of the atoms, the potential
gains ``U = λ Σ_l v_l⁴`` (``confinement``), and the drift of an atom
``−(1/d) (8 λ / Q) v_l³ (b_k − b̄)``: a pull to the mean of its level, none where the level is
at one point and steep once the level is wider than its own structure.  A level that already
holds a structure pays more to take a second than the next level pays to take it, since
``(v + v/4)⁴ − v⁴ > v⁴``.  The curvature of ``U`` on a level is at most ``56 λ v_l³ / Q``, which
is added to ``Λ``.  A heuristic of the search: the power and ``λ`` are chosen, not derived.

**A charge for each distinct position** (``Pace.sharp``, ``charge``).  With ``u_k = s_l b_k`` the
atoms of level ``l`` as they shift the state, the number of atoms at the place of atom ``k``,
at the width ``w² = t / κ``, is ``m_k = Σ_{k'} exp(−κ ‖u_k − u_{k'}‖² / 2t)``; its group then holds
``n_k = N m_k / Q`` data, and the potential gains

    U_t = Σ_l Σ_k (1 / m_k) (d/2) log(1 + n_k s_l² / (t d)),

for each distinct position of a level the charge of the evidence (CLAUDE.md §2.6) for placing
it: the logarithm of the prior's width of an atom over the width its ``n`` data leave it.
Atoms at one place share one charge; a group that parts pays another, whatever its size, so
the parting of the groups of a level costs once for each group and the parting of a level at
one place costs once.  ``κ`` is chosen: at ``κ = 1`` the width is that at which the data tell
two endpoints apart.  The curvature of ``U`` on a level is bounded by
``2 κ s_l² (c_l + d/2) / t`` with ``c_l`` the charge of a position that holds every datum, which
is added to ``Λ``; the bound is measured in the tests, not proved.

**A temperature for each level** (``Tiers``).  Level ``l`` is then moved by the force of the
likelihood at its own ``t_l ≥ t``, on paths drawn at ``t_l``: one set of chains for each level,
each swept whole at its level's temperature, of which the force on that level alone is used.
A level held above the temperature at which the structure of the next one shows cannot take
that structure: to the atoms of one of its groups their data are one cloud.  The forces of the
levels are then not the gradient of one potential, and ``Λ`` is the largest of the levels'
own, which is not a bound that has been proved.  A device of the search (CLAUDE.md §2.4, level
by level): the levels are brought to the one ``t`` before anything is claimed.

**One objective in Euclidean coordinates** (``surface``).  The weights of level ``l`` are
``w_l = softmax(z_l)`` of logits ``z_l``, one for each atom, and with the paths held (drawn, each
with the share ``1/S`` of its datum; or kept, each with its responsibility) everything that
moves the walk is the gradient of one function of the atoms and the logits,

    F(θ, z) = −Σ_n Σ_κ r_{n,κ} [log k_t(y_n − e_κ(θ)) + Σ_l log w_{l,κ_l}(z)]
              + (γ d / 2) Σ ‖θ‖² + U(θ, w(z)),

with ``U`` the terms below and above that are switched on.  Its gradient in the atoms is that
of ``V_t + U`` (the force, as before), and so is its gradient in the logits: for the likelihood
``∂F/∂z_k = N (w_k − w_k g_k)``, with ``w_k g_k`` the share of the data through the atom
(CLAUDE.md §2.2).  Both are taken by automatic differentiation of ``surface``.

**One particle** (``Pace.mass``, ``Pace.dirichlet``).  The atoms and the logits of every level
are the coordinates of one particle, and the walk is the Langevin dynamics of one potential in
all of them.  The weights have their prior too: ``F`` gains

    −α Σ_l Σ_k log w_{l,k}(z).

The logits of a level, up to their common shift, which changes nothing, have the volume
``Π_k w_k dz`` for ``dw`` on the simplex, so the law ``exp(−F / ε)`` of the logits is the law
``Π_k w_k^(α/ε − 1) p_t(y | w)^(1/ε)`` of the weights: at ``α = ε = 1`` the posterior under the
prior of CLAUDE.md §1, uniform on the simplex; at ``α = 0`` the improper prior ``Π 1/w_k``.  The
gradient in a logit is

    ∂F/∂z_k = N (w_k − w_k g_k) + α (Q w_k − 1),

and with the paths held its curvature is ``(N + α Q) (diag w − w wᵀ)``, at most ``G = N + α Q``.
With every step of the atoms the logits of every level take the Euler step of the Langevin
dynamics with the constant metric ``G``,

    z ← z − (ρ c / G) ∂F/∂z + √(2 ε ρ c / G) ξ,

``ξ`` standard normal for each logit, with the ``ε`` of the atoms; and are then shifted so that
``z = log w``, which takes out the part of the noise along the common shift.  None is left
below ``LEAST_LOGIT``, which at ``α > 0`` none comes near.  ``ρ`` is the mobility of the logits:
at 1 they take the share ``c`` of their stable step as the atoms do of theirs, at 0 the weights
stay.  A metric that is constant needs no correction of the drift and the noise
``√(2 ε h G⁻¹)`` keeps ``exp(−F / ε)``; what is not exact is that the atoms' step ``c / Λ``
depends on where the walk is and the logits' does not, so the two clocks do not run at a
constant ratio (as the one clock of the atoms does not run at a constant rate).

At ``ε = 1`` nothing is added for the evidence (CLAUDE.md §2.6): the walk samples the atoms and
the weights from their posterior, and that an atom with data is held to the width its data
leave it, while one without keeps the prior's, is in the law itself.

**Each coordinate at its own curvature** (``Pace.each``).  For any positive ``D(x)`` the
dynamics ``dx = [−D ∇F + ε ∇·D] dτ + √(2 ε D) dB`` keep ``exp(−F / ε)``: the density moves by
``∂p = ∇·(D (p ∇F + ε ∇p))``, of which the bracket is none at that law.  Above ``D`` is the same
for every atom, ``c / (d Λ)`` a step with ``Λ`` that of the stiffest, and the same for every
logit, ``c / (N + α Q)``: an atom or a logit that holds little is moved far less than it could
be.  An atom ``k`` of level ``l`` with the weight ``w_k`` is expected to hold ``N w_k`` data,
with which the curvature of ``F`` in it, the paths held, is at most

    κ_k = γ d + L N w_k s_l² / t

(``C ⪯ L diag C`` for the ``C`` of the top of this file), and the curvature in the logits is
``(N + α Q)(diag w − w wᵀ) ⪯ (N + α Q) diag w``.  The steps are then

    θ_k ← θ_k − (c m^l / κ_k) ∂F/∂θ_k + √(2 ε c m^l / κ_k) ξ,
    z_k ← z_k − (ρ c / λ_k) ∂F/∂z_k − ε ρ c (N + α Q) w_k (1 − w_k) / λ_k² + √(2 ε ρ c / λ_k) ξ,
    λ_k = (N + α Q) w_k + α.

``κ_k`` depends on the logit of the atom and not on the atom, so the atoms have no ``∇·D``;
``λ_k`` depends on ``z_k`` through ``w_k`` and the middle term is its ``ε ∂D/∂z_k``.  The ``α`` in
``λ_k`` is what ``(N + α Q) w_k`` is at the mode of a logit without data, and bounds the step
of a logit far below it; it needs ``α > 0``, as ``κ`` needs ``γ > 0``.  ``D`` is a function of
where the walk is and of nothing drawn: with the data on the drawn paths in place of
``N w_k`` it would lean with the noise of the gradient, and the law would not be kept (the
variance of the weights comes out a sixth short, at every ``c``).  The price: an atom that
the data want far more of than it has (``g_k ≫ 1``) is stiffer than ``κ_k`` until its weight
has risen, and its step is then more than the share ``c`` of its own.  ``1/D`` is, up to ``c``
and the factor ``L``, the diagonal of the Fisher information with the paths held, and the
prior's curvature: ``N w_k s_l² / t`` for an atom, and for the weights ``N diag w`` in the
logits, ``N Σ dw² / w`` in the weights themselves.  The time of the walk is then counted
``c`` a step.  Not with a temperature for each level, and the charge of the positions and
the bound on the spreads are not in ``κ``.

**The metric of the data that are there** (``Pace.seen``, with ``Pace.each``; for paths kept,
exact with every path).  The Fisher information of the model is a mean over data drawn from
it, ``N E[∂ log p ∂ log pᵀ]``: where the model at the walk's place is far from the data, as when
an atom of little weight is where many data are, it says nothing of the slope those data
give ``F``, and a step by it goes far past where the slope ends.  With the data that are
there in place of the mean, and of it the diagonal, with ``r_{nk}`` the responsibility of the
atom ``k`` of level ``l`` for the datum ``n`` and ``A_{nk} = Σ_{κ ∋ k} r_{nκ} (y_n − e_κ)``,

    G_θ[k, i] = γ d + (s_l² / t²) Σ_n A_{nk,i}²,      G_z[k] = α (1 + Q w_k) + Σ_n (r_{nk} − w_k)²,

sums of the squares of the gradients of ``log p(y_n)``, and the curvature of the priors (for
the logits a bound on it, and ``α`` more).  Where the data are as the model draws them this is
the Fisher information; an atom of weight ``10⁻⁵`` that 200 data are on has ``G_z ≈ 200`` for a
slope of 200.  The steps are those of ``D = c m^l / G_θ`` and ``D = ρ c / G_z`` with their
``ε ∂D/∂x`` for each coordinate: with ``B_{nk} = Σ_{κ ∋ k} r_{nκ} (y_n − e_κ)²``, coordinate by
coordinate,

    ∂G_θ/∂θ = 2 (s_l / t) Σ_n A [(s_l² / t²)(B − A²) − (s_l² / t) r],
    ∂G_z/∂z = α Q w (1 − w) + 2 Σ_n (r − w)[r (1 − r) − w (1 − w)].

``G`` is a function of where the walk is, the paths being all there (or kept), so the law is
kept; with paths drawn it would lean with the noise of the gradient.

**Whether the walk is at rest** (``Sway``, ``unrest``).  Under the law the walk keeps the mean
of ``∂F/∂x`` is none for every coordinate ``x``, an atom's or a logit, though ``F`` does not
fall and the gradient is not small: the drift is balanced by the noise.  Over a stretch of
steps a coordinate is moved ``D = −Σ h ∂F/∂x`` by the drift and has the variance
``v = Σ 2 ε h`` from the noise, ``h`` its step with its mobility; it has gone ``D`` and the
noise, and in the law it stays within the law's width, so ``D`` is the noise back, about
``N(0, v)``, once the stretch is long, and less for a coordinate that is slow.  ``unrest`` is the
largest ``|D| / √v`` over the coordinates: of the order of the largest of that many standard
normals at rest, and growing as the root of the number of steps where a coordinate has a mean
drift.  Without noise there is none to measure by and it is 0.

**A charge for the weight an atom holds** (``Pace.evidence``, ``toll``; for ``ε ≪ 1``, a descent,
and not with ``ε = 1``, where it would count the evidence twice).  An atom of level ``l``
with the weight ``w`` holds ``N w`` data, which leave it the width ``1 / (d + N w s_l² / t)``
of the prior's ``1/d``: the evidence has the factor ``(1 + N w s_l² / (t d))^(−d/2)`` for it, and
the potential gains

    U_t = η Σ_l Σ_k (d/2) log(1 + N w_{l,k} s_l² / (t d)),

at ``η = 1`` the charge of the evidence; the atom is taken to be told from the others by its
data, which near a parting it is not.  ``U_t`` is a function of the weights alone, nothing of it
moves an atom, and it is concave in them.  Its slope for an atom, for one datum, is

    c_k = (1/N) ∂U_t/∂w_k = η (s_l² / 2t) / (1 + N w_k s_l² / (t d)),

and ``w_k c_k ≤ η d / 2N``: its gradient in a logit is bounded at every ``t``.  Its curvature is
not in ``G``.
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
from clear.lists import PathLists, heaviest_distinct, substituted_endpoints, updated
from clear.measure import AtomicMeasure
from clear.observation import Gaussian
from clear.rule import Affine, Rule, Translation

__all__ = [
    "LEAST_LOGIT",
    "Pace",
    "Sway",
    "Tiers",
    "Walk",
    "begun",
    "chains",
    "charge",
    "confinement",
    "every",
    "cooled",
    "force",
    "from_prior",
    "level_mobilities",
    "observed",
    "path_masses",
    "potential",
    "rested",
    "spreads",
    "stepped",
    "stiffness",
    "surface",
    "swept",
    "tiered",
    "toll",
    "traced",
    "unrest",
    "walked",
    "weight_prior",
]


class Pace(eqx.Module):
    """How long a step is.  Chosen, not derived (a candidate for CLAUDE.md §6): the result
    must not change when ``caution`` is halved."""

    caution: float | Scalar = 0.1
    """``c``: the step is ``c / Λ`` (the top of this file)."""
    prior: float | Scalar = 1.0
    """``γ``: the weight of the prior of the atoms in the potential, ``(γ d / 2) Σ ‖θ‖²``.  At 1
    it is the prior of CLAUDE.md §1; at 0 the potential is the listed likelihood alone and
    nothing holds an atom that no datum lists, or the levels against a shift of one by
    another: those directions only diffuse."""
    noise: float | Scalar = 1.0
    """``ε``: the noise is ``√(2ε/d) dB``, and the law the dynamics keep is ``exp(−V_t / ε)``.
    At 1 that is the posterior of the atoms; below 1 it is sharper, every spread smaller by
    ``ε``, and the noise is a device of the search.  It depends on neither ``t`` nor the
    level."""
    mobility: float | Scalar = 1.0
    """``m``: the atoms of level ``l`` move with the mobility ``m^l / d``, drift and noise alike
    (the noise is ``√(2 ε m^l / d) dB``), so the law the dynamics keep is as it was.  At 1 every
    level has the mobility of the prior's metric."""
    drawn: bool = eqx.field(static=True, default=False)
    """Whether each datum's paths are drawn from its posterior over paths before every step
    (``swept``), each then with an equal share of the datum; if not, they are kept as its
    heaviest, each with its share of the listed mass."""
    spring: float | Scalar = 0.0
    """``λ``: the potential gains ``λ Σ_l v_l⁴`` with ``v_l`` the spread of the atoms of level
    ``l`` about their mean (the top of this file).  At 0 there is none."""
    sharp: float | Scalar = 0.0
    """``κ``: the potential gains the charge of the evidence for each distinct position of a
    level, positions told apart at the width ``w² = t / κ`` (the top of this file).  At 0 there
    is none."""
    mass: float | Scalar = 0.0
    """``ρ``: the mobility of the logits of the weights.  With every step they take the Langevin
    step ``z ← z − (ρ c / G) ∂F/∂z + √(2 ε ρ c / G) ξ``, ``G = N + α Q`` (the top of this file).
    At 0 the weights stay."""
    evidence: float | Scalar = 0.0
    """``η``: the potential gains ``η`` times the charge of the evidence for the weight each
    atom holds, ``(d/2) log(1 + N w s_l² / (t d))`` (the top of this file).  At 0 there is none;
    without ``mass`` it is a constant.  For ``ε ≪ 1``."""
    dirichlet: float | Scalar = 0.0
    """``α``: the weight of the prior of the weights in the potential, ``−α Σ log w(z)``.  At 1
    it is the prior of CLAUDE.md §1, uniform on the simplex; at 0 the improper ``Π 1/w``, and
    without ``mass`` it is a constant."""
    each: bool = eqx.field(static=True, default=False)
    """Whether every atom and every logit moves at its own curvature, that of the weight it
    holds (the top of this file), not all at that of the stiffest."""
    seen: bool = eqx.field(static=True, default=False)
    """With ``each``: the curvature of a coordinate is taken from the data that are there, the
    sum of the squares of their gradients (the top of this file).  For paths kept."""


class Tiers(eqx.Module):
    """A temperature for each level, and the paths drawn at it (the top of this file)."""

    lists: tuple[PathLists, ...]
    """For each level, the chains swept at its temperature."""
    variances: Array
    """``(L,)``: ``t_l``.  The last is the ``t`` of the cascade."""


class Sway(eqx.Module):
    """What the drift has moved every coordinate by, and the variance the noise has given it,
    over the steps since they were last set to none (``unrest``)."""

    atoms: tuple[Array, ...]
    """For each level ``(slots, d)``: ``−Σ (h m^l / d) ∂F/∂θ``."""
    logits: tuple[Array, ...]
    """For each level ``(slots,)``: ``−Σ (ρ c / G) ∂F/∂z``."""
    shaken: tuple[Array, ...]
    """For each level ``(slots, d)``: the variance of the noise of each coordinate of the atom,
    ``Σ 2 ε h m^l / d``."""
    tossed: tuple[Array, ...]
    """For each level ``(slots,)``: the variance of the noise of the logit, ``Σ 2 ε ρ c / G``."""


class Walk(eqx.Module):
    """Where the dynamics are."""

    cascade: Cascade[Array, Array]
    lists: PathLists
    """The lists, up to date with the cascade."""
    found: Responsibilities
    """The E-step at this cascade on these lists."""
    time: Scalar
    """``τ``: the time gone by, in units of the prior's relaxation time."""
    tiers: Tiers | None = None
    """If given, every level is at its own temperature; ``lists`` are then the last level's."""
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
    return Walk(
        walk.cascade, walk.lists, walk.found, time, walk.tiers, walk.logits, _still(walk.cascade)
    )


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
    return Walk(
        cascade, lists, found, jx.zeros((), data.dtype), None, _logits(cascade), _still(cascade)
    )


def cooled(walk: Walk, variance: float | Scalar, data: Array) -> Walk:
    """The same atoms and lists seen at another temperature (CLAUDE.md §2.4): ``t`` enters the
    potential, and through it the force; the noise of the dynamics is as it was."""
    cascade = walk.cascade.with_observation(Gaussian(variance))
    found = e_step(cascade, walk.lists, data)
    return Walk(cascade, walk.lists, found, walk.time, walk.tiers, walk.logits, walk.sway)


def tiered(walk: Walk, variances: Array | None) -> Walk:
    """``walk`` with the levels at ``variances`` ``(L,)``, the last of them the ``t`` of its
    cascade; each level's chains are those it had, or ``walk.lists`` at first.  With ``None``,
    every level at the ``t`` of the cascade again."""
    if variances is None:
        return Walk(walk.cascade, walk.lists, walk.found, walk.time, None, walk.logits, walk.sway)
    had = walk.tiers.lists if walk.tiers is not None else (walk.lists,) * walk.cascade.depth
    held = Tiers(had, variances)
    return Walk(walk.cascade, walk.lists, walk.found, walk.time, held, walk.logits, walk.sway)


LEAST_LOGIT = -80.0
"""No logit is left below this: ``exp(−80) ≈ 2·10⁻³⁵`` is a float32 that is not subnormal, so a
weight is never zero and its logarithm never ``−inf``.  Such a weight is on no path."""


def _logits(cascade: Cascade[Array, Array]) -> tuple[Array, ...]:
    """``log w`` of every level, and ``LEAST_LOGIT`` where that is below it."""
    return tuple(
        jnp.maximum(jnp.log(jnp.maximum(level.weights, 1e-37)), LEAST_LOGIT)
        for level in cascade.levels
    )


def chains(cascade: Cascade[Array, Array], count: int, size: int) -> PathLists:
    """``size`` paths for each of ``count`` data, all through the first atom of every level,
    to be drawn anew by ``swept``: the same path may be there more than once."""
    return PathLists(jx.zeros((count, size, cascade.depth), int), jx.ones((count, size), bool))


def every(cascade: Cascade[Array, Array], count: int) -> PathLists:
    """Every path of the cascade for each of ``count`` data, ``Π_l Q_l`` of them: with these
    kept, ``V_t`` and its gradient are those of the whole sum over paths, and nothing is
    drawn.  ``stepped`` leaves lists of that size as they are."""
    rooms = [level.slots for level in cascade.levels]
    grid = jnp.meshgrid(*[jx.arange(room) for room in rooms], indexing="ij")
    paths = jnp.stack([axis.reshape(-1) for axis in grid], axis=-1)
    slots = jnp.broadcast_to(paths[None], (count, *paths.shape))
    return PathLists(slots, jx.ones(slots.shape[:2], bool))


def swept(
    cascade: Cascade[Array, Array], lists: PathLists, data: Array, key: PRNGKeyArray
) -> PathLists:
    """One Gibbs sweep of every path of every datum: for each level in turn, the path's atom
    there is drawn among the atoms of the level in proportion to ``π_κ k_t(y_n − e_κ)``, its
    atoms on the other levels held."""
    observation = cascade.observation
    keys = jx.split_key(key, cascade.depth)

    def seen(datum: Array, reached: Array) -> Array:
        def of_endpoint(endpoint: Array) -> Array:
            return observation.log_density(datum, Point(endpoint))

        return jx.vmap(jx.vmap(of_endpoint))(reached)

    slots = lists.slots
    for level, measure in enumerate(cascade.levels):
        reached = substituted_endpoints(cascade, slots, level)
        scores = measure.log_weights + jx.vmap(seen)(data, reached)
        taken = jx.categorical_logits(keys[level], scores)
        slots = jnp.where(jx.arange(cascade.depth) == level, taken[:, :, None], slots)
    return PathLists(slots, lists.listed)


def _held(cascade: Cascade[Array, Array], lists: PathLists, data: Array) -> Responsibilities:
    """Drawn paths as an E-step: an equal share of the datum for each, and, to follow the
    walk by, ``log Σ π_κ k_t(y_n − e_κ)`` over the distinct paths among them."""
    weights = heaviest_distinct(cascade, lists, data, lists.size)[1]
    shares = jx.ones(lists.listed.shape, data.dtype) / lists.size
    return Responsibilities(shares, jx.logsumexp_last(weights))


def spreads(cascade: Cascade[Array, Array]) -> Array:
    """``(L,)``: ``v_l = (1/Q) Σ_k ‖b_k − b̄‖²``, the spread of the atoms of each level about
    their mean, every atom counted once."""
    return jnp.stack(
        [
            jnp.mean(jnp.sum((atoms - jnp.mean(atoms, axis=0)) ** 2, axis=1))
            for atoms in cascade.atoms
        ]
    )


def confinement(cascade: Cascade[Array, Array], spring: float | Scalar) -> Scalar:
    """``U = λ Σ_l v_l⁴`` (``Pace.spring``)."""
    return spring * jnp.sum(spreads(cascade) ** 4)


def charge(
    cascade: Cascade[Array, Array], count: int, sharp: float | Scalar
) -> tuple[Scalar, tuple[Array, ...], Scalar]:
    """``U_t`` (``Pace.sharp``, the top of this file) for ``count`` data at the sharpness ``κ``;
    its gradient in the atoms of each level, ``(slots, d)``; and the bound on its curvature
    over the levels in the units of the dynamics, without the mobilities, ``(L,)``.  At
    ``κ = 0`` all three are zero."""
    variance = _variance(cascade)
    precision = cascade.prior.precision
    on = jnp.where(jx.asarray(sharp) > 0, 1.0, 0.0)
    total = jx.zeros((), cascade.scales.dtype)
    slopes: list[Array] = []
    bounds: list[Array] = []
    for index, atoms in enumerate(cascade.atoms):
        scale = cascade.scales[index]
        shifts = scale * atoms
        gaps = jnp.sum((shifts[:, None, :] - shifts[None, :, :]) ** 2, axis=-1)
        near = jnp.exp(-sharp * gaps / (2.0 * variance))
        many = jnp.sum(near, axis=1)
        rate = count * scale**2 / (atoms.shape[0] * variance * precision)
        placed = jnp.log1p(rate * many)
        total = total + 0.5 * precision * jnp.sum(placed / many)
        slope = 0.5 * precision * (rate / (many * (1.0 + rate * many)) - placed / many**2)
        pairs = (slope[:, None] + slope[None, :]) * near
        pull = jnp.sum(pairs, axis=1)[:, None] * shifts - pairs @ shifts
        slopes.append(-on * scale * sharp / variance * pull)
        whole = 0.5 * precision * jnp.log1p(rate * atoms.shape[0])
        bounds.append(
            on * 2.0 * sharp * scale**2 * (whole + 0.5 * precision) / (variance * precision)
        )
    return on * total, tuple(slopes), jnp.stack(bounds)


def toll(
    cascade: Cascade[Array, Array], count: int, evidence: float | Scalar
) -> tuple[Scalar, tuple[Array, ...]]:
    """``U_t`` (``Pace.evidence``, the top of this file) for ``count`` data at the weight ``η``,
    and for each level its slopes ``c_k`` ``(slots,)``: ``∂U_t/∂w_k`` for one datum."""
    variance = _variance(cascade)
    precision = cascade.prior.precision
    total = jx.zeros((), cascade.scales.dtype)
    slopes: list[Array] = []
    for index, level in enumerate(cascade.levels):
        steep = cascade.scales[index] ** 2 / variance
        held = count * steep * jnp.where(level.support, level.weights, 0.0) / precision
        total = total + 0.5 * precision * jnp.sum(jnp.log1p(held))
        slopes.append(evidence * 0.5 * steep / (1.0 + held))
    return evidence * total, tuple(slopes)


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
    of the weights at ``pace.dirichlet``, the bound on the spreads at ``pace.spring`` and the
    charges at ``pace.sharp`` and ``pace.evidence``, up to a constant that depends on ``t`` and
    the numbers of atoms alone."""
    count = walk.found.log_likelihood.shape[0]
    held = (
        jnp.sum(walk.found.log_likelihood)
        + pace.prior * walk.cascade.log_prior
        + pace.dirichlet * weight_prior(walk.cascade)
    )
    if isinstance(walk.cascade.rule, Affine):
        return -held
    placed = (
        charge(walk.cascade, count, pace.sharp)[0] + toll(walk.cascade, count, pace.evidence)[0]
    )
    return confinement(walk.cascade, pace.spring) + placed - held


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


def path_masses(cascade: Cascade[Array, Array], lists: PathLists, shares: Array) -> Array:
    """``C = Σ_κ N_κ c_κ c_κᵀ`` ``(atoms, atoms)`` over the atoms of every level, one level
    after the other, with ``c_κ[(l,k)] = s_l`` where the path goes through the atom
    (ALGORITHM.md §3.3): the entry of two atoms is ``s_l s_m`` times the data on the listed
    paths through both."""
    slots = lists.slots.reshape(-1, cascade.depth)
    held = shares.reshape(-1)
    rooms = tuple(level.slots for level in cascade.levels)

    def block(first: int, second: int) -> Array:
        pair = slots[:, first] * rooms[second] + slots[:, second]
        through = jx.segment_sum(held, pair, rooms[first] * rooms[second])
        both = cascade.scales[first] * cascade.scales[second]
        return both * through.reshape(rooms[first], rooms[second])

    rows = [
        jnp.concatenate([block(first, second) for second in range(cascade.depth)], axis=1)
        for first in range(cascade.depth)
    ]
    return jnp.concatenate(rows, axis=0)


def _top(matrix: Array, products: int = 64) -> Scalar:
    """The largest eigenvalue of a symmetric matrix without negative entries or eigenvalues,
    by ``products`` products with a vector, from the vector of ones, which its leading
    eigenvector is not orthogonal to: the quotient ``vᵀ M v / vᵀ v`` at the end, which is at
    most the eigenvalue and short of it by less than the share ``(λ₂ / λ₁)^(2·products)`` of
    what the other directions began with.  Not ``eigh``: on the GPU in float32 that returns
    NaN for about one in a thousand of these matrices when most atoms are on no path."""
    vector = jx.ones((matrix.shape[0],), matrix.dtype)
    for _ in range(products):
        image = matrix @ vector
        vector = image / jnp.maximum(jnp.max(jnp.abs(image)), jx.asarray(1e-30, matrix.dtype))
    return jnp.sum(vector * (matrix @ vector)) / jnp.maximum(
        jnp.sum(vector * vector), jx.asarray(1e-30, matrix.dtype)
    )


def level_mobilities(cascade: Cascade[Array, Array], mobility: float | Scalar) -> Array:
    """``(L,)``: ``m^l`` for ``l = 1, …, L`` (``Pace.mobility``)."""
    return jx.asarray(mobility, cascade.scales.dtype) ** (jx.arange(cascade.depth) + 1)


def stiffness(
    cascade: Cascade[Array, Array],
    lists: PathLists,
    shares: Array,
    prior: float | Scalar = 1.0,
    mobility: float | Scalar = 1.0,
    spring: float | Scalar = 0.0,
) -> Scalar:
    """``Λ``: the rate of the fastest direction of the dynamics with the responsibilities held,
    a bound on the rate with them free.  It is the largest eigenvalue (``_top``) of
    ``M^½ (γ I + C / (t d)) M^½`` with ``M`` the mobilities ``m^l`` of the atoms
    (``Pace.mobility``); with ``m = 1``, ``γ + λ_max(C) / (t d)``.  ``prior``: ``γ``.  With
    ``spring`` ``λ``, plus the largest of ``m^l 56 λ v_l³ / (Q d)``, a bound on the curvature
    of ``U``."""
    variance = _variance(cascade)
    masses = path_masses(cascade, lists, shares)
    rooms = [level.slots for level in cascade.levels]
    own = level_mobilities(cascade, mobility)
    root = jnp.sqrt(
        jnp.concatenate([own[i] * jx.ones((room,), own.dtype) for i, room in enumerate(rooms)])
    )
    held = masses / (variance * cascade.prior.precision) + prior * jx.eye(root.shape[0], root.dtype)
    sizes = jx.asarray(rooms, own.dtype)
    bound = jnp.max(own * 56.0 * spring * spreads(cascade) ** 3 / (sizes * cascade.prior.precision))
    return _top(root[:, None] * held * root[None, :]) + bound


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
    if isinstance(here.rule, Affine):  # the spring and the charges are those of translations
        return -held - priors
    count = data.shape[0]
    placed = charge(here, count, pace.sharp)[0] + toll(here, count, pace.evidence)[0]
    return confinement(here, pace.spring) + placed - held - priors


def observed(
    cascade: Cascade[Array, Array], lists: PathLists, shares: Array, data: Array
) -> tuple[tuple[Array, Array, Array, Array], ...]:
    """For each level, from the data that are there (``Pace.seen``, the top of this file):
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
    logit at once, on the paths as they were (the top of this file):

        θ ← θ − (h m^l / d) ∂F/∂θ + √(2 ε h m^l / d) ξ,      h = c / Λ,
        z ← z − (ρ c / G) ∂F/∂z + √(2 ε ρ c / G) ξ,          G = N + α Q,

    and the logits shifted so that ``z = log w``.  With the paths kept: then the lists brought
    up to date with the atoms as they now are, and the E-step there.  With the paths drawn
    (``Pace.drawn``): a sweep first, and the step with those paths."""
    cascade = walk.cascade
    precision = cascade.prior.precision
    count = data.shape[0]
    sweep_key, atom_key, logit_key = jx.split_key(key, 3)
    tiers = walk.tiers
    own = level_mobilities(cascade, pace.mobility)
    logits = walk.logits if walk.logits is not None else _logits(cascade)
    state = (cascade.atoms, logits)

    def slopes_at(
        view: Cascade[Array, Array], lists: PathLists, shares: Array
    ) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
        def value(given: tuple[tuple[Array, ...], tuple[Array, ...]]) -> Scalar:
            return surface(given[0], given[1], view, lists, shares, data, pace)

        return jx.value_and_grad(value)(state)[1]

    if tiers is not None:
        if not pace.drawn:
            raise ValueError("a temperature for each level is for drawn paths")
        shares = jx.ones(walk.lists.listed.shape, data.dtype) / walk.lists.size
        sweep_keys = jx.split_key(sweep_key, cascade.depth)
        views = tuple(
            cascade.with_observation(Gaussian(tiers.variances[index]))
            for index in range(cascade.depth)
        )
        drawn = tuple(
            swept(view, lists, data, sweep_keys[index])
            for index, (view, lists) in enumerate(zip(views, tiers.lists, strict=True))
        )
        each = tuple(
            slopes_at(view, lists, shares) for view, lists in zip(views, drawn, strict=True)
        )
        down = tuple(slopes[0][index] for index, slopes in enumerate(each))
        tilt = tuple(slopes[1][index] for index, slopes in enumerate(each))
        rates = jnp.stack(
            [
                stiffness(view, lists, shares, pace.prior, pace.mobility, pace.spring)
                for view, lists in zip(views, drawn, strict=True)
            ]
        )
        present, rate = drawn[-1], jnp.max(rates)
        kept: Tiers | None = Tiers(drawn, tiers.variances)
    else:
        if pace.drawn:
            present = swept(cascade, walk.lists, data, sweep_key)
            shares = jx.ones(present.listed.shape, data.dtype) / present.size
        else:
            present, shares = walk.lists, walk.found.shares
        down, tilt = slopes_at(cascade, present, shares)
        if isinstance(cascade.rule, Affine):
            if not (pace.each and pace.seen):
                raise ValueError("the affine rule walks with the metric of the data that are there")
            rate = jx.ones((), data.dtype)
        else:
            rate = stiffness(cascade, present, shares, pace.prior, pace.mobility, pace.spring)
        kept = None
    if pace.each:
        if tiers is not None:
            raise ValueError("each coordinate at its own curvature is for the levels at one t")
        variance = _kernel(cascade)
        length = jx.asarray(pace.caution, data.dtype)
        if pace.seen:
            if pace.drawn:
                raise ValueError("the metric of the data that are there is for paths kept")
            there = observed(cascade, present, shares, data)
        else:
            there = None
    else:
        variance, there = None, None
        bounds = charge(cascade, count, pace.sharp)[2]
        length = pace.caution / (rate + jnp.max(own * bounds))
    atom_keys = jx.split_key(atom_key, cascade.depth)
    logit_keys = jx.split_key(logit_key, cascade.depth)
    moving = jx.asarray(pace.mass) > 0
    tipped: list[Array] = []
    levels: list[AtomicMeasure[Array]] = []
    before = walk.sway if walk.sway is not None else _still(cascade)
    pushed: list[Array] = []
    leaned: list[Array] = []
    shaken: list[Array] = []
    tossing: list[Array] = []
    for index, level in enumerate(cascade.levels):
        atoms, given = level.atoms, logits[index]
        even = jx.ones((level.slots,), data.dtype)
        total = count + pace.dirichlet * level.slots
        curl = jx.zeros(atoms.shape, atoms.dtype)
        has = jnp.exp(given - jx.logsumexp(given))
        if there is not None:
            square, slope, apart, turn = there[index]
            firm = pace.prior * precision + square
            pace_of_atoms = pace.caution * own[index] / firm
            curl = -pace.noise * pace.caution * own[index] * slope / firm**2
            if isinstance(cascade.rule, Affine) and index == 0:
                read = _read(atoms.shape[-2], data.dtype)
                pace_of_atoms, curl = pace_of_atoms * read, curl * read
            stiff = pace.dirichlet * (1.0 + level.slots * has) + apart
            pace_of_logits = pace.mass * pace.caution / stiff
            leans = pace.dirichlet * level.slots * has * (1.0 - has) + turn
            bent = -pace.noise * pace.mass * pace.caution * leans / stiff**2
        elif variance is not None:
            steep = cascade.depth * count * has * cascade.scales[index] ** 2 / variance
            pace_of_atoms = (pace.caution * own[index] / (pace.prior * precision + steep))[:, None]
            stiff = total * has + pace.dirichlet
            pace_of_logits = pace.mass * pace.caution / stiff
            bent = -pace.noise * pace.mass * pace.caution * total * has * (1.0 - has) / stiff**2
        else:
            pace_of_atoms = (length * own[index] / precision * even)[:, None]
            pace_of_logits = pace.mass * pace.caution / total * even
            bent = 0.0 * even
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
        after_step = jnp.where(moving, shifted, given)
        tipped.append(after_step)
        weights = jnp.where(moving, jnp.exp(after_step), level.weights)
        levels.append(level.with_atoms(placed).with_weights(weights))
    after = cascade.with_levels(tuple(levels))
    logits = tuple(tipped)
    sway = Sway(tuple(pushed), tuple(leaned), tuple(shaken), tuple(tossing))
    time = walk.time + length
    if pace.drawn:
        return Walk(after, present, _held(after, present, data), time, kept, logits, sway)
    whole = 1
    for level in cascade.levels:
        whole *= level.slots
    lists = present if present.size == whole else updated(after, present, data)
    return Walk(after, lists, e_step(after, lists, data), time, None, logits, sway)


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
    start = Walk(walk.cascade, walk.lists, walk.found, walk.time, walk.tiers, logits, sway)
    return jx.scan(advanced, start, jx.split_key(key, steps))


def walked(walk: Walk, data: Array, key: PRNGKeyArray, pace: Pace, steps: int) -> Walk:
    """``steps`` steps from ``walk``, in one compiled loop."""
    return traced(walk, data, key, pace, steps)[0]
