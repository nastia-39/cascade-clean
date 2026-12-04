"""The translation rule (CLAUDE.md §1: ``φ(x; θ) = b``), which ALGORITHM.md works out in full.

An atom is ``b`` alone, stored as ``(cap, m, 1)`` (the first column of the ``[b A]`` of
ALGORITHM.md §4.0), and the endpoint of a path is ``e_κ = Σ_l s_l b_{l,k_l}`` (§1).  Because
the endpoint is linear in all atoms at once, the sums of the algorithm reduce to one small
system over the atoms, the same for every coordinate (§3.3):

    C = Σ_κ N_κ c_κ c_κᵀ,        c_κ[(l,k)] = s_l if κ ∋ (l,k), else 0,

of size ``Σ_l cap_l``.  ``kit`` gives the functions the loop of ``anneal`` calls, as
``anneal.affine`` does for the affine rule; the lists of paths (§9), the changes of support and
the loop itself are shared with it.

**Two dimensions.**  ``d`` is the dimension of the model: it sets the prior (``(d/2)‖b‖²``),
the shift ``t d`` of §3.3, the threshold ``2 d t²`` of §4.1 and the number of coordinates the
determinant of §2 counts.  The arrays may be narrower, ``m ≤ d``: the data given in the
coordinates of a subspace that holds them all (``span``).  Every atom the algorithm makes lies
in the span of the data (the EM update, the split direction and the ghost are all combinations
of data and atoms), all distances are the same there, and the ``d − m`` coordinates left out
see the same system ``C`` and no residual.  So the fit is the same one, with ``d`` entering as
a number.  With ``m = d`` nothing is reduced.
"""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from . import lists as _lists
from . import moves as _moves
from .descent import Moments, weights
from .model import State, counts, datum_atom, every_path, grow, log0, onehot, path_moments, responsibilities, spread
from .moves import Ghosts, Splits


class Geometry(NamedTuple):
    e: Array
    """``(U, m)`` endpoints ``e_κ = Σ_l s_l b_{l,k_l}`` (§1)."""
    logpi: Array
    """``(U,)``: ``log π_κ``, ``−inf`` off the support."""
    live: Array
    """``(U,)``: the path lies in the support."""


def geometry(state: State, scales: Array) -> Geometry:
    lab = state.paths.lab
    dtype = state.theta[0].dtype
    live = state.paths.use
    logpi = jnp.where(live, 0.0, -jnp.inf).astype(dtype)
    e = jnp.zeros((lab.shape[0], state.theta[0].shape[1]), dtype=dtype)  # x_0 is the origin (CLAUDE.md §1)
    for i in range(len(state.w)):
        live = live & state.on[i][lab[:, i]]
        logpi = logpi + log0(jnp.where(state.on[i], state.w[i], 0.0))[lab[:, i]]
        e = e + scales[i] * state.theta[i][lab[:, i], :, 0]
    return Geometry(e, logpi, live)


def respond(state: State, y: Array, scales: Array, t: Array, idx: Array | None) -> tuple[Array, Array, Array]:
    """``−log p_t(y_n)``, the responsibilities and the residuals (``model.responsibilities``)."""
    return responsibilities(geometry(state, scales), y, t, idx)


def moments(state: State, y: Array, scales: Array, t: Array) -> Moments:
    """§3 step 1."""
    nll, r, res = respond(state, y, scales, t, state.paths.idx)
    return Moments(nll, *path_moments(r, res, state.paths))


def stack(state: State) -> Array:
    """``(A, m)``: the atoms of every level, one after the other."""
    return jnp.concatenate([th[:, :, 0] for th in state.theta], axis=0)


def unstack(state: State, b: Array) -> State:
    out, i = [], 0
    for th in state.theta:
        out.append(b[i : i + th.shape[0]][:, :, None])
        i += th.shape[0]
    return state._replace(theta=tuple(out))


def incidence(state: State, scales: Array, dtype: object) -> Array:
    """``(U, A)``: ``c_κ`` per row of the table, so that ``e_κ = c_κᵀ B``."""
    return jnp.concatenate([scales[i] * onehot(state, i, dtype) for i in range(len(state.w))], axis=1)


def factor(f: Array) -> tuple[Array, Array]:
    """Singular values (descending) and right singular vectors (rows) of ``f`` ``(U, A)``, for
    ``C = fᵀ f`` with ``f = √N_κ c_κ``.  Numerical only: taken from the factor and not from
    ``C``, because the levels' scales put the eigenvalues of ``C`` orders of magnitude apart
    (``s_l²``), and from ``C`` in float32 the small ones would be lost."""
    a = f.shape[1]
    if f.shape[0] < a:
        f = jnp.pad(f, ((0, a - f.shape[0]), (0, 0)))
    _, sig, vt = jnp.linalg.svd(jnp.linalg.qr(f, mode="r"), full_matrices=False)
    return sig, vt


def positions(state: State, mom: Moments, scales: Array, t: Array, d: Array) -> tuple[State, Array]:
    """§3 step 3 for the translation rule, as an increment of the atoms (so that it is solved
    to float32's relative precision):

        (C + t d I) δB = Σ_κ c_κ m_κᵀ − t d B,        m_κ = Σ_n r_{n,κ} (y_n − e_κ).

    ``C`` is singular: a shift of every atom of one level against a shift of another level
    moves no endpoint, and an atom not in use is on no path.  On those directions only the
    prior acts and the right-hand side is exactly zero; they are told from float noise by the
    singular values and given that zero.  Returns the state and the fall of the prior term."""
    dtype = mom.m.dtype
    c = incidence(state, scales, dtype)
    sig, vt = factor(jnp.sqrt(mom.n)[:, None] * c)
    b = stack(state)
    tau = t * d
    seen = sig > sig[0] * c.shape[1] * jnp.finfo(dtype).eps
    coef = (jnp.where(seen[:, None], vt @ (c.T @ mom.m), 0.0) - tau * (vt @ b)) / (sig * sig + tau)[:, None]
    delta = jnp.where(jnp.concatenate(state.on)[:, None], vt.T @ coef, 0.0)
    fall = -0.5 * d * jnp.sum(delta * (2.0 * b + delta))  # (d/2)‖B‖² − (d/2)‖B + δB‖², from the change
    return unstack(state, b + delta), fall


@jax.jit
def _descend(state: State, y: Array, scales: Array, t: Array, tol: Array, max_steps: Array, d: Array):
    """§3 step 4: EM until a step lowers ``F_t`` by no more than ``tol``.  Returns the state,
    its moments, the steps taken and the last decrease, as ``descent.descend``."""

    def cond(carry):
        _, _, drop, it = carry
        return (drop > tol) & (it < max_steps)

    def body(carry):
        st, mom, _, it = carry
        new, fall = positions(weights(st, mom), mom, scales, t, d)
        mom_new = moments(new, y, scales, t)
        return new, mom_new, jnp.sum(mom.nll - mom_new.nll) + fall, it + 1

    start = (state, moments(state, y, scales, t), jnp.asarray(jnp.inf, y.dtype), jnp.asarray(0))
    state, mom, drop, it = jax.lax.while_loop(cond, body, start)
    return state, mom, it, drop


# --- §2: the evidence ------------------------------------------------------------------------


@jax.jit
def _pieces(state: State, y: Array, scales: Array, t: Array, d: Array):
    """The parts of ``−log Z_t`` (§2) that need no list of undecided data.

    With every path's responsibility kept in the mean, the Hessian of ``F_t`` in the atoms is
    ``(d I + C/t) ⊗ I_d``: one small matrix, the same for each of the ``d`` coordinates.  Its
    half log-determinant, less the prior's normalization, is ``(d/2) log det(I + C/(t d))``,
    returned per singular value.  The free weights add the determinant of ``N_a / w_a²`` tied
    by their sum, per level.  What remains is the correction of ``_undecided``."""
    dtype = y.dtype
    nll, r, res = respond(state, y, scales, t, state.paths.idx)
    n, _ = path_moments(r, res, state.paths)
    c = incidence(state, scales, dtype)
    sig, vt = factor(jnp.sqrt(n)[:, None] * c)
    b = stack(state)
    prior = 0.5 * d * jnp.sum(b * b, axis=1)  # per atom
    half = 0.5 * d * jnp.log1p(sig * sig / (t * d))
    on = jnp.concatenate(state.on)
    w = jnp.where(on, jnp.concatenate(state.w), 0.0)
    mass = (c > 0).astype(dtype).T @ n  # N_a = Σ_n ρ_{n,a}
    held = on & (w > 0) & (mass > 0)
    dw = jnp.where(held, mass / jnp.where(held, w, 1.0) ** 2, 1.0)  # −∂² log π / ∂w_a², summed
    logs, i = [], 0
    for wl in state.w:
        own = held[i : i + wl.shape[0]]
        part = dw[i : i + wl.shape[0]]
        # det of diag(D) on the K − 1 free weights with the last tied: Π_a D_a · Σ_a 1/D_a
        logs.append(jnp.sum(jnp.where(own, jnp.log(part), 0.0)) + jnp.log(jnp.sum(jnp.where(own, 1.0 / part, 0.0))))
        i += wl.shape[0]
    return nll, r, prior, half, jnp.stack(logs), jnp.all(held == on), sig, vt, dw


@jax.jit
def _undecided(state: State, y: Array, scales: Array, t: Array, d: Array, sig: Array, vt: Array, dw: Array,
               at: Array, row: Array, r: Array, group: Array) -> Array:  # fmt: skip
    """``log det`` of the correction for the data that are not sure of their path.

    Exactly (the identity ``evidence`` uses), ``H = H̄ − Σ_n Cov_n(z)``, with ``H̄`` the block
    matrix of ``_pieces`` and ``z_{n,κ} = ∇ log π_κ k_t(y_n − e_κ)``, whose atom part is
    ``c_κ ⊗ (y_n − e_κ) / t`` and whose weight part is ``1/w_a`` on the atoms of the path.  The
    covariance over a datum's paths is a sum of one term per listed entry, so by the matrix
    determinant lemma

        det H = det H̄ · det(I − Uᵀ H̄⁻¹ U),

    with one column of ``U`` per entry: a matrix as large as the number of entries of the
    undecided data, not as the number of coordinates.  ``at``, ``row``, ``r``: the datum, the
    row of the table and the responsibility of each entry; ``group``: entries of one datum
    share a number.  Entries with ``r = 0`` pad the arrays."""
    dtype = y.dtype
    size = at.shape[0]
    geo = geometry(state, scales)
    rho = y[at] - geo.e[row]
    c = incidence(state, scales, dtype)[row]
    p = c @ vt.T
    atoms = ((p / (sig * sig + t * d)) @ p.T) * (rho @ rho.T) / t  # z_atomᵀ (dI + C/t)⁻¹ ⊗ I z_atom'
    on = jnp.concatenate(state.on)
    w = jnp.where(on, jnp.concatenate(state.w), 0.0)
    a = on.shape[0]
    last, i = [], 0
    for o in state.on:  # the K − 1 free weights of a level: the last atom in use takes what the others leave
        dep = jnp.max(jnp.where(o, jnp.arange(o.shape[0]), -1))
        last.append(jnp.full((o.shape[0],), i, jnp.int32) + dep)
        i += o.shape[0]
    last = jnp.concatenate(last)
    free = on & (jnp.arange(a) != last)
    eye = jnp.eye(a, dtype=dtype)
    tie = free[:, None] * (eye - eye[last])
    zw = jnp.where(on & (w > 0), (c > 0) / jnp.where(w > 0, w, 1.0), 0.0) @ tie.T
    hw = (tie * dw[None, :]) @ tie.T + jnp.diag((~free).astype(dtype))
    k0 = atoms + zw @ jnp.linalg.solve(hw, zw.T)
    root = jnp.sqrt(r)
    k0 = root[:, None] * k0 * root[None, :]
    # the covariance, not the second moment: project out each datum's mean
    total = jax.ops.segment_sum(r, group, size)[group]
    q = jnp.sqrt(r / jnp.where(total > 0, total, 1.0))

    def centre(x):
        return x - q[:, None] * jax.ops.segment_sum(q[:, None] * x, group, size)[group]

    k = centre(centre(k0).T)
    chol = jnp.linalg.cholesky(jnp.eye(size, dtype=dtype) - 0.5 * (k + k.T))
    return 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol)))


def _laplace(state: State, y: Array, scales: Array, t: Array, d: Array) -> tuple[Array, float, bool]:
    """``−log Z_t`` (§2) as ``Σ_n nll_n + rest``, as ``evidence.laplace``.  The prior's
    normalization and the ``2π`` of the atoms cancel against ``d`` in the determinant, which
    leaves

        rest = (d/2) ‖B‖² + (d/2) log det(I + C/(t d)) + ½ log det(weights) + ½ log det(I − UᵀH̄⁻¹U)
               − Σ_l [ ½ (K_l − 1) log 2π + log (K_l − 1)! + log K_l! ].

    The terms are summed on the host one by one: the first two are of order ``d`` per atom,
    and their total in float32 would not resolve a nat."""
    nll, r, prior, half, logs, ok, sig, vt, dw = _pieces(state, y, scales, t, d)
    rr = np.asarray(r)
    # the data not sure of their path: two or more entries above the resolution of the sums
    keep = rr > np.finfo(rr.dtype).eps
    keep &= (keep.sum(axis=1) >= 2)[:, None]
    correction = 0.0
    if keep.any():
        at, entry = np.nonzero(keep)
        row = entry if state.paths.idx is None else np.asarray(state.paths.idx)[at, entry]
        size = max(64, 1 << (len(at) - 1).bit_length())  # few compiled shapes
        pad = size - len(at)
        group = np.unique(at, return_inverse=True)[1]
        args = [np.pad(v, (0, pad)).astype(np.int32) for v in (at, row)] + [np.pad(rr[at, entry], (0, pad))] + [np.pad(group, (0, pad)).astype(np.int32)]
        correction = float(_undecided(state, y, scales, t, d, sig, vt, dw, *[jnp.asarray(v) for v in args]))
    ks = counts(state)
    rest = float(np.sum(np.asarray(prior, np.float64))) + float(np.sum(np.asarray(half, np.float64)))
    rest += 0.5 * float(np.sum(np.asarray(logs, np.float64))) + 0.5 * correction
    rest -= sum(0.5 * (k - 1) * math.log(2.0 * math.pi) + math.lgamma(k) + math.lgamma(k + 1.0) for k in ks)
    return nll, rest, bool(ok) and math.isfinite(rest)


# --- §4.1, §7.2: splits ----------------------------------------------------------------------


@jax.jit
def _splits(state: State, y: Array, scales: Array, t: Array, d: Array) -> tuple[Splits, ...]:
    """§4.1 for the translation rule: with ``Σ_{l,k}`` the covariance of the residuals of the
    data on the atom and ``λ``, ``v`` its largest eigenvalue and eigenvector,
    ``μ = N w s_l² (λ − t)``, a candidate if ``μ > 2 d t²``, proposed at ``b ± √(λ − t) v / s_l``.
    ``m0`` holds ``λ`` and ``g`` holds ``N w s_l²``, for ``_split_root`` (§7.2)."""
    dtype = y.dtype
    idx, lab = state.paths.idx, state.paths.lab
    nll, r, res = respond(state, y, scales, t, idx)
    count, wide, m = res.shape
    flat = res.reshape(-1, m)
    x = jnp.sqrt(r).reshape(-1, 1) * flat
    out = []
    for i in range(len(state.w)):
        cap, s = state.w[i].shape[0], scales[i]
        slot = jnp.broadcast_to(lab[:, i][None, :] if idx is None else lab[idx, i], (count, wide)).reshape(-1)
        second = jax.lax.map(lambda k, slot=slot: (x * (slot == k)[:, None]).T @ x, jnp.arange(cap))  # N w Σ_{l,k}
        mass = jax.ops.segment_sum(r.reshape(-1), slot, cap)
        live = state.on[i] & (mass > 0)
        cov = jnp.where(live[:, None, None], second / jnp.where(live, mass, 1.0)[:, None, None], jnp.eye(m, dtype=dtype))
        lams, vecs = jnp.linalg.eigh(0.5 * (cov + jnp.swapaxes(cov, 1, 2)))
        lam, v = lams[:, -1], vecs[:, :, -1]
        g = mass * s * s
        mu = g * (lam - t)
        # the float resolution of the eigenvalue (§10, "tolerance of the eigenvector computation")
        noise = m * jnp.finfo(dtype).eps * g * jnp.maximum(jnp.abs(lams[:, 0] - t), jnp.abs(lam - t))
        excess = jnp.where(live, (mu - noise - 2.0 * d * t * t) / jnp.where(live, g, 1.0), -jnp.inf)
        a = jnp.sqrt(jnp.maximum(lam - t, 0.0)) / s
        # §4.4, within a level: F_t at the proposed split minus F_t.  Every path through the atom
        # becomes two of half its weight at e_κ ± η, η = s a v (as in ``moves.splits``)
        proj = jnp.take_along_axis(flat @ v.T, slot[:, None], axis=1).reshape(count, wide)
        size = (s * a)[slot].reshape(count, wide)
        xx = jnp.abs(size * proj) / t
        cc = -size * size / (2.0 * t) + xx + jnp.log1p(jnp.exp(-2.0 * xx)) - jnp.log(2.0)
        peak = jnp.max(jnp.where(r > 0, cc, -jnp.inf), axis=1, keepdims=True)
        peak = jnp.where(jnp.isfinite(peak), jnp.maximum(peak, 0.0), 0.0)
        through = datum_atom(r * jnp.exp(cc - peak), state, i)
        rest = jnp.clip(1.0 - datum_atom(r, state, i), 0.0, 1.0)
        data = -jnp.sum(peak + jnp.log(through + rest * jnp.exp(-peak)), axis=0)
        prior = 0.5 * d * jnp.sum(state.theta[i][:, :, 0] ** 2, axis=1) + d * a * a
        gain = jnp.where(excess > 0, data + prior, jnp.inf)
        out.append(Splits(mu, v[:, :, None], a, excess, gain, lam, g))
    return tuple(out)


@jax.jit
def _split_root(lam: Array, g: Array, on: Array, lo: Array, hi: Array, d: Array) -> Array:
    """§7.2 for the translation rule: with ``c = 2 d / (N w s_l²)`` an atom is a candidate below
    ``t* = (√(1 + 4 c λ) − 1) / (2 c)``.  The largest such ``t`` in ``[lo, hi]`` over the atoms
    of the level; ``0`` if none."""
    c = 2.0 * d / jnp.where(g > 0, g, 1.0)
    root = 2.0 * lam / (1.0 + jnp.sqrt(1.0 + 4.0 * c * jnp.maximum(lam, 0.0)))
    top = jnp.max(jnp.where(on & (g > 0), root, 0.0))
    return jnp.where(top >= hi, hi, jnp.where(top >= lo, top, 0.0))


# --- §4.2: insertions ------------------------------------------------------------------------


def _open(state: State, geo: Geometry, scales: Array, level: int) -> tuple[Array, Array]:
    """``a_κ'`` and ``log π_κ'`` of §4.2, one level left open: per open path of the table."""
    reps = state.paths.reps[level]
    lab = state.paths.lab[reps]
    a = geo.e[reps] - scales[level] * state.theta[level][lab[:, level], :, 0]
    logpi = jnp.where(state.paths.use[reps], 0.0, -jnp.inf).astype(a.dtype)
    for j in range(len(state.w)):
        if j != level:
            logpi = logpi + log0(jnp.where(state.on[j], state.w[j], 0.0))[lab[:, j]]
    return a, logpi


@functools.partial(jax.jit, static_argnames=("level", "starts", "max_steps"))
def _ghosts(state: State, y: Array, scales: Array, t: Array, tol: Array, *, level: int, starts: int, max_steps: int) -> Ghosts:
    """§4.2 for the translation rule: the start is ``b = (y_n − a_κ') / s_l`` and the climb is
    the weighted mean ``b ← Σ q (y_n − a_κ') / (s_l Σ q)``."""
    geo = geometry(state, scales)
    idx, ridx = state.paths.idx, state.paths.ridx[level]
    nll, r, _ = responsibilities(geo, y, t, idx)
    a, logpi = _open(state, geo, scales, level)
    s = scales[level]
    count = y.shape[0]
    centred = y[:, None, :] - spread(a, ridx)
    logpi_n = spread(logpi, ridx)

    def logq(b):
        gap = centred - s * b
        return logpi_n - jnp.sum(gap * gap, axis=-1) / (2.0 * t) + nll[:, None]

    def logg(b):
        return jax.nn.logsumexp(logq(b)) - jnp.log(count)

    def climb(b):  # §4.2.2: one step
        lq = logq(b)
        qn = jax.nn.softmax(lq.ravel()).reshape(lq.shape)
        return jnp.einsum("ns,nsi->i", qn, centred) / s

    def one(b):
        def cond(c):
            _, gain, it = c
            return (gain > tol) & (it < max_steps)

        def body(c):
            cur, _, it = c
            new = climb(cur)
            gain = logg(new) - logg(cur)
            return jnp.where(gain > 0, new, cur), gain, it + 1

        end, _, _ = jax.lax.while_loop(cond, body, (b, jnp.asarray(jnp.inf, y.dtype), 0))
        return end

    # §4.2.1: the worst-explained data, each on its most responsible path
    worst = jnp.argsort(-nll)[:starts]
    best = jnp.argmax(r[worst], axis=1)
    o = state.paths.where[level][best if idx is None else idx[worst, best]]
    b = jax.vmap(one)((y[worst] - a[o]) / s)

    lg = jax.vmap(logg)(b)
    logu = jax.vmap(lambda p: jax.nn.logsumexp(logq(p), axis=1))(b)  # log p(y_n | ghost)/p(y_n)
    # §4.2.3: not at an existing atom
    gap = b[:, None, :] - state.theta[level][None, :, :, 0]
    near = jnp.min(jnp.where(state.on[level][None, :], s * s * jnp.sum(gap * gap, axis=-1), jnp.inf), axis=1)

    def mass(lu):  # §4.2.4: the zero of d𝓛_t/dε on [0, 1], by bisection (the line is convex)
        x = jnp.expm1(jnp.minimum(lu, 80.0))

        def body(_, ab):
            lo, hi = ab
            mid = 0.5 * (lo + hi)
            down = jnp.sum(x / (1.0 + mid * x)) > 0
            return jnp.where(down, mid, lo), jnp.where(down, hi, mid)

        lo, hi = jax.lax.fori_loop(0, 60, body, (jnp.zeros((), y.dtype), jnp.ones((), y.dtype)))
        return 0.5 * (lo + hi)

    return Ghosts(b[:, :, None], lg, near, jax.vmap(mass)(logu))


@functools.partial(jax.jit, static_argnames=("level",))
def _separations(state: State, scales: Array, *, level: int) -> Array:
    """``(cap, cap)``: the squared distance between the endpoints two atoms of a level give,
    ``s_l² |b − b'|²`` (the same on every path).  As ``moves.separations``."""
    b = state.theta[level][:, :, 0]
    gap = b[:, None, :] - b[None, :, :]
    on = state.on[level]
    both = on[:, None] & on[None, :] & ~jnp.eye(on.shape[0], dtype=bool)
    return jnp.where(both, scales[level] ** 2 * jnp.sum(gap * gap, axis=-1), jnp.inf)


# --- §9: the lists ---------------------------------------------------------------------------


@functools.partial(jax.jit, static_argnames=("level",))
def _conditional(state: State, y: Array, scales: Array, t: Array, crow: Array, *, level: int) -> Array:
    """As ``lists.conditional``: for every chain, the log weight of its path with each atom of
    the level in place of its own, ``(N, W, cap_l)``."""
    geo = geometry(state, scales)
    lab = state.paths.lab
    b, s = state.theta[level][:, :, 0], scales[level]
    a = geo.e - s * b[lab[:, level]]
    logpi = jnp.where(state.paths.use, 0.0, -jnp.inf).astype(a.dtype)
    for j in range(len(state.w)):
        if j != level:
            logpi = logpi + log0(jnp.where(state.on[j], state.w[j], 0.0))[lab[:, j]]
    gap = (y[:, None, :] - a[crow])[:, :, None, :] - s * b[None, None, :, :]
    own = log0(jnp.where(state.on[level], state.w[level], 0.0))
    return logpi[crow][..., None] + own[None, None, :] - jnp.sum(gap * gap, axis=-1) / (2.0 * t)


# --- changes of support that differ from the affine rule's ------------------------------------


def initial(L: int, m: int, cap: int, dtype: object = np.float32) -> State:
    """One atom per level (§7.1), at the mode of the prior."""
    theta = tuple(jnp.zeros((cap, m, 1), dtype=dtype) for _ in range(L))
    w = tuple(jnp.zeros((cap,), dtype=dtype).at[0].set(1.0) for _ in range(L))
    on = tuple(jnp.zeros((cap,), dtype=bool).at[0].set(True) for _ in range(L))
    return State(theta, w, on, every_path((cap,) * L))


def from_atoms(bs: list[np.ndarray], ws: list[np.ndarray], cap: int) -> State:
    """A state from given atoms ``(K_l, m)`` and weights ``(K_l,)``, every path listed."""
    theta, w, on = [], [], []
    for b, wt in zip(bs, ws, strict=True):
        k = b.shape[0]
        theta.append(jnp.zeros((cap, b.shape[1], 1), dtype=b.dtype).at[:k, :, 0].set(b))
        w.append(jnp.zeros((cap,), dtype=b.dtype).at[:k].set(wt / wt.sum()))
        on.append(jnp.zeros((cap,), dtype=bool).at[:k].set(True))
    return State(tuple(theta), tuple(w), tuple(on), every_path((cap,) * len(bs)))


def transferred(state: State, scales: np.ndarray, level: int, up: bool) -> State:
    """As ``moves.transferred``, for shifts: two shifts in a row are one.  ``up``: the single
    atom ``b`` of ``level`` and atom ``i`` of the next level become the atom ``b + (s'/s) b_i`` of
    ``level``.  Not ``up``: atom ``j`` of ``level`` and the single atom ``b'`` of the next level
    become the atom ``b' + (s/s') b_j`` of the next level.  The other level keeps one atom at
    zero; no endpoint changes."""
    theta, w, on = _moves._arrays(state)
    lo, hi = level, level + 1
    s, sp = float(scales[lo]), float(scales[hi])
    src, dst = (hi, lo) if up else (lo, hi)
    one = int(np.flatnonzero(on[dst])[0])
    many = np.flatnonzero(on[src])
    ratio = sp / s if up else s / sp
    new = theta[dst][one].astype(np.float64)[None] + ratio * theta[src][many].astype(np.float64)
    weights_ = w[src][many].copy()
    for lv in (lo, hi):
        theta[lv][:] = 0.0
        w[lv][:] = 0.0
        on[lv][:] = False
    theta[dst][: len(many)] = new
    w[dst][: len(many)] = weights_ / weights_.sum()
    on[dst][: len(many)] = True
    w[src][0] = 1.0
    on[src][0] = True
    out = _moves._state(theta, w, on, state.paths)
    if state.paths.idx is not None:  # §9: the listed paths are the same paths, renamed
        chains = np.array(state.paths.chains)
        to = np.full(theta[src].shape[0], -1)
        to[many] = np.arange(len(many))
        ok = (chains >= 0).all(-1)
        chains[..., dst] = np.where(ok, to[np.where(ok, chains[..., src], 0)], -1)
        chains[..., src] = np.where(ok, 0, -1)
        out = _lists.with_chains(out, chains)
    return out


@functools.partial(jax.jit, static_argnames=("level",))
def _pair_mass(state: State, y: Array, scales: Array, t: Array, *, level: int) -> Array:
    """``(cap_l, cap_{l+1})``: the data on each pair of atoms of ``level`` and the next,
    ``Σ_n Σ_{κ ∋ (l,a), (l+1,m)} r_{n,κ}``."""
    idx, lab = state.paths.idx, state.paths.lab
    _, r, _ = respond(state, y, scales, t, idx)
    hi = state.w[level + 1].shape[0]
    both = lab[:, level] * hi + lab[:, level + 1]
    slot = jnp.broadcast_to(both[None, :] if idx is None else both[idx], r.shape).reshape(-1)
    return jax.ops.segment_sum(r.reshape(-1), slot, state.w[level].shape[0] * hi).reshape(-1, hi)


def folded(state: State, scales: np.ndarray, level: int, mass: np.ndarray, keep: np.ndarray) -> State | None:
    """Two levels written as one (``Constants.fold``).  Two shifts in a row are one, so the pair
    of atoms ``(a, m)`` of ``level`` and the next is the atom ``b_a + (s'/s) b_m`` of ``level``;
    the pairs ``keep`` become its atoms, with the weights ``mass / Σ mass`` (the weight step of
    §3 for those atoms).  Every later level takes the atoms of the level after it, scaled so
    that their shifts are the same, and the last level is left with one atom at zero.  The
    endpoints through the kept pairs do not change.  The arrays keep their sizes and must have
    the room.  ``None`` if a datum would be left without a listed path."""
    theta, w, on = _moves._arrays(state)
    L = len(w)
    lo, hi = level, level + 1
    pairs = np.argwhere(keep & on[lo][:, None] & on[hi][None, :])
    ratio = float(scales[hi]) / float(scales[lo])
    new = theta[lo][pairs[:, 0]].astype(np.float64) + ratio * theta[hi][pairs[:, 1]].astype(np.float64)
    share = np.asarray(mass, np.float64)[pairs[:, 0], pairs[:, 1]]
    later = [(np.flatnonzero(on[j + 1]), float(scales[j + 1]) / float(scales[j])) for j in range(hi, L - 1)]
    moved = [(theta[j + 1][at].astype(np.float64) * r, w[j + 1][at].copy()) for (at, r), j in zip(later, range(hi, L - 1), strict=True)]
    for lv in range(lo, L):
        theta[lv][:] = 0.0
        w[lv][:] = 0.0
        on[lv][:] = False
    theta[lo][: len(pairs)] = new
    w[lo][: len(pairs)] = share / share.sum()
    on[lo][: len(pairs)] = True
    for j, (atoms, weights_) in zip(range(hi, L - 1), moved, strict=True):
        theta[j][: len(atoms)] = atoms
        w[j][: len(atoms)] = weights_ / weights_.sum()
        on[j][: len(atoms)] = True
    w[L - 1][0] = 1.0
    on[L - 1][0] = True
    out = _moves._state(theta, w, on, state.paths)
    if state.paths.idx is not None:  # §9: the listed paths through the kept pairs, renamed
        chains = np.array(state.paths.chains)
        ok = (chains >= 0).all(-1)
        safe = np.where(ok[..., None], chains, 0)
        to = np.full(keep.shape, -1)
        to[pairs[:, 0], pairs[:, 1]] = np.arange(len(pairs))
        cols = [safe[..., j] for j in range(lo)] + [to[safe[..., lo], safe[..., hi]]]
        for (at, _), j in zip(later, range(hi, L - 1), strict=True):
            rank = np.full(len(on[j + 1]), -1)
            rank[at] = np.arange(len(at))
            cols.append(rank[safe[..., j + 1]])
        cols.append(np.zeros_like(safe[..., 0]))
        renamed = np.stack(cols, axis=-1)
        good = ok & (renamed >= 0).all(-1)
        if not good.any(axis=1).all():
            return None
        out = _lists.with_chains(out, np.where(good[..., None], renamed, -1))
    return out


def listed_nll(bs: list[np.ndarray], ws: list[np.ndarray], y: np.ndarray, scales: np.ndarray, t: float,
               key: Array, size: int, tol: float = 1e-3) -> np.ndarray:  # fmt: skip
    """``−log p_t(y_n)`` per datum for a law given by its atoms ``(K_l, m)`` and weights, without
    the constant shared by every fit, summed over a list of ``size`` paths per datum found one
    level at a time (§9; ``lists.fresh``).  An evaluation for laws with too many paths to
    enumerate: an upper bound of the exact value, close when the listed paths hold the mass."""
    dtype = np.asarray(y).dtype
    theta = tuple(jnp.asarray(b, dtype)[:, :, None] for b in bs)
    w = tuple(jnp.asarray(v, dtype) / float(np.sum(v)) for v in ws)
    on = tuple(jnp.ones(v.shape[0], dtype=bool) for v in w)
    sc, tt = jnp.asarray(scales, dtype), jnp.asarray(t, dtype)
    out = []
    for i in range(0, len(y), 250):  # the data are scored apart from one another: in pieces, for memory
        part = jnp.asarray(y[i : i + 250])
        state = _lists.fresh(State(theta, w, on, None), part, sc, tt, key, size, tol, respond=respond, alternatives=_conditional)
        out.append(np.asarray(respond(state, part, sc, tt, state.paths.idx)[0], np.float64))
    return np.concatenate(out)


def span(y: np.ndarray) -> np.ndarray:
    """An orthonormal basis ``(d, m)`` of a subspace that holds every datum, ``m = min(N, d)``.
    The data in its coordinates are ``y @ basis``; an atom in them is ``b @ basis.T`` in the
    coordinates of the data."""
    q, _ = np.linalg.qr(np.asarray(y).T)
    return q.astype(y.dtype)


def kit(d: float | None = None) -> SimpleNamespace:
    """The functions of the translation rule that the loop of ``anneal`` calls.  ``d``: the
    dimension of the model, when the arrays are narrower (see the top of this file)."""

    def dim(y: Array) -> Array:
        return jnp.asarray(y.shape[1] if d is None else d, y.dtype)

    def descend(state, y, scales, t, tol, max_steps):
        return _descend(state, y, scales, t, tol, max_steps, dim(y))

    def laplace(state, y, scales, t):
        return _laplace(state, y, scales, t, dim(y))

    def splits(state, y, scales, t):
        return _splits(state, y, scales, t, dim(y))

    def split_root(lam, g, on, lo, hi, width):
        return _split_root(lam, g, on, lo, hi, jnp.asarray(width if d is None else d, lam.dtype))

    moves = SimpleNamespace(
        splits=splits, ghosts=_ghosts, separations=_separations, split_root=split_root, transferred=transferred,
        pair_mass=_pair_mass, folded=folded,
        free_slot=_moves.free_slot, with_split=_moves.with_split, with_ghost=_moves.with_ghost,
        without=_moves.without, merged=_moves.merged,
    )  # fmt: skip
    lists = SimpleNamespace(
        start=functools.partial(_lists.start, respond=respond), with_chains=_lists.with_chains,
        resample=functools.partial(_lists.resample, alternatives=_conditional),
        fresh=functools.partial(_lists.fresh, respond=respond, alternatives=_conditional),
        twinned=_lists.twinned, moved=_lists.moved,
    )  # fmt: skip
    return SimpleNamespace(lists=lists, moves=moves, descend=descend, laplace=laplace, packed=lambda state: state,
                           grow=grow, initial=initial)  # fmt: skip
