"""Candidates for creating and removing an atom (ALGORITHM.md §4.1, §4.2, §5)."""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .model import State, blocks, by_group, caps, datum_atom, geometry, log0, onehot, path_moments, path_second, responsibilities, spread


class Splits(NamedTuple):
    """§4.1 for every atom of one level."""

    mu: Array
    """``(cap,)``: the largest eigenvalue of ``𝓜_{l,k}``."""
    v: Array
    """``(cap, d, d+1)``: its eigenvector ``V``, ``‖V‖_F = 1``."""
    a: Array
    """``(cap,)``: the size of the split."""
    excess: Array
    """``(cap,)``: ``(μ − 2 d t²) / (N w s²)``, positive for a candidate (§4.1); ``−inf`` off
    the support."""
    gain: Array
    """``(cap,)``: ``ΔF_t^split`` of §4.4, the change of ``F_t`` at the proposed split before
    any descent; ``+inf`` where the atom is not a candidate."""
    m0: Array
    """``(cap, d r, d r)``: ``𝓜⁰_{l,k}`` of §7.2, in working coordinates."""
    g: Array
    """``(cap, d r, d r)``: ``𝒢_{l,k}`` of §7.2."""


def top(mat: Array) -> tuple[Array, Array, Array]:
    """Largest eigenvalue and its eigenvector, for a batch of symmetric matrices, and the
    resolution of the eigenvalue in floating point (§10, "tolerance of the eigenvector
    computation").  §4.1 asks only for products with ``𝓜``; at these sizes the matrix is
    formed and diagonalized."""
    lam, vec = jnp.linalg.eigh(0.5 * (mat + jnp.swapaxes(mat, -1, -2)))
    noise = mat.shape[-1] * jnp.finfo(mat.dtype).eps * jnp.maximum(jnp.abs(lam[..., 0]), jnp.abs(lam[..., -1]))
    return lam[..., -1], vec[..., :, -1], noise


@jax.jit
def splits(state: State, y: Array, scales: Array, t: Array) -> tuple[Splits, ...]:
    cap = caps(state)
    L = len(cap)
    d = state.theta[0].shape[1]
    lab, idx = state.paths.lab, state.paths.idx
    geo = geometry(state, scales)
    nll, r, res = responsibilities(geo, y, t, idx)
    n, _ = path_moments(r, res, state.paths)
    second = path_second(r, res, state.paths)  # N_κ Σ_κ
    out = []
    for i in range(L):
        oh = onehot(state, i, y.dtype)
        f, dm, s, q = geo.f[i], geo.D[i], scales[i], geo.Q[i]
        rk = f.shape[1]
        dsd = jnp.einsum("pij,pik,pkl->pjl", dm, second, dm)
        dd = n[:, None, None] * jnp.einsum("pij,pik->pjk", dm, dm)
        pre = state.paths.pre[i]
        m0 = s * s * blocks(pre, lab[:, i], cap[i], f, dsd).reshape(cap[i], d * rk, d * rk)
        g = s * s * blocks(pre, lab[:, i], cap[i], f, dd).reshape(cap[i], d * rk, d * rk)
        mu, vec, noise = top(m0 - t * g)
        v = vec.reshape(cap[i], d, rk)
        zeta = jnp.einsum("pij,pjb,pb->pi", dm, v[lab[:, i]], f)
        fourth = s**4 * (oh.T @ (n * jnp.sum(zeta * zeta, axis=-1) ** 2))
        a = jnp.sqrt(jnp.maximum(mu, 0.0) / jnp.where(fourth > 0, fourth, 1.0))
        mass = oh.T @ n
        # a candidate has μ > 2 d t² by more than the eigenvalue's float resolution: where the
        # data sit closer than √t to their endpoints 𝓜 is negative on what it sees and exactly
        # zero elsewhere, and a computed zero is not a candidate
        excess = (mu - noise - 2.0 * d * t * t) / jnp.where(mass > 0, mass * s * s, 1.0)
        excess = jnp.where(state.on[i] & (mass > 0), excess, -jnp.inf)
        # §4.4, within a level: F_t at the proposed split minus F_t.  A path through the atom
        # becomes two of half its weight at e_κ ± η_κ, η_κ = s a ζ_κ, so per datum
        # p_new / p = 1 + Σ_{κ ∋ (l,k)} r_{nκ} (exp(−|η_κ|²/2t) cosh(res·η_κ/t) − 1); the sum is
        # taken in logarithms (cosh overflows at low t) and the logs are summed over the data
        eta = s * a[lab[:, i]][:, None] * zeta  # (P, d)
        x = jnp.abs(jnp.sum(res * spread(eta, idx), axis=-1)) / t
        c = -spread(jnp.sum(eta * eta, axis=-1), idx) / (2.0 * t) + x + jnp.log1p(jnp.exp(-2.0 * x)) - jnp.log(2.0)
        # per datum and atom: 1 + Σ_{κ ∋ (l,k)} r (e^c − 1), with the largest c taken out
        peak = jnp.max(jnp.where(r > 0, c, -jnp.inf), axis=1, keepdims=True)
        peak = jnp.where(jnp.isfinite(peak), jnp.maximum(peak, 0.0), 0.0)
        through = datum_atom(r * jnp.exp(c - peak), state, i)
        rest = jnp.clip(1.0 - datum_atom(r, state, i), 0.0, 1.0)
        data = -jnp.sum(peak + jnp.log(through + rest * jnp.exp(-peak)), axis=0)
        prior = 0.5 * d * jnp.sum(state.theta[i] ** 2, axis=(1, 2)) + d * a * a
        gain = jnp.where(excess > 0, data + prior, jnp.inf)
        out.append(Splits(mu, v @ q.T, a, excess, gain, m0, g))
    return tuple(out)


@jax.jit
def split_root(m0: Array, g: Array, on: Array, lo: Array, hi: Array, d: int, iters: int = 30) -> Array:
    """§7.2 for the affine rule: the largest ``t`` in ``[lo, hi]`` at which some atom of the
    level has ``μ(t) = λ_max(𝓜⁰ − t 𝒢) > 2 d t²``, by bisection in ``log t``; ``0`` if none."""

    def gap(logt):
        tt = jnp.exp(logt)
        mu, _, noise = top(m0 - tt * g)
        return jnp.max(jnp.where(on, mu - noise - 2.0 * d * tt * tt, -jnp.inf))

    a, b = jnp.log(lo), jnp.log(hi)

    def body(_, ab):
        a, b = ab
        mid = 0.5 * (a + b)
        up = gap(mid) > 0
        return jnp.where(up, mid, a), jnp.where(up, b, mid)

    a2, _ = jax.lax.fori_loop(0, iters, body, (a, b))
    root = jnp.exp(a2)
    return jnp.where(gap(b) > 0, hi, jnp.where(gap(a) > 0, root, 0.0))


def pinv_sym(mat: Array) -> Array:
    """Pseudo-inverse of a symmetric positive semi-definite matrix: the solution of smallest
    norm (§4.2).  Eigenvalues below float resolution count as zero (numerical only)."""
    lam, vec = jnp.linalg.eigh(0.5 * (mat + mat.T))
    keep = lam > lam[-1] * mat.shape[0] * jnp.finfo(mat.dtype).eps
    return (vec * jnp.where(keep, 1.0 / jnp.where(keep, lam, 1.0), 0.0)[None, :]) @ vec.T


class Ghosts(NamedTuple):
    """§4.2 for one level: the ghosts after the climb."""

    theta: Array
    """``(G, d, d+1)``."""
    logg: Array
    """``(G,)``: ``log g_l(Θ)``."""
    near: Array
    """``(G,)``: the squared separation (see ``separations``) from the closest atom."""
    eps: Array
    """``(G,)``: the mass that minimizes ``𝓛_t`` on the line toward the ghost (§4.2.4)."""


def _open(state: State, geo, scales: Array, level: int):
    """``a_κ'``, ``D_κ'``, ``f_κ'`` and ``log π_κ'`` of §4.2, one level left open: per open path
    of the table, from its representative row with that row's own atom taken out."""
    reps = state.paths.reps[level]
    lab = state.paths.lab[reps]
    f, dm, s = geo.f[level][reps], geo.D[level][reps], scales[level]
    own = (state.theta[level] @ geo.Q[level])[lab[:, level]]
    a = geo.e[reps] - s * jnp.einsum("pij,pjb,pb->pi", dm, own, f)
    logpi = jnp.where(state.paths.use[reps], 0.0, -jnp.inf).astype(f.dtype)
    for j in range(len(state.w)):
        if j != level:
            logpi = logpi + log0(jnp.where(state.on[j], state.w[j], 0.0))[lab[:, j]]
    return a, dm, f, logpi


def _open_quad(dm: Array, f: Array, logpi: Array) -> Array:
    """The form ``Σ_κ' π_κ' |D_κ' Δ f_κ'|²`` on changes ``Δ`` of an atom, as a ``(d r, d r)``
    matrix, with the weights of the open paths summing to one (a list of paths, §9, need not
    hold all the mass).  Differences of atoms are taken before it is applied, so that two atoms
    that nearly coincide are told apart in float32."""
    pi = jnp.exp(logpi - jax.nn.logsumexp(logpi))
    dd = jnp.einsum("pij,pik->pjk", dm, dm)
    rk = f.shape[1]
    out = by_group(jnp.zeros(f.shape[0], jnp.int32), 1, lambda p_, dd_, f_: jnp.einsum("p,pjJ,pb,pc->pjbJc", p_, dd_, f_, f_), (pi, dd, f))
    return out.reshape(dm.shape[1] * rk, dm.shape[1] * rk)


def _open_sum(v: Array, ridx: Array | None, rows: int) -> Array:
    """``Σ_n`` of a quantity per datum and open path, ``(N, S, …)``, per open path of the table."""
    if ridx is None:
        return jnp.sum(v, axis=0)
    return jax.ops.segment_sum(v.reshape((-1,) + v.shape[2:]), ridx.reshape(-1), rows)


@functools.partial(jax.jit, static_argnames=("level", "starts", "max_steps"))
def ghosts(
    state: State, y: Array, scales: Array, t: Array, tol: Array, *, level: int, starts: int, max_steps: int
) -> Ghosts:
    cap = caps(state)
    last = level == len(cap) - 1
    d = state.theta[0].shape[1]
    geo = geometry(state, scales)
    idx, ridx = state.paths.idx, state.paths.ridx[level]
    nll, r, _ = responsibilities(geo, y, t, idx)
    a, dm, f, logpi = _open(state, geo, scales, level)
    s, q = scales[level], geo.Q[level]
    rk = f.shape[1]
    count = y.shape[0]
    centred = y[:, None, :] - spread(a, ridx)  # y_n − a_κ', over each datum's open paths
    logpi_n = spread(logpi, ridx)

    def logq(phi):
        gap = centred - spread(s * jnp.einsum("pij,jb,pb->pi", dm, phi, f), ridx)
        return logpi_n - jnp.sum(gap * gap, axis=-1) / (2.0 * t) + nll[:, None]

    def logg(phi):
        return jax.nn.logsumexp(logq(phi)) - jnp.log(count)

    def climb(phi):  # §4.2.2: one step
        lq = logq(phi)
        qn = jax.nn.softmax(lq.ravel()).reshape(lq.shape)
        nq = _open_sum(qn, ridx, f.shape[0])
        mq = _open_sum(qn[..., None] * centred, ridx, f.shape[0])
        if last:  # D = I: the same (r × r) system for every row
            gram = s * jnp.einsum("p,pb,pc->bc", nq, f, f)
            return jnp.einsum("pj,pb->jb", mq, f) @ pinv_sym(gram)
        kron = s * jnp.einsum("p,pij,piJ,pb,pc->jbJc", nq, dm, dm, f, f).reshape(d * rk, d * rk)
        rhs = jnp.einsum("pi,pij,pb->jb", mq, dm, f).reshape(d * rk)
        return (pinv_sym(kron) @ rhs).reshape(d, rk)

    def one(phi):
        def cond(c):
            _, gain, it = c
            return (gain > tol) & (it < max_steps)

        def body(c):
            cur, _, it = c
            new = climb(cur)
            gain = logg(new) - logg(cur)
            return jnp.where(gain > 0, new, cur), gain, it + 1

        end, _, _ = jax.lax.while_loop(cond, body, (phi, jnp.asarray(jnp.inf, y.dtype), 0))
        return end

    # §4.2.1: the worst-explained data, each on its most responsible path
    worst = jnp.argsort(-nll)[:starts]
    best = jnp.argmax(r[worst], axis=1)
    o = state.paths.where[level][best if idx is None else idx[worst, best]]
    pull = jnp.linalg.solve(dm[o], (y[worst] - a[o])[..., None])[..., 0]
    phi = pull[:, :, None] * f[o][:, None, :] / (s * jnp.sum(f[o] * f[o], axis=-1))[:, None, None]
    phi = jax.vmap(one)(phi)

    lg = jax.vmap(logg)(phi)
    logu = jax.vmap(lambda p: jax.nn.logsumexp(logq(p), axis=1))(phi)  # log p(y_n | ghost)/p(y_n)
    # §4.2.3: not at an existing atom
    quad = _open_quad(dm, f, logpi)
    gap = (phi[:, None] - (state.theta[level] @ q)[None]).reshape(phi.shape[0], cap[level], -1)
    sep = s * s * jnp.einsum("gka,ab,gkb->gk", gap, quad, gap)
    near = jnp.min(jnp.where(state.on[level][None, :], sep, jnp.inf), axis=1)

    def mass(lu):  # §4.2.4: the zero of d𝓛_t/dε on [0, 1], by bisection (the line is convex)
        x = jnp.expm1(jnp.minimum(lu, 80.0))

        def body(_, ab):
            lo, hi = ab
            mid = 0.5 * (lo + hi)
            down = jnp.sum(x / (1.0 + mid * x)) > 0
            return jnp.where(down, mid, lo), jnp.where(down, hi, mid)

        lo, hi = jax.lax.fori_loop(0, 60, body, (jnp.zeros((), y.dtype), jnp.ones((), y.dtype)))
        return 0.5 * (lo + hi)

    return Ghosts(phi @ q.T, lg, near, jax.vmap(mass)(logu))


@functools.partial(jax.jit, static_argnames=("level",))
def separations(state: State, scales: Array, *, level: int) -> Array:
    """``(cap, cap)``: for two atoms of a level, the mean squared distance between the
    endpoints they give, ``Σ_κ' π_κ' |s_l D_κ' (Θ − Θ') ũ_κ'|²``, over the paths of the other
    levels.  Used for "merged" (§4.3, §10) and for the closest pair (§5)."""
    geo = geometry(state, scales)
    _, dm, f, logpi = _open(state, geo, scales, level)
    phi = state.theta[level] @ geo.Q[level]
    gap = (phi[:, None] - phi[None]).reshape(phi.shape[0], phi.shape[0], -1)
    sep = scales[level] ** 2 * jnp.einsum("kKa,ab,kKb->kK", gap, _open_quad(dm, f, logpi), gap)
    both = state.on[level][:, None] & state.on[level][None, :] & ~jnp.eye(sep.shape[0], dtype=bool)
    return jnp.where(both, sep, jnp.inf)


# --- changes of support, on the host -------------------------------------------------------


def _arrays(state: State) -> tuple[list, list, list]:
    return ([np.array(a) for a in state.theta], [np.array(a) for a in state.w], [np.array(a) for a in state.on])


def _state(theta: list, w: list, on: list, paths) -> State:
    return State(tuple(jnp.asarray(a) for a in theta), tuple(jnp.asarray(a) for a in w), tuple(jnp.asarray(a) for a in on), paths)


def free_slot(state: State, level: int) -> int | None:
    off = np.nonzero(~np.asarray(state.on[level]))[0]
    return int(off[0]) if off.size else None


def with_split(state: State, level: int, k: int, slot: int, v: np.ndarray, a: float) -> State:
    """§4.1: ``(w, Θ)`` becomes ``(w/2, Θ + aV)`` and ``(w/2, Θ − aV)``."""
    theta, w, on = _arrays(state)
    theta[level][slot] = theta[level][k] - a * v
    theta[level][k] = theta[level][k] + a * v
    w[level][k] *= 0.5
    w[level][slot] = w[level][k]
    on[level][slot] = True
    return _state(theta, w, on, state.paths)


def with_ghost(state: State, level: int, slot: int, th: np.ndarray, eps: float) -> State:
    """§4.2.4: a fraction ``ε`` of the level's mass moves to the ghost."""
    theta, w, on = _arrays(state)
    w[level] *= 1.0 - eps
    theta[level][slot] = th
    w[level][slot] = eps
    on[level][slot] = True
    return _state(theta, w, on, state.paths)


def without(state: State, level: int, k: int) -> State:
    """§5: remove an atom; the others keep their proportions."""
    theta, w, on = _arrays(state)
    theta[level][k] = 0.0
    w[level][k] = 0.0
    on[level][k] = False
    w[level] /= w[level].sum()
    return _state(theta, w, on, state.paths)


def merged(state: State, level: int, k: int, j: int) -> State:
    """§5: a pair becomes one atom at the weighted mean with the summed weight."""
    theta, w, on = _arrays(state)
    total = w[level][k] + w[level][j]
    theta[level][k] = (w[level][k] * theta[level][k] + w[level][j] * theta[level][j]) / total
    w[level][k] = total
    theta[level][j] = 0.0
    w[level][j] = 0.0
    on[level][j] = False
    return _state(theta, w, on, state.paths)


def transferred(state: State, scales: np.ndarray, level: int, up: bool) -> State:
    """Move the atoms of one of two adjacent levels to the other without changing any endpoint.
    One of the levels ``level`` and ``level + 1`` must hold a single atom.

    An atom is the affine map ``x ↦ x + s (b + A x)``, and two affine maps in a row are one
    affine map.  ``up``: the single atom ``(b, A)`` of ``level`` followed by atom ``i`` of the
    next level becomes one atom of ``level``,

        b_i' = b + (s'/s) (b_i + s A_i b),      A_i' = A + (s'/s) A_i (I + s A),

    and the next level keeps one atom at zero, which does nothing.  Not ``up``: atom ``j`` of
    ``level`` followed by the single atom ``(b', A')`` of the next level becomes one atom of
    the next level,

        b_j'' = b' + (s/s') (I + s' A') b_j,    A_j'' = A' + (s/s') (I + s' A') A_j,

    and ``level`` keeps one atom at zero.  The moved atoms keep their weights.  The level that
    receives them must have room.  On level 0 only ``b`` acts (the input state is the origin)."""
    theta, w, on = _arrays(state)
    lo, hi = level, level + 1
    s, sp = float(scales[lo]), float(scales[hi])
    d = theta[lo].shape[1]
    eye = np.eye(d)
    src, dst = (hi, lo) if up else (lo, hi)
    one = int(np.flatnonzero(on[dst])[0])
    many = np.flatnonzero(on[src])
    b0, a0 = theta[dst][one][:, 0].astype(np.float64), theta[dst][one][:, 1:].astype(np.float64)
    new = np.zeros((len(many), d, d + 1))
    for j, i in enumerate(many):
        bi, ai = theta[src][i][:, 0].astype(np.float64), theta[src][i][:, 1:].astype(np.float64)
        if up:
            new[j, :, 0] = b0 + (sp / s) * (bi + s * ai @ b0)
            new[j, :, 1:] = a0 + (sp / s) * ai @ (eye + s * a0)
        else:
            m = eye + sp * a0
            new[j, :, 0] = b0 + (s / sp) * m @ bi
            new[j, :, 1:] = a0 + (s / sp) * m @ ai
    if lo == 0 and up:
        new[:, :, 1:] = 0.0  # level 0: the A of an atom is not seen and is held at zero
    weights = w[src][many].copy()
    for lv in (lo, hi):
        theta[lv][:] = 0.0
        w[lv][:] = 0.0
        on[lv][:] = False
    theta[dst][: len(many)] = new
    w[dst][: len(many)] = weights / weights.sum()
    on[dst][: len(many)] = True
    w[src][0] = 1.0
    on[src][0] = True
    out = _state(theta, w, on, state.paths)
    if state.paths.idx is not None:  # §9: the listed paths are the same paths, renamed
        from . import lists

        chains = np.array(state.paths.chains)
        to = np.full(theta[src].shape[0], -1)
        to[many] = np.arange(len(many))
        ok = (chains >= 0).all(-1)
        chains[..., dst] = np.where(ok, to[np.where(ok, chains[..., src], 0)], -1)
        chains[..., src] = np.where(ok, 0, -1)
        out = lists.with_chains(out, chains)
    return out
