"""The objective over supports: the Laplace approximation of ``−log Z_t`` (ALGORITHM.md §2).

``H`` is the Hessian of ``F_t`` in the atom coordinates and the ``K_l − 1`` free weights of
each level.  With ``j_{n,κ} = π_κ k_t(y_n − e_κ)`` and ``z = ∇ log j``,

    −∇² log p_t(y_n) = Σ_κ r_{n,κ} (−∇² log j_{n,κ}) − Σ_κ r_{n,κ} z zᵀ + g_n g_nᵀ,
    g_n = Σ_κ r_{n,κ} z_{n,κ},

which is exact.  Atom coordinates are the working coordinates of ``model`` (a rotation, which
leaves the determinant unchanged).  The ``A`` of a level-0 atom is not seen by the data (§4.0)
and is left out: its part of the determinant cancels the normalization of its prior exactly.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import gammaln

from .model import State, blocks, by_group, caps, datum_atom, geometry, path_moments, path_second, penalty, ranks, responsibilities


@functools.lru_cache(maxsize=None)
def layout(cap: tuple[int, ...], d: int) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Where each level's atom coordinates ``(k, j, b)`` and weights start, and the total."""
    r = ranks(len(cap), d)
    sizes = [c * d * ri for c, ri in zip(cap, r, strict=True)]
    aoff = tuple(int(v) for v in np.concatenate([[0], np.cumsum(sizes)])[:-1])
    woff = tuple(int(sum(sizes) + v) for v in np.concatenate([[0], np.cumsum(cap)])[:-1])
    return aoff, woff, int(sum(sizes) + sum(cap))


def hessian(state: State, y: Array, scales: Array, t: Array) -> tuple[Array, Array]:
    """``−log p_t(y_n)`` per datum, and the Hessian of ``F_t`` in every atom coordinate and
    every weight (before the weights of a level are tied by their sum)."""
    cap = caps(state)
    L = len(cap)
    d = state.theta[0].shape[1]
    dtype = y.dtype
    rk = ranks(L, d)
    aoff, woff, size = layout(cap, d)
    paths = state.paths
    lab, idx = paths.lab, paths.idx
    geo = geometry(state, scales)
    nll, r, res = responsibilities(geo, y, t, idx)
    n, m = path_moments(r, res, paths)
    w_excess = path_second(r, res, paths) - t * n[:, None, None] * jnp.eye(d, dtype=dtype)
    winv = [jnp.where(state.w[i] > 0, 1.0 / jnp.where(state.w[i] > 0, state.w[i], 1.0), 0.0) for i in range(L)]

    # g_n g_nᵀ: the gradient of log p_t(y_n) per datum
    cols = []
    for i in range(L):
        if idx is None:
            v = jnp.einsum("npi,pij->npj", res, geo.D[i]) * r[..., None]
            fk = (lab[:, i, None] == jnp.arange(cap[i])[None, :]).astype(dtype)[:, :, None] * geo.f[i][:, None, :]
            col = jnp.einsum("npj,pkb->nkjb", v, fk)
        else:
            v = jnp.einsum("nsi,nsij->nsj", res, geo.D[i][idx]) * r[..., None]
            col = datum_atom(v[..., :, None] * geo.f[i][idx][..., None, :], state, i)
        cols.append((scales[i] / t) * col.reshape(y.shape[0], -1))
    for i in range(L):
        cols.append(datum_atom(r, state, i) * winv[i][None, :])
    g = jnp.concatenate(cols, axis=1)
    h = g.T @ g

    c = [jnp.einsum("pi,pij->pj", m, geo.D[i]) for i in range(L)]

    def over_rows(i: int, k: int, gid: Array, groups: int, term, args: tuple[Array, ...]) -> Array:
        """``Σ`` over the rows of each group of ``term``, which is given the rows of one piece
        ``(Q, P, …)`` and sums over them.  With the pieces of ``model.pieces`` at hand (a state
        from ``model.packed``) a piece is up to 64 rows of one group; else it is one row."""
        if not paths.cut:
            return by_group(gid, groups, term, tuple(a[:, None] for a in args))
        piece, mask = paths.cut[i][k]
        first = jnp.where(mask.reshape(mask.shape + (1,) * (args[0].ndim - 1)), args[0][piece], 0.0)
        return by_group(gid[piece[:, 0]], groups, term, (first, *[a[piece] for a in args[1:]]))

    for i in range(L):
        s, f, dm = scales[i], geo.f[i], geo.D[i]
        blk = cap[i] * d * rk[i]
        # same atom: −(s²/t²) Σ_κ (f fᵀ) ⊗ Dᵀ(S_κ − t N_κ I)D, and the prior's d
        dwd = jnp.einsum("pij,pik,pkl->pjl", dm, w_excess, dm)
        if i == L - 1 and paths.cut:  # the rows share nothing there: by pieces

            def own(f_, f2_, w_):
                return jnp.einsum("qpbc,qpjJ->qjbJc", f_[..., :, None] * f2_[..., None, :], w_)

            same = over_rows(i, i, lab[:, i], cap[i], own, (f, f, dwd))
        else:
            same = blocks(paths.pre[i], lab[:, i], cap[i], f, dwd)
        same = -(s * s / (t * t)) * same.reshape(cap[i], d * rk[i], d * rk[i]) + d * jnp.eye(d * rk[i], dtype=dtype)
        # the atoms' blocks along the diagonal of the level's part
        same = jnp.einsum("kab,kl->kalb", same, jnp.eye(cap[i], dtype=dtype)).reshape(blk, blk)
        h = h.at[aoff[i] : aoff[i] + blk, aoff[i] : aoff[i] + blk].add(same)
        # atoms of two levels on one path
        between = jnp.broadcast_to(jnp.eye(d, dtype=dtype), dm.shape)  # Π_{i<j<k} (I + s_j A_j)
        for k in range(i + 1, L):
            sk, dk = scales[k], geo.D[k]
            pair = lab[:, i] * cap[k] + lab[:, k]
            dwdk = jnp.einsum("pij,pil,plJ->pjJ", dm, w_excess, dk)
            rot = jnp.einsum("ic,pij->pcj", geo.Q[k][1:], between)

            def term(f_, w_, fk_, rot_, c_, s=s, sk=sk):
                # Σ over the rows of a piece of f_b (DᵀWD)_{jJ} f'_c, as one matrix product
                x = -(s * sk / (t * t)) * jnp.einsum("qpbc,qpjJ->qjbJc", f_[..., :, None] * fk_[..., None, :], w_)
                # the endpoint is bilinear in the two atoms: −(1/t) m_κᵀ ∂²e_κ
                return x - (s * sk / t) * jnp.einsum("qpbJ,qpcj->qjbJc", f_[..., :, None] * c_[..., None, :], rot_)

            x = over_rows(i, k, pair, cap[i] * cap[k], term, (f, dwdk, geo.f[k], rot, c[k]))
            cross = x.reshape(cap[i], cap[k], d, rk[i], d, rk[k]).transpose(0, 2, 3, 1, 4, 5)
            cross = cross.reshape(blk, cap[k] * d * rk[k])
            h = h.at[aoff[i] : aoff[i] + blk, aoff[k] : aoff[k] + cap[k] * d * rk[k]].add(cross)
            h = h.at[aoff[k] : aoff[k] + cap[k] * d * rk[k], aoff[i] : aoff[i] + blk].add(cross.T)
            between = geo.M[k] @ between
        # an atom and a weight on one path: −(s/t) Σ_κ Dᵀ m_κ fᵀ / w
        cf = c[i][:, :, None] * f[:, None, :]
        for k in range(L):
            pair = lab[:, i] * cap[k] + lab[:, k]
            aw = jax.ops.segment_sum(cf, pair, cap[i] * cap[k]).reshape(cap[i], cap[k], d, rk[i])
            aw = -(s / t) * aw.transpose(0, 2, 3, 1).reshape(blk, cap[k]) * winv[k][None, :]
            h = h.at[aoff[i] : aoff[i] + blk, woff[k] : woff[k] + cap[k]].add(aw)
            h = h.at[woff[k] : woff[k] + cap[k], aoff[i] : aoff[i] + blk].add(aw.T)
        # weights of two levels: −C / (w w')
        for k in range(i + 1, L):
            pair = lab[:, i] * cap[k] + lab[:, k]
            ww = -jax.ops.segment_sum(n, pair, cap[i] * cap[k]).reshape(cap[i], cap[k])
            ww = ww * winv[i][:, None] * winv[k][None, :]
            h = h.at[woff[i] : woff[i] + cap[i], woff[k] : woff[k] + cap[k]].add(ww)
            h = h.at[woff[k] : woff[k] + cap[k], woff[i] : woff[i] + cap[i]].add(ww.T)
    return nll, h


def reduced(state: State, y: Array, scales: Array, t: Array) -> tuple[Array, Array, Array]:
    """``−log p_t(y_n)`` per datum, the Hessian of ``F_t`` in the atom coordinates and the
    ``K_l − 1`` free weights of each level (§2), and which rows are in use (the others are
    rows of the identity)."""
    cap = caps(state)
    L = len(cap)
    d = state.theta[0].shape[1]
    dtype = y.dtype
    rk = ranks(L, d)
    aoff, woff, size = layout(cap, d)
    nll, h = hessian(state, y, scales, t)
    active = jnp.zeros((size,), dtype=bool)
    for i in range(L):
        # the K_l − 1 free weights: the last atom of the support takes what the others leave
        dep = jnp.max(jnp.where(state.on[i], jnp.arange(cap[i]), -1))
        free = state.on[i] & (jnp.arange(cap[i]) != dep)
        tied = jnp.zeros((size,), dtype=dtype).at[woff[i] : woff[i] + cap[i]].set(free.astype(dtype))
        h = h - tied[:, None] * h[woff[i] + dep][None, :]
        h = h - h[:, woff[i] + dep][:, None] * tied[None, :]
        active = active.at[woff[i] : woff[i] + cap[i]].set(free)
        active = active.at[aoff[i] : aoff[i] + cap[i] * d * rk[i]].set(jnp.repeat(state.on[i], d * rk[i]))
    h = jnp.where(active[:, None] & active[None, :], h, jnp.eye(size, dtype=dtype))
    return nll, 0.5 * (h + h.T), active


@jax.jit
def laplace(state: State, y: Array, scales: Array, t: Array) -> tuple[Array, Array, Array]:
    """``−log Z_t`` (§2) as ``Σ_n nll_n + rest``: the per-datum part, so that differences
    between supports are summed per datum, and everything else.  The third value says whether
    the determinant exists (it does not where a weight is zero or two atoms coincide)."""
    cap = caps(state)
    L = len(cap)
    d = state.theta[0].shape[1]
    dtype = y.dtype
    rk = ranks(L, d)
    nll, h, _ = reduced(state, y, scales, t)
    diag = jnp.diagonal(h)
    scale = 1.0 / jnp.sqrt(jnp.where(diag > 0, diag, 1.0))
    chol = jnp.linalg.cholesky(h * scale[:, None] * scale[None, :])
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol))) + jnp.sum(jnp.log(jnp.where(diag > 0, diag, 1.0)))
    valid = jnp.all(diag > 0) & jnp.isfinite(logdet)
    k = [jnp.sum(state.on[i]).astype(dtype) for i in range(L)]
    n_theta = sum(k[i] * d * rk[i] for i in range(L))
    n_free = n_theta + sum(k[i] - 1 for i in range(L))
    rest = (
        penalty(state)
        + 0.5 * logdet
        - 0.5 * n_free * math.log(2.0 * math.pi)
        - 0.5 * n_theta * math.log(d / (2.0 * math.pi))
        - sum(gammaln(k[i]) + gammaln(k[i] + 1.0) for i in range(L))
    )
    return nll, rest, valid


_reduced = jax.jit(reduced)


@jax.jit
def _factor(h: Array) -> tuple[Array, Array]:
    """``log det`` of a symmetric positive definite matrix by its Cholesky factor, scaled by
    its diagonal as in ``laplace``, and whether it exists."""
    diag = jnp.diagonal(h)
    scale = 1.0 / jnp.sqrt(jnp.where(diag > 0, diag, 1.0))
    chol = jnp.linalg.cholesky(h * scale[:, None] * scale[None, :])
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol))) + jnp.sum(jnp.log(jnp.where(diag > 0, diag, 1.0)))
    return logdet, jnp.all(diag > 0) & jnp.isfinite(logdet)


def laplace_alive(state: State, y: Array, scales: Array, t: Array, step: int = 1024) -> tuple[Array, float, bool]:
    """``laplace`` for arrays of fixed sizes (``Constants.fixed``): the same value.  The
    Hessian is built in compiled code at the size of the arrays, whatever the support; the
    coordinates in use are then taken out of it and only they are factored.  A coordinate not
    in use is a row of the identity (``reduced``) and does not enter the determinant, so the
    number taken is rounded up to a multiple of ``step`` with such coordinates: the factor is
    then compiled for few sizes."""
    cap = caps(state)
    L = len(cap)
    d = state.theta[0].shape[1]
    rk = ranks(L, d)
    nll, h, active = _reduced(state, y, scales, t)
    active = np.asarray(active)
    used, spare = np.flatnonzero(active), np.flatnonzero(~active)
    take = np.concatenate([used, spare[: (-len(used)) % step]])
    idx = jnp.asarray(take.astype(np.int32))
    logdet, valid = _factor(jnp.take(jnp.take(h, idx, axis=0), idx, axis=1))
    k = [int(np.asarray(o).sum()) for o in state.on]
    n_theta = sum(k[i] * d * rk[i] for i in range(L))
    n_free = n_theta + sum(k[i] - 1 for i in range(L))
    rest = (
        float(penalty(state))
        + 0.5 * float(logdet)
        - 0.5 * n_free * math.log(2.0 * math.pi)
        - 0.5 * n_theta * math.log(d / (2.0 * math.pi))
        - sum(math.lgamma(k[i]) + math.lgamma(k[i] + 1.0) for i in range(L))
    )
    return nll, rest, bool(valid)
