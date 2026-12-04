"""Lists of paths (ALGORITHM.md §9), kept by posterior sampling.

Each datum carries up to ``S`` distinct sampled paths (its chains).  The sums of the algorithm
run over them, each with its exact weight ``π_κ k_t(y_n − e_κ)``, so ``p_t(y_n)`` is bounded
from below and nothing is an importance-sampling average.  The chains are redrawn one level at
a time (§9: "improved by changing one level's atom at a time"): the candidates are the listed
paths with every atom of the level in turn, and ``S`` of them are drawn without replacement in
proportion to their weights (the user's decision of 2026-11-30 to draw from the posterior
rather than keep the most responsible paths).  Drawing without replacement lists every
candidate when there are at most ``S``: drawing with replacement left paths out at hot ``t``
and the fit cycled.  A list is frozen during a descent and shared by the two sides of an
acceptance test (§9).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .model import Paths, State, geometry, log0, shared


def _pow2(n: int, least: int = 1) -> int:
    return max(least, 1 << max(0, int(n) - 1).bit_length())


def _once(codes: np.ndarray, pad: int) -> np.ndarray:
    """Each row's values, each kept once; repeats (and ``pad``) are replaced by ``pad``."""
    order = np.argsort(codes, axis=1, kind="stable")
    srt = np.take_along_axis(codes, order, axis=1)
    rep = np.concatenate([np.zeros((codes.shape[0], 1), bool), srt[:, 1:] == srt[:, :-1]], axis=1)
    out = np.empty_like(codes)
    np.put_along_axis(out, order, np.where(rep, pad, srt), axis=1)
    return out


def build(chains: np.ndarray, cap: tuple[int, ...], least: int = 1024, room: int = 0) -> Paths:
    """The table and lists of §9 from each datum's chains ``(N, W, L)`` (a chain with a
    negative entry is not in use).  Sizes are rounded up to powers of two so that compiled
    code is reused.  ``room > 0`` (``Paths.room``): the sizes do not follow the table; it has
    room for ``N W`` rows, as many as the chains can hold, and its groups as ``shared`` says."""
    chains = np.asarray(chains)
    n, s, L = chains.shape
    base = np.concatenate([[1], np.cumprod(np.asarray(cap, np.int64))[:-1]])
    valid = (chains >= 0).all(-1)
    codes = np.where(valid, (np.where(valid[..., None], chains, 0).astype(np.int64) * base).sum(-1), -1)
    table = np.unique(codes[valid])
    u = len(table)
    rows = _pow2(n * s + 1, least) if room else _pow2(u + 1, least)
    lab = np.zeros((rows, L), np.int32)
    lab[:u] = (table[:, None] // base[None, :]) % np.asarray(cap, np.int64)[None, :]
    use = np.arange(rows) < u
    crow = np.where(valid, np.searchsorted(table, np.where(valid, codes, table[0])), u).astype(np.int32)
    idx = _once(crow, u)
    width = _pow2(s)  # the lists are as wide as the chains: one compiled shape per width
    idx = np.pad(np.sort(idx, axis=1), ((0, 0), (0, width - s)), constant_values=u)
    reps, where, ridx = [], [], []
    for lv in range(L):
        opened = table - lab[:u, lv].astype(np.int64) * base[lv]
        ocodes, first, inv = np.unique(opened, return_index=True, return_inverse=True)
        o = len(ocodes)
        rp = np.full(rows if room else _pow2(o + 1, least), u, np.int32)
        rp[:o] = first
        wh = np.full(rows, o, np.int32)
        wh[:u] = inv
        reps.append(jnp.asarray(rp))
        where.append(jnp.asarray(wh))
        ridx.append(jnp.asarray(_once(wh[idx], o)))
    groups = shared(lab, u, cap, least, room)
    paths = Paths(jnp.asarray(lab), jnp.asarray(use), jnp.asarray(idx.astype(np.int32)), tuple(reps), tuple(where),
                  tuple(ridx), jnp.asarray(chains.astype(np.int32)), jnp.asarray(crow), groups[0], groups[1])  # fmt: skip
    return paths._replace(side=groups[2], room=jnp.asarray(room, jnp.int32)) if room else paths


def with_chains(state: State, chains: np.ndarray, room: int | None = None) -> State:
    """The state on the lists of these chains.  ``room``: as in ``build``; if not given, that of
    the lists the state has (a table built from one of fixed sizes has fixed sizes)."""
    if room is None:
        room = int(state.paths.room) if state.paths is not None and state.paths.room is not None else 0
    return state._replace(paths=build(chains, tuple(int(w.shape[0]) for w in state.w), room=room))


@functools.partial(jax.jit, static_argnames=("level",))
def conditional(state: State, y: Array, scales: Array, t: Array, crow: Array, *, level: int) -> Array:
    """For every chain, the log weight of its path with each atom of the level in place of its
    own: ``(N, S, cap_l)``, ``−inf`` for an atom off the support."""
    lab = state.paths.lab
    L = len(state.w)
    geo = geometry(state, scales)
    th = state.theta[level]
    x = geo.x[level]
    x = x[:, None, :] + scales[level] * (th[None, :, :, 0] + jnp.einsum("kij,pj->pki", th[:, :, 1:], x))
    logpi = jnp.where(state.paths.use, 0.0, -jnp.inf).astype(x.dtype)
    for j in range(L):
        if j == level:
            continue
        logpi = logpi + log0(jnp.where(state.on[j], state.w[j], 0.0))[lab[:, j]]
        if j > level:
            tj = state.theta[j][lab[:, j]]
            x = x + scales[j] * (tj[:, None, :, 0] + jnp.einsum("pij,pkj->pki", tj[:, :, 1:], x))
    gap = y[:, None, None, :] - x[crow]
    own = log0(jnp.where(state.on[level], state.w[level], 0.0))
    return logpi[crow][..., None] + own[None, None, :] - jnp.sum(gap * gap, axis=-1) / (2.0 * t)


def _first(codes: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per row, which entries are the first with their value (among the valid ones)."""
    codes = np.where(valid, codes, -1)
    order = np.argsort(codes, axis=1, kind="stable")
    srt = np.take_along_axis(codes, order, axis=1)
    lead = np.concatenate([np.ones((codes.shape[0], 1), bool), srt[:, 1:] != srt[:, :-1]], axis=1)
    out = np.empty_like(lead)
    np.put_along_axis(out, order, lead, axis=1)
    return out & valid


@functools.partial(jax.jit, static_argnames=("size", "replace", "heaviest"))
def _draw(logits: Array, key: Array, size: int, replace: bool = False, heaviest: bool = False) -> tuple[Array, Array]:
    """``size`` candidates per row in proportion to ``exp(logits)``: a value that is finite
    where the draw is of a candidate, and the candidate's place.  Without replacement: the
    largest of the logits with independent Gumbel noise added.  With replacement
    (``replace``): ``size`` independent draws, which may repeat.  ``heaviest``: no draw, the
    ``size`` candidates of largest weight."""
    if heaviest:
        return jax.lax.top_k(logits, size)
    if replace:
        # by the cumulative weights of each row, so that the memory is rows x (candidates + size)
        # and not rows x candidates x size
        top = jnp.max(logits, axis=1, keepdims=True)
        some = jnp.isfinite(top)
        cdf = jnp.cumsum(jnp.where(some, jnp.exp(logits - jnp.where(some, top, 0.0)), 0.0), axis=1)
        u = jax.random.uniform(key, (logits.shape[0], size), logits.dtype) * cdf[:, -1:]
        pos = jax.vmap(lambda c, v: jnp.searchsorted(c, v, side="right"))(cdf, u)
        pos = jnp.clip(pos, 0, logits.shape[1] - 1)
        return jnp.take_along_axis(logits, pos, axis=1), pos
    noisy = logits + jax.random.gumbel(key, logits.shape, logits.dtype)
    return jax.lax.top_k(noisy, size)


def resample(state: State, y: Array, scales: Array, t: Array, key: Array, size: int,
             levels: tuple[int, ...] | None = None, alternatives=None, replace: bool = False,
             heaviest: bool = False) -> State:  # fmt: skip
    """One sweep: for each level in turn, each datum's list becomes ``size`` paths drawn
    without replacement among its listed paths with every atom of the level in place of their
    own.  Returns the state with its lists rebuilt.  ``alternatives``: the rule's ``conditional``
    (the affine one if not given).  ``replace``: ``size`` draws with replacement instead; the
    repeats are one entry of the list (``build``), so a list then holds at most ``size`` paths
    and usually fewer.  ``heaviest``: no draw; the ``size`` heaviest of the candidates.  The
    candidates include the listed paths themselves, so a list of at most ``size`` paths then
    never loses listed mass ``Σ_κ π_κ k_t(y_n − e_κ)`` at the state it is updated at."""
    alternatives = alternatives or conditional
    cap = tuple(int(w.shape[0]) for w in state.w)
    base = np.concatenate([[1], np.cumprod(np.asarray(cap, np.int64))[:-1]])
    chains = np.array(state.paths.chains)
    rows = np.arange(chains.shape[0])[:, None]
    for lv in range(chains.shape[2]) if levels is None else levels:
        key, sub = jax.random.split(key)
        valid = (chains >= 0).all(-1)
        opened = (np.where(valid[..., None], chains, 0).astype(np.int64) * base).sum(-1) - chains[..., lv] * base[lv]
        logits = alternatives(state, y, scales, t, state.paths.crow, level=lv)
        logits = jnp.where(jnp.asarray(_first(opened, valid))[..., None], logits, -jnp.inf)
        width = chains.shape[1] * cap[lv]
        take = size if replace and not heaviest else min(size, width)
        vals, pos = _draw(logits.reshape(chains.shape[0], width), sub, take, replace, heaviest)
        vals, pos = np.asarray(vals), np.asarray(pos)
        new = chains[rows, pos // cap[lv]]
        new[..., lv] = pos % cap[lv]
        chains = np.where(np.isfinite(vals)[..., None], new, -1)
        state = with_chains(state, chains)
    return state


def twinned(state: State, level: int, source: int | None, slot: int) -> State:
    """§9: "when an atom is split, every listed path through it becomes two".  Every chain
    through ``source`` on the level (every chain, for ``None``: a new atom that no path uses
    yet) gets a copy through ``slot``."""
    chains = np.asarray(state.paths.chains)
    twin = chains.copy()
    through = (chains >= 0).all(-1) if source is None else chains[..., level] == source
    twin[..., level] = np.where(through, slot, -1)
    return with_chains(state, np.concatenate([chains, twin], axis=1))


def moved(state: State, level: int, source: int, target: int) -> State:
    """Every chain through ``source`` on the level now goes through ``target`` (a merge, §5)."""
    chains = np.array(state.paths.chains)
    chains[..., level] = np.where(chains[..., level] == source, target, chains[..., level])
    return with_chains(state, chains)


def _respond(state: State, y: Array, scales: Array, t: Array, idx: Array | None):
    """``−log p_t(y_n)``, the responsibilities and the residuals of the affine rule."""
    from .model import responsibilities

    return responsibilities(geometry(state, scales), y, t, idx)


def start(state: State, y: Array, scales: Array, t: Array, key: Array, size: int, respond=None,
          replace: bool = False, heaviest: bool = False) -> np.ndarray:  # fmt: skip
    """Chains for a state held under full enumeration: up to ``size`` paths per datum, drawn
    without replacement in proportion to the responsibilities (with replacement if ``replace``).
    ``respond``: the rule's responsibilities (the affine ones if not given)."""
    _, r, _ = (respond or _respond)(state, y, scales, t, None)
    take = size if replace and not heaviest else min(size, r.shape[1])
    vals, rows = _draw(log0(r), key, take, replace, heaviest)
    return np.where(np.isfinite(np.asarray(vals))[..., None], np.asarray(state.paths.lab)[np.asarray(rows)], -1)


def fresh(state: State, y: Array, scales: Array, t: Array, key: Array, size: int, tol: float, most: int = 20,
          respond=None, alternatives=None, replace: bool = False, heaviest: bool = False, room: int = 0) -> State:  # fmt: skip
    """Lists for a state that has none and too many paths to enumerate (a fit taken up again
    from its stored atoms; ``state.paths`` is not read).  Each datum starts from one path, and
    the lists are redrawn one level at a time (``resample``) until a sweep raises
    ``Σ_n log p_t(y_n)`` over the lists by no more than ``tol``.  ``respond``, ``alternatives``:
    the rule's functions, as in ``start`` and ``resample``.  ``room``: as in ``build``."""
    n, L = int(y.shape[0]), len(state.w)
    chains = np.full((n, size, L), -1, np.int64)
    chains[:, 0, :] = [int(np.flatnonzero(np.asarray(o))[0]) for o in state.on]
    state = with_chains(state, chains, room=room)
    last = np.inf
    for _ in range(most):
        key, sub = jax.random.split(key)
        state = resample(state, y, scales, t, sub, size, alternatives=alternatives, replace=replace, heaviest=heaviest)
        now = float(jnp.sum((respond or _respond)(state, y, scales, t, state.paths.idx)[0]))
        if last - now <= tol:
            break
        last = now
    return state


def every(state: State, n: int) -> np.ndarray:
    """Chains that list every path of the support for every datum (for checks: §9, "full
    enumeration is the case where the list is every path")."""
    ons = [np.flatnonzero(np.asarray(o)) for o in state.on]
    grid = np.stack(np.meshgrid(*ons, indexing="ij"), -1).reshape(-1, len(ons))
    return np.broadcast_to(grid[None], (n,) + grid.shape).copy()
