"""The model (CLAUDE.md §1) and the notation of ALGORITHM.md §1 and §4.0, over lists of paths
(§9): a table of paths, and for each datum the rows of the table it sums over.  Full
enumeration is the case where the table holds every path and every datum lists every row.

Levels are numbered from 0 in the code: level ``l`` here is level ``l + 1`` of the page, its
input state is ``x_l`` and ``x_0`` is the origin.

Working coordinates.  An atom is the ``d × (d+1)`` matrix ``Θ = [b A]`` (§4.0) and acts on an
input state through ``Θ ũ``, ``ũ = (1, x)``.  All linear algebra on a level is done on
``Φ = Θ Q`` and ``f = Qᵀ ũ`` with ``Q`` orthonormal, so ``Θ ũ = Φ f``:

- level 0: ``Q`` is the first column of the identity, because the input state is the origin
  and only ``b`` acts (§4.0);
- other levels: ``Q`` holds the eigenvectors of the Gram matrix of the input states' ``ũ``.
  This is a rotation and changes no quantity of the algorithm.  It is numerical only: in
  float32 it keeps the coordinates the data do not see (§4.0) apart from those they see.
  The components of ``f`` along eigenvectors of eigenvalue zero (to float resolution) are set
  to zero exactly: they are zero in exact arithmetic, and float noise there, divided by a
  small ``t``, otherwise swamps the prior's ``d`` in those coordinates.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


class Paths(NamedTuple):
    """§9: the paths the sums run over.  ``U`` rows in the table, ``S`` entries per datum."""

    lab: Array
    """``(U, L)``: the atom of each level on each path of the table."""
    use: Array
    """``(U,)`` booleans: the row holds a path (the others pad the table)."""
    idx: Array | None
    """``(N, S)``: the rows each datum sums over; an entry that is not in use points at a row
    that is not in use.  ``None``: every datum sums over every row (full enumeration)."""
    reps: tuple[Array, ...]
    """Per level ``(O_l,)``: one row per path with that level left open (``κ'`` of §4.2)."""
    where: tuple[Array, ...]
    """Per level ``(U,)``: for each row, its place in ``reps`` of the level."""
    ridx: tuple[Array | None, ...]
    """Per level ``(N, S)``: the open paths of each datum's list, each once, as places in
    ``reps``; padded with places whose row is not in use.  ``None``: all of them."""
    chains: Array | None = None
    """``(N, W, L)``: each datum's sampled paths, repeats included (``clean.lists``); a chain
    with a negative entry is not in use.  ``None`` under full enumeration."""
    crow: Array | None = None
    """``(N, W)``: the row of each chain."""
    pre: tuple = ()
    """Per level ``(gid (U,), rep (G,))``: the rows grouped by their atoms up to and including
    the level, and one row of each group (``shared``)."""
    suf: tuple = ()
    """Per level the same by the atoms from the level on, where those groups are fewer than
    the ones of ``pre``; else ``None``."""
    cut: tuple = ()
    """For the evidence (``packed``): ``cut[l][k]``, ``l < k``, the rows that hold a path cut
    into pieces of rows through one atom of level ``l`` and one of level ``k`` (``pieces``);
    ``cut[L-1][L-1]`` the same by the atom of the last level.  Empty when not made."""
    side: tuple = ()
    """Fixed sizes only (``room``): per level a boolean, whether the level's sum of blocks
    goes by ``suf`` (true) or by ``pre``.  ``pre`` and ``suf`` then both hold arrays of sizes
    that do not depend on the table; a ``suf`` that the table's groups do not fit in is not
    used."""
    room: Array | None = None
    """Fixed sizes (``Constants.fixed``): the room for the groups of ``suf``, as a scalar.  A
    table built from this one (``lists.with_chains``) is then given sizes that depend on the
    number of data, the width of the lists and the room for atoms only.  ``None``: the sizes
    follow the table."""


class State(NamedTuple):
    """The measures ``μ_l`` (CLAUDE.md §1), in arrays with room for more atoms than are in use,
    and the paths the data are summed over (§9)."""

    theta: tuple[Array, ...]
    """Per level ``(cap, d, d+1)``: the atoms ``[b A]``; zero off the support."""
    w: tuple[Array, ...]
    """Per level ``(cap,)``: the weights; zero off the support."""
    on: tuple[Array, ...]
    """Per level ``(cap,)`` booleans: the support, ``K_l = on.sum()``."""
    paths: Paths


def caps(state: State) -> tuple[int, ...]:
    return tuple(int(w.shape[0]) for w in state.w)


def counts(state: State) -> list[int]:
    return [int(np.asarray(o).sum()) for o in state.on]


def ranks(L: int, d: int) -> tuple[int, ...]:
    """Working coordinates per row of an atom: 1 on level 0 (only ``b`` acts), else ``d + 1``."""
    return (1,) + (d + 1,) * (L - 1)


@functools.lru_cache(maxsize=None)
def grid(cap: tuple[int, ...]) -> np.ndarray:
    """Every path ``κ = (k_1, …, k_L)`` (§1), ``(P, L)``."""
    axes = np.meshgrid(*[np.arange(c) for c in cap], indexing="ij")
    return np.stack(axes, -1).reshape(-1, len(cap))


@functools.lru_cache(maxsize=None)
def onehots(cap: tuple[int, ...]) -> tuple[np.ndarray, ...]:
    """Per level ``(P, cap_l)``: which atom of the level a path uses."""
    lab = grid(cap)
    return tuple(np.eye(c, dtype=np.float32)[lab[:, i]] for i, c in enumerate(cap))


@functools.lru_cache(maxsize=None)
def open_paths(cap: tuple[int, ...], level: int) -> tuple[np.ndarray, np.ndarray]:
    """The paths with one level left open (``κ'`` of §4.2): the indices of one representative
    per ``κ'`` (the path through slot 0 of the level), and for every path the position of its
    representative in that list."""
    lab = grid(cap)
    reps = np.nonzero(lab[:, level] == 0)[0]
    stride = int(np.prod(cap[level + 1 :], dtype=np.int64))
    where = np.full(lab.shape[0], -1)
    where[reps] = np.arange(reps.shape[0])
    return reps, where[np.arange(lab.shape[0]) - lab[:, level] * stride]


def _pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def shared(lab: np.ndarray, used: int, cap: tuple[int, ...], least: int = 1, room: int = 0) -> tuple:
    """The rows of a table grouped by what the factors of a row's ``(d r) × (d r)`` block depend
    on.  On level ``l`` the block of a row is ``X_κ ⊗ f_κ f_κᵀ``: ``f_κ`` is the input state of the
    level, the same for the rows that share their atoms before the level, and ``D_κ`` (inside
    ``X_κ``) is the same for the rows that share their atoms after it.  A sum of blocks over the
    rows of an atom is then a sum over groups of rows, with the other factor summed inside each
    group first: the same sum in another order (``blocks``, ``blocks_after``).

    Returns ``pre`` and ``suf`` as in ``Paths``.  Rows from ``used`` on hold no path and go to a
    group of their own; the group counts are rounded up to powers of two from ``least`` when the
    table has such rows (compiled code is reused), and a group without rows points at row 0.

    ``room > 0`` (fixed sizes): the sizes do not follow the table.  ``pre`` of a level has room
    for every combination of the atoms' slots up to the level, or for every row if that is
    fewer; ``suf`` has the same by the slots from the level on, but at most ``room``.  Where the
    groups by ``suf`` do not fit, ``suf`` holds one empty group and is not used.  A third value
    is returned: per level, whether the level's sum goes by ``suf`` (it fits, and its room is
    not more than that of ``pre``)."""
    lab = np.asarray(lab, np.int64)
    rows, L = lab.shape
    base = np.concatenate([[1], np.cumprod(np.asarray(cap, np.int64))[:-1]])
    term = lab[:used] * base[None, :]
    head = np.cumsum(term, axis=1)  # the atoms up to and including the level
    tail = np.cumsum(term[:, ::-1], axis=1)[:, ::-1]  # the atoms from the level on

    def groups(codes: np.ndarray, room_: int | None = None) -> tuple[int, tuple[Array, Array]]:
        _, first, inv = np.unique(codes, return_index=True, return_inverse=True)
        g = len(first)
        size = room_ if room_ is not None else g if used == rows else max(least, 1 << g.bit_length())
        if room_ is not None and g >= size:  # no room (fixed sizes): one group without rows, not to be used
            return g, (jnp.zeros(rows, jnp.int32), jnp.zeros(size, jnp.int32))
        gid = np.full(rows, g, np.int32)
        gid[:used] = inv
        rep = np.zeros(size, np.int32)
        rep[:g] = first
        return g, (jnp.asarray(gid), jnp.asarray(rep))

    pre, suf, side = [], [], []
    for i in range(L):
        if room:
            wide = min(rows, _pow2(math.prod(cap[: i + 1]) + 1))
            narrow = min(rows, _pow2(math.prod(cap[i:]) + 1), room)
            gp, before = groups(head[:, i], wide)
            ga, after = groups(tail[:, i], narrow)
            assert gp < wide, "a table's groups by the atoms before a level always fit"
            pre.append(before)
            suf.append(after)
            side.append(jnp.asarray(ga < narrow and narrow <= wide))
            continue
        gp, before = groups(head[:, i])
        ga, after = groups(tail[:, i])
        pre.append(before)
        suf.append(after if ga < gp else None)
    return (tuple(pre), tuple(suf), tuple(side)) if room else (tuple(pre), tuple(suf))


def pieces(gid: np.ndarray, live: np.ndarray, size: int = 64, least: int = 256) -> tuple[Array, Array]:
    """The rows that hold a path, sorted by their group ``gid`` and cut into pieces of at most
    ``size`` rows of one group: ``(P, size)`` rows and ``(P, size)`` booleans (an entry that is
    not in use points at row 0).  A sum over the rows of a group of products ``u_κ ⊗ v_κ`` is then
    one matrix product per piece and a sum of the pieces of the group, instead of one outer
    product per row.  ``P`` is a power of two from ``least`` (compiled code is reused)."""
    rows = np.flatnonzero(live)
    order = rows[np.argsort(gid[rows], kind="stable")]
    g = gid[order]
    start = np.flatnonzero(np.concatenate([[True], g[1:] != g[:-1]])) if len(g) else np.zeros(0, np.int64)
    count = np.diff(np.concatenate([start, [len(g)]]))
    per = -(-count // size)
    pos = np.arange(len(g)) - np.repeat(start, count)
    pid = np.repeat(np.concatenate([[0], np.cumsum(per)[:-1]]), count) + pos // size if len(g) else pos
    total = int(per.sum())
    p = max(least, 1 << max(0, total - 1).bit_length())
    piece = np.zeros((p, size), np.int32)
    mask = np.zeros((p, size), bool)
    piece[pid, pos % size] = order
    mask[pid, pos % size] = True
    return jnp.asarray(piece), jnp.asarray(mask)


def blocks(group: tuple[Array, Array], at: Array, cap: int, f: Array, x: Array) -> Array:
    """``Σ_{κ ∋ (l,k)} (X_κ)_{jJ} f_{κ,b} f_{κ,c}`` per atom ``k`` of a level, ``(cap, d, r, d, r)``,
    for ``X_κ`` ``(U, d, d)`` of any kind: ``X`` is summed over the rows that share ``f`` first
    (``group``: the level's entry of ``Paths.pre``).  ``at``: the atom of the level per row."""
    gid, rep = group
    xs = jax.ops.segment_sum(x, gid, rep.shape[0])
    return by_group(at[rep], cap, lambda x_, f_: jnp.einsum("pjJ,pb,pc->pjbJc", x_, f_, f_), (xs, f[rep]))


def blocks_after(group: tuple[Array, Array], at: Array, cap: int, n: Array, f: Array, g: Array) -> Array:
    """The same sum for ``X_κ = N_κ G_κ`` with ``G_κ`` ``(U, d, d)`` depending on the row through
    its atoms after the level only: ``N_κ f_κ f_κᵀ`` is summed over the rows that share ``G``
    first (``group``: the level's entry of ``Paths.suf``)."""
    gid, rep = group
    ms = jax.ops.segment_sum((n[:, None] * f)[:, :, None] * f[:, None, :], gid, rep.shape[0])
    return by_group(at[rep], cap, lambda g_, m_: jnp.einsum("pjJ,pbc->pjbJc", g_, m_), (g[rep], ms))


@functools.lru_cache(maxsize=None)
def every_path(cap: tuple[int, ...]) -> Paths:
    """Full enumeration (§9): the table is every path through the arrays, off-support slots
    included (their paths have weight zero), and every datum lists every row."""
    lab = grid(cap)
    opened = [open_paths(cap, i) for i in range(len(cap))]
    return Paths(
        jnp.asarray(lab, jnp.int32), jnp.ones(lab.shape[0], dtype=bool), None,
        tuple(jnp.asarray(o[0], jnp.int32) for o in opened), tuple(jnp.asarray(o[1], jnp.int32) for o in opened),
        (None,) * len(cap), None, None, *shared(lab, lab.shape[0], cap),
    )  # fmt: skip


def onehot(state: State, level: int, dtype: object) -> Array:
    """``(U, cap_l)``: which atom of the level each row of the table uses."""
    return (state.paths.lab[:, level, None] == jnp.arange(state.w[level].shape[0])[None, :]).astype(dtype)


def spread(tab: Array, idx: Array | None) -> Array:
    """A quantity per row of a table, ``(U, …)``, at each datum's entries, ``(N, S, …)``."""
    return tab[None] if idx is None else tab[idx]


def path_moments(r: Array, res: Array, paths: Paths) -> tuple[Array, Array]:
    """``N_κ = Σ_n r_{n,κ}`` and ``Σ_n r_{n,κ} (y_n − e_κ)`` per row of the table."""
    if paths.idx is None:
        return jnp.sum(r, axis=0), jnp.einsum("np,npi->pi", r, res)
    flat, rows = paths.idx.reshape(-1), paths.lab.shape[0]
    n = jax.ops.segment_sum(r.reshape(-1), flat, rows)
    return n, jax.ops.segment_sum((r[..., None] * res).reshape(-1, res.shape[-1]), flat, rows)


def path_second(r: Array, res: Array, paths: Paths) -> Array:
    """``N_κ Σ_κ = Σ_n r_{n,κ} (y_n − e_κ)(y_n − e_κ)ᵀ`` per row of the table (§4.1)."""
    rw = res * jnp.sqrt(r)[..., None]
    if paths.idx is None:
        return jnp.einsum("npi,npj->pij", rw, rw)
    flat, rows, d = paths.idx.reshape(-1), paths.lab.shape[0], res.shape[-1]
    rw = rw.reshape(-1, d)
    return jnp.stack([jax.ops.segment_sum(rw[:, i : i + 1] * rw, flat, rows) for i in range(d)], axis=1)


def datum_atom(v: Array, state: State, level: int) -> Array:
    """``Σ`` of a quantity per entry, ``(N, S, …)``, over each datum's entries through each
    atom of a level: ``(N, cap_l, …)``."""
    cap = state.w[level].shape[0]
    if state.paths.idx is None:
        return jnp.einsum("np...,pk->nk...", v, onehot(state, level, v.dtype))
    n = v.shape[0]
    seg = jnp.arange(n)[:, None] * cap + state.paths.lab[state.paths.idx, level]
    out = jax.ops.segment_sum(v.reshape((-1,) + v.shape[2:]), seg.reshape(-1), n * cap)
    return out.reshape((n, cap) + v.shape[2:])


def by_group(gid: Array, groups: int, fn, args: tuple[Array, ...], chunk: int = 64) -> Array:
    """``Σ`` over the rows of the path table of ``fn(row quantities)``, each row into its group
    ``gid``: ``(groups, …)``.  The rows are taken a chunk at a time, because one row's term is a
    full ``(d r) × (d r)`` block and the table can hold very many rows (§9)."""
    rows = gid.shape[0]
    c = math.gcd(rows, chunk)
    shaped = tuple(a.reshape((rows // c, c) + a.shape[1:]) for a in (gid, *args))
    out = jax.eval_shape(fn, *[a[0] for a in shaped[1:]])

    def body(acc, xs):
        return acc + jax.ops.segment_sum(fn(*xs[1:]), xs[0], groups), None

    acc, _ = jax.lax.scan(body, jnp.zeros((groups,) + out.shape[1:], out.dtype), shaped)
    return acc


class Geometry(NamedTuple):
    """What §4.0 needs, per path of the table: endpoints and how one atom moves them."""

    e: Array
    """``(P, d)`` endpoints ``e_κ``."""
    f: tuple[Array, ...]
    """Per level ``(P, r_l)``: ``Qᵀ ũ_κ``, the input state of the level in working coordinates."""
    D: tuple[Array, ...]
    """Per level ``(P, d, d)``: ``D_κ = Π_{j>l} (I + s_j A_j)``."""
    M: tuple[Array, ...]
    """Per level ``(P, d, d)``: ``I + s_l A_l`` of the path's atom."""
    Q: tuple[Array, ...]
    """Per level ``(d+1, r_l)``."""
    logpi: Array
    """``(P,)``: ``log π_κ``, ``−inf`` off the support."""
    live: Array
    """``(P,)``: the path lies in the support."""
    x: tuple[Array, ...]
    """Per level ``(P, d)``: the input state of the level."""
    seen: tuple[Array, ...] = ()
    """Per level ``(r_l,)`` booleans: the working coordinates the input states span."""


def log0(w: Array) -> Array:
    return jnp.where(w > 0, jnp.log(jnp.where(w > 0, w, 1.0)), -jnp.inf)


def geometry(state: State, scales: Array, known: Geometry | None = None, fresh: int | None = None) -> Geometry:
    """``known``: a geometry of a state with the same atoms below some level; its working
    coordinates ``Q`` are kept for every level but ``fresh``, whose are computed anew.  ``Q`` of a
    level depends on the atoms of the levels before it only, so a caller that changes one level
    at a time asks for the next level's alone (``descent.positions``): the same values with one
    eigen-decomposition in place of one per level.  The working coordinates of a level whose
    ``Q`` is out of date are not to be read."""
    cap = caps(state)
    L = len(cap)
    lab = state.paths.lab
    d = state.theta[0].shape[1]
    dtype = state.theta[0].dtype
    eye = jnp.eye(d, dtype=dtype)
    live = state.paths.use
    logpi = jnp.where(live, 0.0, -jnp.inf).astype(dtype)
    for i in range(L):
        live = live & state.on[i][lab[:, i]]
        logpi = logpi + log0(jnp.where(state.on[i], state.w[i], 0.0))[lab[:, i]]
    x = jnp.zeros((lab.shape[0], d), dtype=dtype)  # x_0 is the origin (CLAUDE.md §1)
    fs, Ms, Qs, xs, sees = [], [], [], [], []
    for i in range(L):
        xs.append(x)
        th = state.theta[i][lab[:, i]]
        b, a = th[..., 0], th[..., 1:]
        u = jnp.concatenate([jnp.ones((lab.shape[0], 1), dtype=dtype), x], axis=1)
        if i == 0:
            q = jnp.eye(d + 1, 1, dtype=dtype)
            seen = jnp.ones((1,), dtype=bool)
        elif known is not None and i != fresh:
            q, seen = known.Q[i], known.seen[i]
        else:
            gram = jnp.einsum("p,pb,pc->bc", live.astype(dtype), u, u)
            lam, q = jnp.linalg.eigh(gram)
            # the coordinates the data do not see (§4.0): exactly zero, not float noise
            seen = lam > lam[-1] * (d + 1) * 8 * jnp.finfo(dtype).eps
        f = (u @ q) * seen[None, :]
        Qs.append(q)
        sees.append(seen)
        fs.append(f)
        Ms.append(eye + scales[i] * a)
        x = x + scales[i] * (b + jnp.einsum("pij,pj->pi", a, x))  # CLAUDE.md §1
    Ds = [None] * L
    Ds[L - 1] = jnp.broadcast_to(eye, (lab.shape[0], d, d))
    for i in range(L - 2, -1, -1):
        Ds[i] = Ds[i + 1] @ Ms[i + 1]
    return Geometry(x, tuple(fs), tuple(Ds), tuple(Ms), tuple(Qs), logpi, live, tuple(xs), tuple(sees))


def responsibilities(geo: Geometry, y: Array, t: Array, idx: Array | None) -> tuple[Array, Array, Array]:
    """``−log p_t(y_n)`` without the constant ``(d/2) log 2πt``, the responsibilities
    ``r_{n,κ}`` (§1) and the residuals ``y_n − e_κ``, over each datum's entries ``(N, S)``.
    With a list shorter than every path, ``p_t`` is the sum over the list: a lower bound (§9)."""
    res = y[:, None, :] - spread(geo.e, idx)
    logj = spread(geo.logpi, idx) - jnp.sum(res * res, axis=-1) / (2.0 * t)
    nll = -jax.nn.logsumexp(logj, axis=1)
    r = jnp.exp(logj + nll[:, None])
    return nll, r, res


def penalty(state: State) -> Array:
    """The quadratic term of ``F_t`` (§2): ``(d/2) Σ ‖Θ‖²``."""
    d = state.theta[0].shape[1]
    return 0.5 * d * sum(jnp.sum(th * th) for th in state.theta)


def initial(L: int, d: int, cap: int, dtype: object = np.float32) -> State:
    """One atom per level (§7.1), at the mode of the prior."""
    theta = tuple(jnp.zeros((cap, d, d + 1), dtype=dtype) for _ in range(L))
    w = tuple(jnp.zeros((cap,), dtype=dtype).at[0].set(1.0) for _ in range(L))
    on = tuple(jnp.zeros((cap,), dtype=bool).at[0].set(True) for _ in range(L))
    return State(theta, w, on, every_path((cap,) * L))


def from_atoms(thetas: list[np.ndarray], weights: list[np.ndarray], cap: int) -> State:
    """A state from given atoms ``(K_l, d, d+1)`` and weights ``(K_l,)``."""
    d = thetas[0].shape[1]
    dtype = thetas[0].dtype
    theta, w, on = [], [], []
    for th, wt in zip(thetas, weights, strict=True):
        k = th.shape[0]
        theta.append(jnp.zeros((cap, d, d + 1), dtype=dtype).at[:k].set(th))
        w.append(jnp.zeros((cap,), dtype=dtype).at[:k].set(wt / wt.sum()))
        on.append(jnp.zeros((cap,), dtype=bool).at[:k].set(True))
    return State(tuple(theta), tuple(w), tuple(on), every_path((cap,) * len(thetas)))


def packed(state: State, room: int = 4, least: int = 256) -> State:
    """The same measures with each level's atoms in use moved to the front of arrays cut to
    their number, rounded up to a multiple of ``room``.  For the evidence: the Hessian is then
    built and factored on the coordinates in use, not on the room the arrays hold for more atoms
    (the value does not depend on the order of the atoms).  The lists of §9 are kept, with their
    rows pointing at the atoms' new places.  ``least``: the least number of pieces the rows are
    cut into (``pieces``); with ``room`` no less than the atoms a level can hold and ``least``
    above what the table needs, the arrays have the same sizes whatever the support."""
    cap, theta, w, on, place = [], [], [], [], []
    for th, wt, o in zip(state.theta, state.w, state.on, strict=True):
        o = np.asarray(o)
        used = np.flatnonzero(o)
        c = max(room, -(-len(used) // room) * room)
        order = np.concatenate([used, np.flatnonzero(~o)])[:c]
        more = c - len(order)  # the arrays held less room than this
        cap.append(c)
        theta.append(jnp.pad(jnp.asarray(th)[order], ((0, more), (0, 0), (0, 0))))
        w.append(jnp.pad(jnp.asarray(wt)[order], (0, more)))
        on.append(jnp.asarray(np.pad(o[order], (0, more))))
        to = np.zeros(o.shape[0], np.int32)
        to[used] = np.arange(len(used))
        place.append(to)
    L = len(cap)
    if state.paths.idx is None:
        paths = every_path(tuple(cap))
        lab = np.asarray(paths.lab)
        live = np.ones(lab.shape[0], bool)
        for i, o in enumerate(on):
            live = live & np.asarray(o)[lab[:, i]]
    else:
        lab = np.asarray(state.paths.lab)
        live = np.asarray(state.paths.use)
        for i, o in enumerate(state.on):
            live = live & np.asarray(o)[lab[:, i]]  # a row through an atom not in use holds no path
        lab = np.stack([place[i][lab[:, i]] for i in range(L)], axis=1)
        paths = state.paths._replace(lab=jnp.asarray(lab, jnp.int32), use=jnp.asarray(live))
    wide = lab.astype(np.int64)
    cut = [[None] * L for _ in range(L)]
    for i in range(L):
        for k in range(i + 1, L):
            cut[i][k] = pieces(wide[:, i] * cap[k] + wide[:, k], live, least=least)
    cut[L - 1][L - 1] = pieces(wide[:, L - 1], live, least=least)
    paths = paths._replace(cut=tuple(tuple(row) for row in cut))
    return State(tuple(theta), tuple(w), tuple(on), paths)


def grow(state: State, level: int) -> State:
    """The same state with twice the room on one level.  Under full enumeration the table grows
    with it; a list of paths (§9) is not touched."""
    pad = [c if i == level else 0 for i, c in enumerate(caps(state))]
    theta = tuple(jnp.pad(th, ((0, p), (0, 0), (0, 0))) for th, p in zip(state.theta, pad, strict=True))
    w = tuple(jnp.pad(w, (0, p)) for w, p in zip(state.w, pad, strict=True))
    on = tuple(jnp.pad(o, (0, p)) for o, p in zip(state.on, pad, strict=True))
    paths = state.paths if state.paths.idx is not None else every_path(tuple(int(v.shape[0]) for v in w))
    return State(theta, w, on, paths)
