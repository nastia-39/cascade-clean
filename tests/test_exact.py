"""Checks of the formulas against an independent, slow statement of the model, in double
precision (CLAUDE.md §5: exact first).  Run: python -m pytest tests -q"""

import itertools
import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from clean.descent import descend, moments  # noqa: E402
from clean.evidence import laplace, reduced  # noqa: E402
from clean.model import from_atoms, penalty  # noqa: E402


def scene(L, d, ks, n, seed, t=0.05):
    rng = np.random.default_rng(seed)
    thetas = [rng.normal(size=(k, d, d + 1)) / math.sqrt(d) for k in ks]
    thetas[0][:, :, 1:] = 0.0  # the A of a level-0 atom is held at zero by the prior
    weights = [rng.uniform(0.5, 1.5, size=k) for k in ks]
    weights = [w / w.sum() for w in weights]
    scales = np.array([0.6**i for i in range(L)])
    y = np.zeros((n, d))
    for i in range(n):
        x = np.zeros(d)
        for lv in range(L):
            th = thetas[lv][rng.choice(ks[lv], p=weights[lv])]
            x = x + scales[lv] * (th[:, 0] + th[:, 1:] @ x)
        y[i] = x + math.sqrt(t) * rng.normal(size=d)
    return thetas, weights, scales, y


def ref_objective(thetas, weights, scales, y, t):
    """F_t (ALGORITHM.md §2) by a loop over paths, straight from CLAUDE.md §1."""
    d = y.shape[1]
    terms = []
    for path in itertools.product(*[range(th.shape[0]) for th in thetas]):
        x = jnp.zeros(d)
        logpi = 0.0
        for lv, k in enumerate(path):
            th = thetas[lv][k]
            x = x + scales[lv] * (th[:, 0] + th[:, 1:] @ x)
            logpi = logpi + jnp.log(weights[lv][k])
        terms.append(logpi - jnp.sum((y - x) ** 2, axis=1) / (2 * t))
    nll = -jnp.sum(jax.nn.logsumexp(jnp.stack(terms, 1), axis=1))
    return nll + 0.5 * d * sum(jnp.sum(th**2) for th in thetas)


def pack(thetas, weights):
    """Level-0 atoms by ``b`` alone, the others in full, and the K − 1 free weights."""
    parts = [thetas[0][:, :, 0].ravel()] + [th.ravel() for th in thetas[1:]]
    parts += [w[:-1] for w in weights]
    return jnp.concatenate([jnp.asarray(p) for p in parts])


def unpack(v, ks, d):
    thetas, weights, at = [], [], 0
    b = v[at : at + ks[0] * d].reshape(ks[0], d, 1)
    thetas.append(jnp.concatenate([b, jnp.zeros((ks[0], d, d))], axis=2))
    at += ks[0] * d
    for k in ks[1:]:
        thetas.append(v[at : at + k * d * (d + 1)].reshape(k, d, d + 1))
        at += k * d * (d + 1)
    for k in ks:
        free = v[at : at + k - 1]
        weights.append(jnp.concatenate([free, 1.0 - jnp.sum(free, keepdims=True)]))
        at += k - 1
    return thetas, weights


@pytest.mark.parametrize("L,ks", [(2, (3, 2)), (3, (2, 3, 2)), (2, (1, 1))])
def test_laplace_matches_autodiff(L, ks):
    d, n, t = 3, 60, 0.05
    thetas, weights, scales, y = scene(L, d, ks, n, seed=1, t=t)
    v = pack(thetas, weights)
    f = lambda u: ref_objective(*unpack(u, ks, d), scales, jnp.asarray(y), t)  # noqa: E731
    h = np.asarray(jax.hessian(f)(v))
    eig_ref = np.linalg.eigvalsh(h)
    n_theta = ks[0] * d + sum(k * d * (d + 1) for k in ks[1:])
    n_free = n_theta + sum(k - 1 for k in ks)
    pen = 0.5 * d * sum(float(np.sum(th**2)) for th in thetas)
    state = from_atoms(thetas, weights, cap=4)
    args = (state, jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t))
    nll, mine, active = reduced(*args)
    assert float(jnp.sum(nll)) + pen == pytest.approx(float(f(v)), rel=1e-10)
    active = np.asarray(active)
    assert int(active.sum()) == n_free
    # the working coordinates are a rotation of the reference's: the spectra agree
    eig = np.linalg.eigvalsh(np.asarray(mine)[np.ix_(active, active)])
    np.testing.assert_allclose(eig, eig_ref, rtol=1e-8, atol=1e-8 * np.abs(eig_ref).max())
    nll, rest, valid = laplace(*args)
    assert bool(valid) == bool(eig_ref.min() > 0)
    if eig_ref.min() > 0:
        rest_ref = (
            pen
            + 0.5 * float(np.sum(np.log(eig_ref)))
            - 0.5 * n_free * math.log(2 * math.pi)
            - 0.5 * n_theta * math.log(d / (2 * math.pi))
            - sum(math.lgamma(k) + math.lgamma(k + 1) for k in ks)
        )
        assert float(rest) == pytest.approx(rest_ref, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("L,ks", [(2, (3, 2)), (3, (2, 2, 2))])
def test_descent_is_monotone_and_stationary(L, ks):
    d, n, t = 3, 200, 0.05
    thetas, weights, scales, y = scene(L, d, ks, n, seed=2, t=t)
    rng = np.random.default_rng(5)
    start = [th + 0.2 * rng.normal(size=th.shape) for th in thetas]
    start[0][:, :, 1:] = 0.0
    state = from_atoms(start, weights, cap=4)
    y, scales, tt = jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t)
    prev = math.inf
    for _ in range(30):  # one step at a time: F_t never rises
        state, mom, _, _ = descend(state, y, scales, tt, jnp.asarray(-jnp.inf), jnp.asarray(1))
        f = float(jnp.sum(moments(state, y, scales, tt).nll) + penalty(state))
        assert f <= prev + 1e-9
        prev = f
    state, mom, steps, drop = descend(state, y, scales, tt, jnp.asarray(1e-13), jnp.asarray(20000))
    th = [np.asarray(a)[: ks[i]] for i, a in enumerate(state.theta)]
    w = [np.asarray(a)[: ks[i]] for i, a in enumerate(state.w)]
    assert np.all(np.asarray(state.theta[0])[:, :, 1:] == 0.0)
    v = pack(th, w)
    grad = np.asarray(jax.grad(lambda u: ref_objective(*unpack(u, ks, d), scales, y, t))(v))
    assert np.max(np.abs(grad)) < 1e-3 * n
    # and the Laplace determinant exists at the fixed point
    assert bool(laplace(state, y, scales, tt)[2])


@pytest.mark.parametrize("L,ks", [(2, (3, 2)), (3, (2, 3, 2))])
def test_split_gain_is_the_change_of_f(L, ks):
    """§4.4: ``ΔF_t^split`` equals ``F_t`` of the state with the atom replaced by its two halves
    minus ``F_t`` of the state, for every candidate of every level."""
    from clean import moves
    from clean.model import geometry, responsibilities

    d, n, t = 3, 300, 0.01
    thetas, weights, scales, y = scene(L, d, ks, n, seed=4, t=4 * t)  # data wider than t: splits exist
    state = from_atoms(thetas, weights, cap=4)
    y, scales, tt = jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t)

    def f_of(st):
        return float(jnp.sum(responsibilities(geometry(st, scales), y, tt, st.paths.idx)[0]) + penalty(st))

    base, seen = f_of(state), 0
    for lv, sp in enumerate(moves.splits(state, y, scales, tt)):
        gain = np.asarray(sp.gain)
        for k in np.flatnonzero(np.isfinite(gain)):
            new = moves.with_split(state, lv, int(k), moves.free_slot(state, lv), np.asarray(sp.v[k]), float(sp.a[k]))
            assert gain[k] == pytest.approx(f_of(new) - base, rel=1e-9, abs=1e-8)
            seen += 1
    assert seen >= 2


@pytest.mark.parametrize("L,ks", [(2, (3, 2)), (3, (2, 3, 2))])
def test_listing_every_path_is_full_enumeration(L, ks):
    """§9: with every path of the support in every datum's list, the list code gives what full
    enumeration gives — descent, evidence, split candidates, ghosts, separations."""
    from clean import lists, moves

    d, n, t = 3, 120, 0.02
    thetas, weights, scales, y = scene(L, d, ks, n, seed=6, t=3 * t)
    dense = from_atoms(thetas, weights, cap=4)
    listed = lists.with_chains(dense, lists.every(dense, n))
    assert listed.paths.idx is not None
    y, scales, tt = jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t)
    close = lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-8, atol=1e-8)  # noqa: E731
    a, _, _, _ = descend(dense, y, scales, tt, jnp.asarray(-jnp.inf), jnp.asarray(3))
    b, _, _, _ = descend(listed, y, scales, tt, jnp.asarray(-jnp.inf), jnp.asarray(3))
    for u, v in zip(a.theta + a.w, b.theta + b.w, strict=True):
        close(u, v)
    na, ra, va = laplace(a, y, scales, tt)
    nb, rb, vb = laplace(b, y, scales, tt)
    close(na, nb)
    close(ra, rb)
    assert bool(va) == bool(vb)
    for sa, sb in zip(moves.splits(a, y, scales, tt), moves.splits(b, y, scales, tt), strict=True):
        close(sa.mu, sb.mu)
        close(sa.a, sb.a)
        close(jnp.where(jnp.isfinite(sa.gain), sa.gain, 0.0), jnp.where(jnp.isfinite(sb.gain), sb.gain, 0.0))
    for lv in range(L):
        ga = moves.ghosts(a, y, scales, tt, jnp.asarray(1e-10), level=lv, starts=4, max_steps=20)
        gb = moves.ghosts(b, y, scales, tt, jnp.asarray(1e-10), level=lv, starts=4, max_steps=20)
        close(ga.logg, gb.logg)
        close(ga.eps, gb.eps)
        close(ga.near, gb.near)
        sa, sb = moves.separations(a, scales, level=lv), moves.separations(b, scales, level=lv)
        close(jnp.where(jnp.isfinite(sa), sa, 0.0), jnp.where(jnp.isfinite(sb), sb, 0.0))


@pytest.mark.parametrize("ks,level,up", [((1, 3, 2), 0, True), ((3, 1, 2), 0, False), ((2, 1, 3), 1, True), ((2, 3, 1), 1, False)])
def test_transfer_keeps_every_endpoint(ks, level, up):
    """Moving the atoms of a level onto an adjacent level that holds one atom changes no
    endpoint: the law, hence ``−log p_t`` of every datum, is the same."""
    from clean import lists, moves
    from clean.model import counts
    from clean.scene import nll

    d, n, t = 3, 80, 0.05
    thetas, weights, scales, y = scene(3, d, ks, n, seed=8, t=t)
    state = from_atoms(thetas, weights, cap=4)
    before = nll(state, y, scales, t)
    moved = moves.transferred(state, scales, level, up)
    want = list(ks)
    want[level], want[level + 1] = want[level + 1], want[level]
    assert counts(moved) == want
    np.testing.assert_allclose(nll(moved, y, scales, t), before, rtol=1e-10, atol=1e-10)
    # and on lists of paths (§9) the listed paths are carried along
    listed = lists.with_chains(state, lists.every(state, n))
    yy, ss, tt = jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t)
    a = moments(listed, yy, ss, tt).nll
    b = moments(moves.transferred(listed, scales, level, up), yy, ss, tt).nll
    np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("listed", [False, True])
def test_block_sums_over_groups_are_the_sum_over_rows(listed):
    """``model.blocks`` and ``model.blocks_after`` regroup ``Σ_κ N_κ DᵀD ⊗ f fᵀ`` (``model.shared``)."""
    from clean import lists
    from clean.model import blocks, blocks_after, geometry

    ks, d = (3, 2, 3, 2), 3
    thetas, weights, scales, y = scene(4, d, ks, 40, 5)
    state = from_atoms([jnp.asarray(th) for th in thetas], [jnp.asarray(w) for w in weights], 4)
    if listed:
        rng = np.random.default_rng(0)
        chains = np.stack([rng.integers(0, k, size=(40, 6)) for k in ks], axis=-1)
        state = lists.with_chains(state, chains)
    paths, lab = state.paths, np.asarray(state.paths.lab)
    geo = geometry(state, jnp.asarray(scales))
    n = jnp.asarray(np.random.default_rng(1).uniform(size=lab.shape[0])) * paths.use
    for i in range(3):
        f, dm = geo.f[i], geo.D[i]
        dd = jnp.einsum("pij,pik->pjk", dm, dm)
        rows = jnp.einsum("p,pk,pjJ,pb,pc->kjbJc", n, jnp.eye(4)[lab[:, i]], dd, f, f)
        before = blocks(paths.pre[i], paths.lab[:, i], 4, f, n[:, None, None] * dd)
        # the groups by the atoms from the level on, whether or not they are the fewer
        codes = (lab[:, i:] * (4 ** np.arange(4 - i))[None, :]).sum(1)
        _, first, inv = np.unique(np.where(np.asarray(paths.use), codes, -1), return_index=True, return_inverse=True)
        after = blocks_after((jnp.asarray(inv), jnp.asarray(first)), paths.lab[:, i], 4, n, f, dd)
        np.testing.assert_allclose(before, rows, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(after, rows, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("every", [4096, 8])
def test_a_fit_taken_up_again_ends_where_it_would_have(every):
    """``Fit.stored`` and ``Fit.run(resume)``: from the stored atoms of a state in the middle of
    a fit, under full enumeration and on lists that hold every path."""
    from clean.anneal import Constants, Fit
    from clean.model import counts
    from clean.scene import nll

    sigma2 = 1e-3
    _, _, scales, y = scene(2, 3, (2, 2), 300, 7, t=sigma2)
    consts = Constants(every=every, paths=64)
    seen = []
    fit = Fit(y, scales, sigma2, consts, cap=2, sink=lambda row, st: seen.append((row, st)) if st is not None and "nll" in row else None)
    end = fit.run()
    row, st = next(x for x in seen if sum(counts(x[1])) > 2)  # as recorded when its first atom was accepted
    assert counts(st) != counts(end)  # the fit still had atoms to create there
    again = Fit(y, scales, sigma2, consts, cap=2)
    theta = [np.asarray(a) for a in st.theta]
    w = [np.where(np.asarray(o), np.asarray(v), 0.0) for v, o in zip(st.w, st.on, strict=True)]
    out = again.run((again.stored(theta, w, row["t"]), row["t"]))
    assert counts(out) == counts(end)
    assert abs(nll(out, y, scales, sigma2).sum() - nll(end, y, scales, sigma2).sum()) < 0.5


@pytest.mark.parametrize("listed", [False, True])
def test_the_evidence_on_the_atoms_in_use_is_the_evidence(listed):
    """``model.packed``: the same ``−log Z_t`` from arrays cut to the atoms in use."""
    from clean import lists
    from clean.model import packed

    ks, d, t = (2, 3, 2), 3, 0.05
    thetas, weights, scales, y = scene(3, d, ks, 60, 11, t=t)
    state = from_atoms([jnp.asarray(th) for th in thetas], [jnp.asarray(w) for w in weights], 8)
    # at a fixed point of the descent, where the determinant exists
    state = descend(state, jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t), jnp.asarray(1e-10), jnp.asarray(5000))[0]
    # the atoms in use are not the first ones of their arrays
    order = [np.random.default_rng(i).permutation(8) for i in range(3)]
    moved = [jnp.asarray(a)[o] for a, o in zip(state.theta, order, strict=True)]
    state = state._replace(theta=tuple(moved), w=tuple(jnp.asarray(a)[o] for a, o in zip(state.w, order, strict=True)),
                           on=tuple(jnp.asarray(a)[o] for a, o in zip(state.on, order, strict=True)))  # fmt: skip
    if listed:
        state = lists.with_chains(state, lists.every(state, y.shape[0]))
    small = packed(state, room=2)
    assert [int(w.shape[0]) for w in small.w] == [2, 4, 2]
    full = laplace(state, jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t))
    cut = laplace(small, jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t))
    np.testing.assert_allclose(cut[0], full[0], rtol=1e-10, atol=1e-10)
    assert bool(cut[2]) and bool(full[2]) and np.isfinite(float(full[1]))
    np.testing.assert_allclose(cut[1], full[1], rtol=1e-9)
    wide = laplace(packed(state, room=16), jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t))  # more room than the arrays held
    np.testing.assert_allclose(wide[0], full[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(wide[1], full[1], rtol=1e-9)


@pytest.mark.parametrize("paths", [2, 4])
def test_with_kept_lists_the_loop_only_descends(paths):
    """``Constants.keep``: within one loop at fixed ``t`` every state recorded has a lower
    ``−log Z_t`` on its lists than the one before, unless ``mend`` came between (which removes
    without a test); and the fit ends."""
    from clean.anneal import Constants, Fit

    sigma2 = 1e-3
    _, _, scales, y = scene(2, 3, (2, 2), 300, 7, t=sigma2)
    rows = []
    fit = Fit(y, scales, sigma2, Constants(every=4, paths=paths, keep=True), cap=2, sink=lambda row, st: rows.append(row))
    fit.run()
    assert any(r.get("event") == "lists" for r in rows)  # the fit went on lists
    last, checked = None, 0
    for r in rows:
        if "forced" in r or "event" in r:
            last = None
        elif "nll" in r and r["valid"]:
            now = (r["t"], r["nll"] + r["rest"])
            if last is not None and last[0] == now[0]:
                assert now[1] <= last[1] + 0.02  # the rows are rounded to 0.01
                checked += 1
            last = now
    assert checked >= 1


def test_an_atom_of_one_datum_is_not_lost_by_rounding():
    """``Fit.lost``: the threshold of ``Constants.lost`` data allows for the rounding of a sum of
    N responsibilities, and for nothing more."""
    from clean.anneal import Constants, Fit

    thetas, weights, scales, y = scene(2, 3, (2, 2), 300, 7)
    fit = Fit(y, scales, 1e-3, Constants(), cap=2)
    n, eps = y.shape[0], float(np.finfo(y.dtype).eps)
    assert fit.lost == pytest.approx(1.0 - n * eps, abs=1e-15) and fit.lost < 1.0

    def held(points):
        w = [np.array([points / n, 1.0 - points / n]), weights[1]]
        return from_atoms(thetas, w, 2)

    assert not fit.broken(held(1.0 - 0.5 * n * eps), 0.05)  # one datum, to rounding
    assert fit.mend(held(1.0 - 0.5 * n * eps), 0.05) is None
    assert fit.broken(held(1.0 - 1e-6), 0.05)  # less than one datum
    assert fit.broken(held(0.5), 0.05)


def test_fixed_sizes_change_no_value():
    """``Constants.fixed``: a table of fixed sizes (``lists.build``, ``room``) gives the sums of
    the table that follows the support, by either grouping of the rows; and the evidence
    factored on the coordinates in use (``laplace_alive``) is the evidence."""
    from clean import lists
    from clean.evidence import laplace_alive
    from clean.model import packed

    ks, d, t = (2, 3, 2), 3, 0.05
    thetas, weights, scales, y = scene(3, d, ks, 60, 11, t=t)
    args = (jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t))
    state = from_atoms([jnp.asarray(th) for th in thetas], [jnp.asarray(w) for w in weights], 8)
    state = descend(state, *args, jnp.asarray(1e-10), jnp.asarray(5000))[0]
    chains = lists.every(state, y.shape[0])
    plain = lists.with_chains(state, chains)
    for room in (4096, 2):  # room for the groups by the atoms after a level, and none
        fixed = lists.with_chains(state, chains, room=room)
        assert int(fixed.paths.lab.shape[0]) == 1024 and len(fixed.paths.side) == 3  # room for 60 × 12 rows
        assert [bool(s) for s in fixed.paths.side] == ([False, True, True] if room == 4096 else [False, False, False])
        assert all(int(g[1].shape[0]) == n for g, n in zip(fixed.paths.pre, (16, 128, 1024)))
        # a table built from it has the same sizes, whatever it holds
        fewer = lists.with_chains(fixed, chains[:, :5])
        assert int(fewer.paths.room) == room
        assert [a[1].shape for a in fewer.paths.pre + fewer.paths.suf] == [a[1].shape for a in fixed.paths.pre + fixed.paths.suf]
        # one step of the descent from a state that is not a fixed point: the same step
        moved = [th + 0.05 * np.random.default_rng(i).normal(size=th.shape) * np.asarray(o)[:, None, None] for i, (th, o) in enumerate(zip(state.theta, state.on))]
        a = descend(plain._replace(theta=tuple(jnp.asarray(m) for m in moved)), *args, jnp.asarray(-jnp.inf), jnp.asarray(3))
        b = descend(fixed._replace(theta=tuple(jnp.asarray(m) for m in moved)), *args, jnp.asarray(-jnp.inf), jnp.asarray(3))
        for u, v in zip(a[0].theta + a[0].w, b[0].theta + b[0].w):
            np.testing.assert_allclose(u, v, rtol=1e-9, atol=1e-11)
        # the evidence: arrays cut to the support against arrays of fixed sizes, factored on the support
        want = laplace(packed(plain), *args)
        got = laplace_alive(packed(fixed, room=8, least=64), *args, step=16)
        np.testing.assert_allclose(got[0], want[0], rtol=1e-10, atol=1e-10)
        assert bool(want[2]) and got[2]
        np.testing.assert_allclose(got[1], float(want[1]), rtol=1e-9)
        assert laplace_alive(packed(fixed, room=8, least=64), *args, step=1)[1] == pytest.approx(got[1], rel=1e-10)


def test_a_fit_in_fixed_sizes_is_the_same_fit():
    """``Constants.fixed``: the fit ends where it does without it, and no array of a recorded
    state changes its size."""
    from clean.anneal import Constants, Fit
    from clean.model import counts
    from clean.scene import nll

    sigma2 = 1e-3
    _, _, scales, y = scene(2, 3, (2, 2), 300, 7, t=sigma2)
    shapes, ends = set(), []
    for fixed in (False, True):
        seen = []
        fit = Fit(y, scales, sigma2, Constants(every=4, paths=8, keep=True, fixed=fixed), cap=8 if fixed else 2,
                  sink=lambda row, st, seen=seen: seen.append(st) if st is not None and "nll" in row else None)  # fmt: skip
        ends.append(fit.run())
        if fixed:
            shapes = {tuple(np.shape(leaf) for leaf in jax.tree_util.tree_leaves(st)) for st in seen}
            assert len(seen) > 10
    assert len(shapes) == 1
    assert counts(ends[0]) == counts(ends[1])
    assert abs(nll(ends[0], y, scales, sigma2).sum() - nll(ends[1], y, scales, sigma2).sum()) < 0.5
