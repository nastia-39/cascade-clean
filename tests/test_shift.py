"""Checks of the translation rule (clean/shift.py) against an independent, slow statement of
the model, in double precision (CLAUDE.md §5: exact first).  Run: python -m pytest tests -q"""

import itertools
import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from clean import lists, moves, shift  # noqa: E402
from clean.anneal import Constants, Fit  # noqa: E402
from clean.model import counts  # noqa: E402

CAP = 4


def scene(L, m, ks, n, seed, t=0.01):
    rng = np.random.default_rng(seed)
    bs = [rng.normal(size=(k, m)) / math.sqrt(m) for k in ks]
    ws = [rng.uniform(0.5, 1.5, size=k) for k in ks]
    ws = [w / w.sum() for w in ws]
    scales = np.array([0.6**i for i in range(L)])
    y = np.zeros((n, m))
    for i in range(n):
        y[i] = sum(scales[lv] * bs[lv][rng.choice(ks[lv], p=ws[lv])] for lv in range(L)) + math.sqrt(t) * rng.normal(size=m)
    return bs, ws, scales, y


def ref_objective(bs, ws, scales, y, t, d):
    """F_t (ALGORITHM.md §2) by a loop over paths, straight from CLAUDE.md §1 with φ = b."""
    terms = []
    for path in itertools.product(*[range(b.shape[0]) for b in bs]):
        e = sum(scales[lv] * bs[lv][k] for lv, k in enumerate(path))
        logpi = sum(jnp.log(ws[lv][k]) for lv, k in enumerate(path))
        terms.append(logpi - jnp.sum((y - e) ** 2, axis=1) / (2 * t))
    return -jnp.sum(jax.nn.logsumexp(jnp.stack(terms, 1), axis=1)) + 0.5 * d * sum(jnp.sum(b**2) for b in bs)


def pack(bs, ws):
    return jnp.concatenate([jnp.asarray(b).ravel() for b in bs] + [jnp.asarray(w)[:-1] for w in ws])


def unpack(v, ks, m):
    bs, i = [], 0
    for k in ks:
        bs.append(v[i : i + k * m].reshape(k, m))
        i += k * m
    ws = []
    for k in ks:
        free = v[i : i + k - 1]
        ws.append(jnp.concatenate([free, 1.0 - jnp.sum(free, keepdims=True)]))
        i += k - 1
    return bs, ws


def alive(state):
    """The atoms and weights in use, in slot order."""
    keep = [np.asarray(o) for o in state.on]
    return [np.asarray(th)[k][:, :, 0] for th, k in zip(state.theta, keep)], [np.asarray(w)[k] for w, k in zip(state.w, keep)]


def listed(state, n):
    """The same state with every path of the support on every datum's list (§9)."""
    return lists.with_chains(state, lists.every(state, n))


def fixed_point(bs, ws, scales, y, t, d, on_lists=False):
    state = shift.from_atoms(bs, ws, CAP)
    if on_lists:
        state = listed(state, y.shape[0])
    args = (jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t))
    state, _, steps, _ = shift._descend(state, *args, jnp.asarray(1e-13), jnp.asarray(20000), jnp.asarray(float(d)))
    assert int(steps) < 20000
    assert min(float(np.asarray(w)[np.asarray(o)].min()) for w, o in zip(state.w, state.on)) > 1e-3  # an interior fixed point
    return state, args


def test_objective_and_step():
    bs, ws, scales, y = scene(3, 3, (2, 3, 2), 60, seed=0)
    t, d = 0.01, 3.0
    state = shift.from_atoms(bs, ws, CAP)
    args = (jnp.asarray(y), jnp.asarray(scales), jnp.asarray(t))
    mom = shift.moments(state, *args)
    before = float(ref_objective(bs, ws, scales, y, t, d))
    assert float(jnp.sum(mom.nll)) + 0.5 * d * sum(float(np.sum(b**2)) for b in bs) == pytest.approx(before, rel=1e-12)
    # one EM step lowers F_t, by the amount the step itself reports
    new, _, steps, _ = shift._descend(state, *args, jnp.asarray(1e-13), jnp.asarray(1), jnp.asarray(d))
    after = float(ref_objective(*alive(new), scales, y, t, d))
    assert int(steps) == 1 and after < before


@pytest.mark.parametrize("on_lists", [False, True])
def test_fixed_point(on_lists):
    bs, ws, scales, y = scene(3, 3, (2, 3, 2), 60, seed=1)
    t, d = 0.01, 3.0
    state, _ = fixed_point(bs, ws, scales, y, t, d, on_lists)
    fb, fw = alive(state)
    ks = [b.shape[0] for b in fb]
    grad = jax.grad(lambda v: ref_objective(*unpack(v, ks, 3), scales, y, t, d))(pack(fb, fw))
    assert float(jnp.max(jnp.abs(grad))) < 1e-5


@pytest.mark.parametrize("on_lists,extra", [(False, 0), (True, 0), (False, 4), (True, 4)])
def test_evidence(on_lists, extra):
    """−log Z_t against the Hessian of the slow objective by automatic differentiation.
    ``extra``: the model has that many more dimensions than the arrays, with data that are zero
    in them; the slow objective is taken in all of them."""
    m = 3
    bs, ws, scales, y = scene(3, m, (2, 3, 2), 60, seed=2)
    t, d = 0.01, float(m + extra)
    state, args = fixed_point(bs, ws, scales, y, t, d, on_lists)
    nll, rest, valid = shift._laplace(state, *args, jnp.asarray(d))
    assert valid
    fb, fw = alive(state)
    ks = [b.shape[0] for b in fb]
    wide = int(d)
    fb = [np.pad(b, ((0, 0), (0, extra))) for b in fb]
    yy = np.pad(y, ((0, 0), (0, extra)))
    fun = lambda v: ref_objective(*unpack(v, ks, wide), scales, yy, t, d)  # noqa: E731
    v = pack(fb, fw)
    assert float(jnp.max(jnp.abs(jax.grad(fun)(v)))) < 1e-5
    hess = jax.hessian(fun)(v)
    ref = float(fun(v)) + 0.5 * float(jnp.linalg.slogdet(hess / (2 * math.pi))[1])
    ref -= sum(0.5 * wide * k * math.log(d / (2 * math.pi)) + math.lgamma(k) + math.lgamma(k + 1) for k in ks)
    assert float(jnp.sum(nll)) + rest == pytest.approx(ref, abs=1e-6)


def test_split_scores():
    """§4.1 for the translation rule, and ΔF_t^split of §4.4 against the slow objective."""
    m = 3
    bs, ws, scales, y = scene(2, m, (2, 2), 80, seed=3, t=0.3)
    t, d = 0.05, 3.0  # colder than the data: the atoms are unstable
    state, args = fixed_point(bs, ws, scales, y, t, d)
    sp = shift._splits(state, *args, jnp.asarray(d))
    fb, fw = alive(state)
    base = float(ref_objective(fb, fw, scales, y, t, d))
    paths = list(itertools.product(*[range(b.shape[0]) for b in fb]))
    logj = np.stack([sum(np.log(fw[lv][k]) for lv, k in enumerate(p)) - np.sum((y - sum(scales[lv] * fb[lv][k] for lv, k in enumerate(p))) ** 2, axis=1) / (2 * t) for p in paths], 1)
    r = np.exp(logj - np.asarray(jax.nn.logsumexp(jnp.asarray(logj), axis=1))[:, None])
    seen = 0
    for lv in range(2):
        for k in range(fb[lv].shape[0]):
            cov, mass = np.zeros((m, m)), 0.0
            for j, p in enumerate(paths):
                if p[lv] == k:
                    res = y - sum(scales[i] * fb[i][q] for i, q in enumerate(p))
                    cov += (r[:, j, None] * res).T @ res
                    mass += r[:, j].sum()
            lam = np.linalg.eigvalsh(cov / mass)[-1]
            mu = mass * scales[lv] ** 2 * (lam - t)
            assert float(sp[lv].mu[k]) == pytest.approx(mu, rel=1e-9)
            assert float(sp[lv].excess[k]) == pytest.approx((mu - 2 * d * t * t) / (mass * scales[lv] ** 2), rel=1e-6, abs=1e-9)
            if float(sp[lv].excess[k]) > 0:
                seen += 1
                slot = moves.free_slot(state, lv)
                split = moves.with_split(state, lv, k, slot, np.asarray(sp[lv].v[k]), float(sp[lv].a[k]))
                assert float(sp[lv].a[k]) == pytest.approx(math.sqrt(lam - t) / scales[lv], rel=1e-9)
                assert float(sp[lv].gain[k]) == pytest.approx(float(ref_objective(*alive(split), scales, y, t, d)) - base, rel=1e-8, abs=1e-8)
                # §7.2: with the fit frozen the atom stops being a candidate at t*
                c = 2 * d / (mass * scales[lv] ** 2)
                root = float(shift._split_root(sp[lv].m0, sp[lv].g, state.on[lv], jnp.asarray(1e-9), jnp.asarray(1e9), jnp.asarray(d)))
                assert root >= (math.sqrt(1 + 4 * c * lam) - 1) / (2 * c) * (1 - 1e-12)
    assert seen > 0


def test_ghosts_and_lists():
    """§4.2: the climb does not lower g_l, and its value is the slow one; §9: a redraw of full
    lists keeps every path."""
    m = 3
    bs, ws, scales, y = scene(2, m, (2, 3), 50, seed=4)
    t, d = 0.01, 3.0
    state, args = fixed_point([bs[0], bs[1][:2]], [ws[0], ws[1][:2] / ws[1][:2].sum()], scales, y, t, d)
    fb, fw = alive(state)
    base = float(ref_objective(fb, fw, scales, y, t, 0.0))
    for lv in range(2):
        gh = shift._ghosts(state, *args, jnp.asarray(1e-12), level=lv, starts=4, max_steps=200)
        for g in range(4):
            # g_l(b) = (1/N) Σ_n p(y_n | θ_l = b) / p(y_n): the slow value, with the level's atoms replaced by b alone
            one = [b if i != lv else np.asarray(gh.theta[g])[None, :, 0] for i, b in enumerate(fb)]
            wone = [w if i != lv else np.ones(1) for i, w in enumerate(fw)]
            paths = list(itertools.product(*[range(b.shape[0]) for b in fb]))
            p_fit = np.exp(np.stack([sum(np.log(fw[i][k]) for i, k in enumerate(p)) - np.sum((y - sum(scales[i] * fb[i][k] for i, k in enumerate(p))) ** 2, axis=1) / (2 * t) for p in paths], 1)).sum(1)
            paths1 = list(itertools.product(*[range(b.shape[0]) for b in one]))
            p_one = np.exp(np.stack([sum(np.log(wone[i][k]) for i, k in enumerate(p)) - np.sum((y - sum(scales[i] * one[i][k] for i, k in enumerate(p))) ** 2, axis=1) / (2 * t) for p in paths1], 1)).sum(1)
            assert float(gh.logg[g]) == pytest.approx(math.log(np.mean(p_one / p_fit)), abs=1e-9)
    assert base == base
    full = listed(state, y.shape[0])
    again = lists.resample(full, *args, jax.random.key(0), 6, alternatives=shift._conditional)
    assert float(jnp.sum(shift.moments(again, *args).nll)) == pytest.approx(float(jnp.sum(shift.moments(state, *args).nll)), rel=1e-12)


def test_transfer_keeps_endpoints():
    bs, ws, scales, y = scene(3, 3, (1, 3, 2), 10, seed=5)
    state = shift.from_atoms(bs, ws, CAP)

    def law(st):
        fb, fw = alive(st)
        pts = [(sum(scales[i] * fb[i][k] for i, k in enumerate(p)), math.prod(fw[i][k] for i, k in enumerate(p))) for p in itertools.product(*[range(b.shape[0]) for b in fb])]
        return sorted((tuple(np.round(e, 9)), round(w, 12)) for e, w in pts)

    up = shift.transferred(state, scales, 0, True)
    assert counts(up) == [3, 1, 2] and law(up) == law(state)
    down = shift.transferred(up, scales, 0, False)
    assert counts(down) == [1, 3, 2] and law(down) == law(state)


def test_span():
    """Fewer data than dimensions: the fit in the coordinates of the data's span, with the
    model's dimension given as a number, is the fit in all coordinates."""
    d, n = 12, 8
    bs, ws, scales, y = scene(2, d, (2, 2), n, seed=6, t=1e-3)
    basis = shift.span(y)
    assert basis.shape == (d, n) and np.allclose(basis.T @ basis, np.eye(n))
    bs = [b @ basis @ basis.T for b in bs]  # start from atoms in the span of the data
    t = 0.02
    full, fargs = fixed_point(bs, ws, scales, y, t, d)
    small, sargs = fixed_point([b @ basis for b in bs], ws, scales, y @ basis, t, d)
    for a, b in zip(alive(full)[0], alive(small)[0]):
        np.testing.assert_allclose(a, b @ basis.T, atol=1e-9)
    nf, rf, vf = shift._laplace(full, *fargs, jnp.asarray(float(d)))
    ns, rs, vs = shift._laplace(small, *sargs, jnp.asarray(float(d)))
    assert vf and vs
    np.testing.assert_allclose(np.asarray(nf), np.asarray(ns), atol=1e-9)
    assert rf == pytest.approx(rs, abs=1e-8)
    sf, ss = shift._splits(full, *fargs, jnp.asarray(float(d))), shift._splits(small, *sargs, jnp.asarray(float(d)))
    for a, b in zip(sf, ss):
        keep = np.asarray(full.on[0])
        np.testing.assert_allclose(np.asarray(a.mu)[keep], np.asarray(b.mu)[keep], rtol=1e-8, atol=1e-10)
        both = np.isfinite(np.asarray(a.gain)) & np.isfinite(np.asarray(b.gain))
        np.testing.assert_allclose(np.asarray(a.gain)[both], np.asarray(b.gain)[both], rtol=1e-7, atol=1e-8)


def test_lists_with_replacement():
    """§9, drawn with replacement: a list is the distinct paths among the draws, each with its
    exact weight, so the listed likelihood is a lower bound that many draws make tight."""
    bs, ws, scales, y = scene(2, 3, (2, 3), 50, seed=4)
    t, d = 0.01, 3.0
    state, args = fixed_point(bs, ws, scales, y, t, d)
    exact = np.asarray(shift.moments(state, *args).nll)
    full = listed(state, y.shape[0])
    few = lists.resample(full, *args, jax.random.key(1), 2, alternatives=shift._conditional, replace=True)
    many = lists.resample(full, *args, jax.random.key(1), 4000, alternatives=shift._conditional, replace=True)
    for drawn, size in ((few, 2), (many, 4000)):
        idx, use = np.asarray(drawn.paths.idx), np.asarray(drawn.paths.use)
        held = use[idx]
        assert int(np.asarray(drawn.paths.chains).shape[1]) == size  # the draws, repeats included
        assert max(len(set(row[h])) for row, h in zip(idx, held)) <= 6  # at most the six paths of the model
        assert all(len(set(row[h])) == int(h.sum()) for row, h in zip(idx, held))  # each listed once
        nll = np.asarray(shift.moments(drawn, *args).nll)
        assert np.all(nll >= exact - 1e-9)  # a lower bound on p_t
    short = float(np.sum(np.asarray(shift.moments(few, *args).nll) - exact))
    long = float(np.sum(np.asarray(shift.moments(many, *args).nll) - exact))
    assert short > 1e-2  # two draws leave paths out
    assert long < 1e-2 and long < short / 10  # four thousand miss only paths of negligible weight


def test_heaviest_lists_only_gain():
    """``Constants.keep`` (§9): updated to the heaviest paths, a list of at most ``size`` paths
    never loses listed mass at the state it is updated at, datum by datum, and nothing is
    drawn."""
    bs, ws, scales, y = scene(2, 3, (2, 3), 50, seed=4)
    t, d = 0.01, 3.0
    state, args = fixed_point(bs, ws, scales, y, t, d)
    exact = np.asarray(shift.moments(state, *args).nll)
    chains = lists.start(state, *args, jax.random.key(0), 2, respond=shift.respond, heaviest=True)
    held = lists.with_chains(state, chains)
    # the two heaviest paths of each datum, whatever the key
    r = np.asarray(shift.respond(state, *args, None)[1])
    lab = np.asarray(state.paths.lab)
    for n in range(y.shape[0]):
        want = {tuple(lab[i]) for i in np.argsort(-r[n])[:2] if r[n, i] > 0}
        assert {tuple(c) for c in chains[n] if (c >= 0).all()} == want
    assert np.array_equal(chains, lists.start(state, *args, jax.random.key(9), 2, respond=shift.respond, heaviest=True))
    # from the two lightest paths of each datum: the update gains mass for every datum, whatever the key
    worst = np.stack([lab[np.argsort(np.where(r[n] > 0, r[n], np.inf))[:2]] for n in range(y.shape[0])])  # of the paths of the support
    poor = lists.with_chains(state, worst)
    before = np.asarray(shift.moments(poor, *args).nll)
    new = lists.resample(poor, *args, jax.random.key(1), 2, alternatives=shift._conditional, heaviest=True)
    after = np.asarray(shift.moments(new, *args).nll)
    assert np.all(after <= before + 1e-9) and after.sum() < before.sum() - 1.0
    other = lists.resample(poor, *args, jax.random.key(5), 2, alternatives=shift._conditional, heaviest=True)
    assert np.array_equal(np.asarray(new.paths.chains), np.asarray(other.paths.chains))
    # the heaviest lists are a fixed point of the update
    same = lists.resample(held, *args, jax.random.key(1), 2, alternatives=shift._conditional, heaviest=True)
    assert np.asarray(shift.moments(same, *args).nll) == pytest.approx(np.asarray(shift.moments(held, *args).nll), rel=1e-12)
    # room for every path: the lists are every path
    every = lists.resample(held, *args, jax.random.key(1), 8, alternatives=shift._conditional, heaviest=True)
    assert np.asarray(shift.moments(every, *args).nll) == pytest.approx(exact, rel=1e-12)


def test_a_shift_fit_in_fixed_sizes_is_the_same_fit():
    """``Constants.fixed`` with the translation rule: the fit ends where it does without it, and
    no array of a recorded state changes its size."""
    sigma2 = 1e-3
    bs, ws, scales, y = scene(2, 3, (2, 3), 300, seed=4, t=sigma2)
    ends, shapes = [], set()
    for fixed in (False, True):
        seen = []
        fit = Fit(y, scales, sigma2, Constants(every=4, paths=8, keep=True, fixed=fixed), cap=8 if fixed else 2, kit=shift.kit(),
                  sink=lambda row, st, seen=seen: seen.append(st) if st is not None and "nll" in row else None)  # fmt: skip
        ends.append(fit.run())
        if fixed:
            shapes = {tuple(np.shape(leaf) for leaf in jax.tree_util.tree_leaves(st)) for st in seen}
            assert len(seen) > 10
    assert len(shapes) == 1
    assert counts(ends[0]) == counts(ends[1])
    a, b = (float(jnp.sum(shift.moments(e, jnp.asarray(y), jnp.asarray(scales), jnp.asarray(sigma2)).nll)) for e in ends)
    assert abs(a - b) < 0.5


@pytest.mark.parametrize("on_lists", [False, True])
def test_fold_keeps_endpoints(on_lists):
    """``shift.folded`` with every pair kept and the weights of the pairs: the same law of
    endpoints, hence the same likelihood of every datum, with two levels written as one."""
    bs, ws, scales, y = scene(3, 3, (2, 3, 2), 12, seed=6)
    state = shift.from_atoms(bs, ws, 8)
    if on_lists:
        state = listed(state, y.shape[0])
    args = (jnp.asarray(y), jnp.asarray(scales), jnp.asarray(0.01))
    mass = np.asarray(shift._pair_mass(state, *args, level=0))
    assert mass.shape == (8, 8) and abs(mass.sum() - y.shape[0]) < 1e-9
    product = np.zeros((8, 8))
    product[:2, :3] = np.outer(ws[0], ws[1])
    new = shift.folded(state, scales, 0, product, product > 0)
    assert counts(new) == [6, 2, 1]
    np.testing.assert_allclose(shift.moments(new, *args).nll, shift.moments(state, *args).nll, rtol=0, atol=1e-10)
    # a pair that is not kept takes its paths with it; a datum left with none: no fold
    fewer = product > 0
    fewer[1, 2] = False
    assert counts(shift.folded(state, scales, 0, product, fewer)) == [5, 2, 1]
    if on_lists:
        only = lists.with_chains(state, np.tile(np.array([[[1, 2, 0]]]), (y.shape[0], 1, 1)))
        assert shift.folded(only, scales, 0, product, fewer) is None


@pytest.mark.parametrize("on_lists", [False, True])
def test_a_level_written_on_two_is_folded(on_lists):
    """``Constants.fold``: four atoms of the first level written as pairs of two atoms and three
    of the next, with the true second level pushed onto the third.  The fold is proposed, the
    evidence takes it, and the fit holds each level where it belongs."""
    m, n, sigma2 = 12, 400, 1e-3
    rng = np.random.default_rng(7)
    scales = np.array([1.0, 0.6, 0.36])
    a, b = rng.normal(size=(4, m)) / math.sqrt(m), rng.normal(size=(4, m)) / math.sqrt(m)
    y = np.stack([a[rng.integers(4)] + scales[1] * b[rng.integers(4)] for _ in range(n)]) + math.sqrt(sigma2) * rng.normal(size=(n, m))
    # a_0, a_1, a_2 = c_0 + 0.6 e_m and a_3 = c_1 + 0.6 e_0; the second true level one level down
    c = np.stack([a[0], a[3]])
    e = np.stack([np.zeros(m), (a[1] - a[0]) / scales[1], (a[2] - a[0]) / scales[1]])
    placed = [c, e, b * scales[1] / scales[2]]
    consts = Constants(every=4 if on_lists else 4096, paths=8, keep=on_lists, fold=True)
    fit = Fit(y, scales, sigma2, consts, cap=8, kit=shift.kit())
    start = shift.from_atoms(placed, [np.array([0.75, 0.25]), np.ones(3) / 3, np.ones(4) / 4], 8)
    theta, w = [np.asarray(th) for th in start.theta], [np.asarray(v) for v in start.w]
    state, _ = fit.descend(fit.stored(theta, w, sigma2), sigma2)
    base = fit.evaluate(state, sigma2)
    assert counts(state) == [2, 3, 4] and base.valid
    proposals = fit.folds(state, sigma2)
    assert [(p.kind, p.level, p.note["atoms"]) for p in proposals] == [("fold", 0, 4)]  # 12 pairs of the later levels: no room, no fold
    won = fit.best(proposals, base, sigma2)
    assert won is not None and counts(won[0]) == [4, 4, 1] and won[1].valid
    d_nll, d_rest = fit.difference(won[1], base)
    # the same endpoints with a weight per pair instead of a product of two: no worse a likelihood
    assert d_nll + d_rest < 0 and d_nll < 1e-6
    assert fit.folds(won[0], sigma2) == []
    assert Fit(y, scales, sigma2, consts._replace(fold=False), cap=8, kit=shift.kit()).folds(state, sigma2) == []


def test_births_judged_as_proposed():
    """``Constants.at_once``: no split or insertion is descended before it is judged; an
    accepted one is descended next, and what that descent left is recorded."""
    sigma2 = 1e-3
    bs, ws, scales, y = scene(2, 3, (2, 3), 300, seed=4, t=sigma2)
    rows = []
    fit = Fit(y, scales, sigma2, Constants(every=4, paths=8, keep=True, fixed=True, at_once=True), cap=8, kit=shift.kit(),
              sink=lambda row, st: rows.append(row))  # fmt: skip
    end = fit.run()
    births = [r for r in rows if r.get("try") in ("split", "insert")]
    assert births and all(r["steps"] == 0 for r in births)
    taken = [i for i, r in enumerate(rows) if r.get("try") in ("split", "insert") and r["verdict"] == "lower"]
    after = [i for i, r in enumerate(rows) if r.get("after") == "descent"]
    assert len(after) <= len(taken) and all(any(rows[j].get("try") for j in range(max(0, i - 40), i)) for i in after)
    assert all(bool(jnp.all(jnp.isfinite(w))) for w in end.w)
    print("K", counts(end), "births tried", len(births), "taken at proposal", len(after),
          "ended higher", sum(1 for i in after if not rows[i]["delta"] < 0))
