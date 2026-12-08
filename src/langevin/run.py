"""Langevin dynamics of the atoms (``langevin.walk``) annealed from a hot ``t`` to ``σ²`` on a
scene drawn from the prior, translation rule, float32; optionally recorded in the runs database
of the earlier project, where the dashboard shows it.

    python langevin/run.py --ks 4 4 4 --atoms 8 --d 50 --n 2000 --sigma 0.01 --db NAME
    (from cascade-clean/src)

Cooling: ``t`` starts at ``--hot`` times the largest eigenvalue of the covariance of the data and falls by
``Δ log t = step · log 4`` (ALGORITHM.md §7.3) until it is ``σ²``.  ``t`` is lowered only when the
dynamics have settled at it: steps are taken in blocks of ``--steps``, and a block whose mean
potential is not lower than that of the block before by more than ``--settle`` nats is the last
at that ``t`` (at most ``--most`` blocks).  With ``--settle`` negative every ``t`` gets one block.
All of these are chosen, not derived.

How an endpoint is seen (``--observation``, ``langevin.observation``): through the Gaussian of the
page with ``--sigma``, or through a law of counts or a Gamma with the amount ``--amount`` of a
datum; the temperature of the data is then ``1 / amount``, and with ``--noised`` the walk at ``t``
sees the data as data of the law at ``t``.

Scores: a law is scored on held-out data over the paths a beam finds for each datum (``--paths``
of them, four times as many prefixes kept at every level): an upper bound of ``−log p``, for
the fit and for the truth alike.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = ["."]

import jax
import jax.numpy as jnp
import numpy as np

from langevin.annealing import Best, Cooling, Heated, Sampler, Settle, Stage, Stride, annealed
from langevin.counts import Binomial, NegativeBinomial, Poisson
from langevin.euclidean import AffineMaps, Coordinates, Level, Logits, Shifts
from langevin.expectation import expected
from langevin.gamma import Gamma
from langevin.gaussian import Gaussian
from langevin.geometry import Point
from langevin.metric import Blocks, Diagonal
from langevin.model import Model
from langevin.objective import Objective, PriorTerms
from langevin.search import Beam, Whole
from langevin.walk import Pace, begun

ap = argparse.ArgumentParser()
ap.add_argument("--ks", type=int, nargs="+", default=[4, 4, 4], help="the truth: atoms per level")
ap.add_argument(
    "--equal-weights",
    action="store_true",
    help="the truth: every atom of a level has the same weight (default: weights uniform on the simplex)",
)
ap.add_argument("--atoms", type=int, default=8, help="Q: the atoms of every level of the fit")
ap.add_argument("--d", type=int, default=50)
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--sigma", type=float, help="with the Gaussian law: the noise of the data")
ap.add_argument(
    "--observation",
    choices=["gaussian", "poisson", "negative-binomial", "binomial", "gamma"],
    default="gaussian",
    help="how an endpoint is seen (langevin.observation): y = x + σ ξ; Poisson(a e^x); negative binomial of the size a and the odds e^x; binomial of a trials and the chance σ(x); Gamma of the shape a and the scale e^x",
)
ap.add_argument(
    "--amount",
    type=float,
    help="a, with a law that is no Gaussian: the exposure, the size, the trials or the shape of a datum; the temperature of the data is 1 / a",
)
ap.add_argument("--paths", type=int, default=16, help="S: paths listed per datum")
ap.add_argument(
    "--width",
    type=int,
    default=0,
    help="W: the prefixes kept per datum at every level when its paths are found anew before each step (0: twice --paths)",
)
ap.add_argument("--steps", type=int, default=200, help="Euler steps in a block")
ap.add_argument(
    "--settle",
    type=float,
    default=0.1,
    help="nats: t is lowered when a block's mean potential falls by no more than this (negative: one block at each t)",
)
ap.add_argument("--most", type=int, default=200, help="blocks at one t at most")
ap.add_argument(
    "--walk-seed",
    type=int,
    default=None,
    help="the seed of the start and of the noise of the dynamics (default: --seed, which draws the scene)",
)
ap.add_argument(
    "--levels",
    type=int,
    default=0,
    help="the levels of the fit, the first of the scales (0: as many as the truth)",
)
ap.add_argument(
    "--no-scales",
    action="store_true",
    help="the fit has no scales: an atom is its shift of the state, x_l = x_{l-1} + b, and every level moves alike (the truth keeps s_l = 2^-l)",
)
ap.add_argument(
    "--dirichlet",
    type=float,
    default=PriorTerms().dirichlet,
    help="α: the potential gains the prior of the weights, −α Σ log w(z); at 1 uniform on the simplex, and with --noise 1 the walk samples the posterior of the atoms and the weights (0: the improper Π 1/w)",
)
ap.add_argument(
    "--all-paths",
    action="store_true",
    help="keep every path of the cascade for each datum, Q^L of them, each with its responsibility: the gradient is that of the whole sum over paths (not with --draw)",
)
ap.add_argument(
    "--stop",
    type=int,
    default=0,
    help="stop cooling once the held-out −ℓ at the running t (the data as they are, the kernel of variance t) has been above its best this many temperatures in a row, and return the fit at the best; "
    "that t is then the noise the data support, for when σ is not known (0: cool to σ²)",
)
ap.add_argument(
    "--rest",
    type=float,
    default=4.0,
    help="t is lowered only when, over the last block, no coordinate (of an atom or a logit) was moved by the drift by more than this many standard deviations of what the noise gave it (langevin.walk.unrest; without noise it is 0)",
)
ap.add_argument(
    "--prior",
    type=float,
    default=PriorTerms().prior,
    help="γ: the weight of the Gaussian prior of the atoms in the potential (0: none)",
)
ap.add_argument("--caution", type=float, default=Pace().caution, help="c: the step is c / Λ")
ap.add_argument("--step", type=float, default=1.0 / 8.0, help="Δ log t = step · log 4")
ap.add_argument(
    "--noise",
    type=float,
    default=Pace().noise,
    help="ε: the noise is √(2ε/d) dB (1: the posterior)",
)
ap.add_argument(
    "--hot",
    type=float,
    default=1.0,
    help="the starting t, as a multiple of the largest eigenvalue of the covariance of the data",
)
ap.add_argument(
    "--stiff",
    type=float,
    default=0.0,
    help="κ: c of every temperature is κ · 2 / λ, λ the stiffness where the walk arrives (at most --caution); 0: c is --caution",
)
ap.add_argument(
    "--time",
    type=float,
    default=60.0,
    help="with --stiff: c × steps at every temperature, in blocks of --steps (at most --most), with no test of rest",
)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument(
    "--affine",
    action="store_true",
    help="the affine rule: an atom is (logit, b, A) and a state moves by x ← x + s_l (b + A x); truth and start from the prior, every coordinate of b and A N(0, 1/d) (with --equal-weights)",
)
ap.add_argument(
    "--noised",
    action="store_true",
    help="the walk at t sees the data with Gaussian noise of variance t − σ² added (one draw per datum, kept for the whole run and scaled with t): the data pass through the same heat flow as the kernel",
)
ap.add_argument(
    "--blocks",
    action="store_true",
    help="the metric of a step keeps, for every row of an atom, the whole block of its coordinates (langevin.metric.Blocks), not its diagonal: under the affine rule (b_i, A_i1, …, A_id) are no longer treated as if they did not share the input state",
)
ap.add_argument(
    "--sigma-unknown",
    action="store_true",
    help="with --noised: the noise added at t has the variance t, not t − σ²: the data the walk sees do not use σ (they then have noise of the variance σ² + t, which the kernel of variance t does not match)",
)
ap.add_argument("--out", default="../runs/langevin_latest")
ap.add_argument("--db", metavar="NAME", help="record the run in the runs database under this name")
ap.add_argument("--experiment", help="with --db: the experiment (slug) the run is added to")
ap.add_argument("--label", default="", help="with --experiment: the run's label there")
args = ap.parse_args()

real = np.float32
depth, dimension = len(args.ks), args.d
gaussian = args.observation == "gaussian"
if (args.sigma if gaussian else args.amount) is None:
    raise SystemExit("the Gaussian law goes with --sigma, any other with --amount")
cold = args.sigma**2 if gaussian else 1.0 / args.amount  # the temperature of the data
scales = np.array([0.5 ** (level + 1) for level in range(depth)], real)  # CLAUDE.md §1
fitted = args.levels or depth  # the levels of the fit
if not 0 < fitted <= depth:
    raise SystemExit("--levels is between 1 and the levels of the truth")


def draw_shift(seed: int, ks: tuple[int, ...], d: int, sigma: float, n: int, held_count: int):
    """A truth of the translation rule drawn from the prior (CLAUDE.md §1): atoms ``b``
    ``(K_l, d, 1)`` with every coordinate ``N(0, 1/d)``, weights uniform on the simplex, and
    ``n`` data plus ``held_count`` held-out data seen through Gaussian noise."""
    rng = np.random.default_rng(seed)
    atoms = [rng.normal(size=(k, d, 1)).astype(np.float32) / np.sqrt(d) for k in ks]
    shares = [rng.dirichlet(np.ones(k)).astype(np.float32) for k in ks]

    def sample(m: int) -> np.ndarray:
        x = np.zeros((m, d))
        for level, k in enumerate(ks):
            taken = rng.choice(k, size=m, p=shares[level] / shares[level].sum())
            x = x + scales[level] * atoms[level][taken][:, :, 0].astype(np.float64)
        return (x + sigma * rng.normal(size=(m, d))).astype(np.float32)

    return atoms, shares, sample(n), sample(held_count)


def equal_scene(count: int, held_count: int):
    """As ``draw_shift``, with the same atoms for a seed, but every atom of a level with the
    same weight."""
    rng = np.random.default_rng(args.seed)
    wide = dimension + 1 if args.affine else 1  # [b A], or b alone
    atoms = [
        rng.normal(size=(k, dimension, wide)).astype(real) / np.sqrt(dimension) for k in args.ks
    ]
    if args.affine:
        atoms[0][:, :, 1:] = 0.0  # level 0 moves x_0 = 0: its A is no parameter of the model
    for k in args.ks:
        rng.dirichlet(np.ones(k))  # drawn and left unused: the stream of draw_shift
    shares = [np.full(k, 1.0 / k, real) for k in args.ks]

    def sample(m: int) -> np.ndarray:
        x = np.zeros((m, dimension))
        for level, k in enumerate(args.ks):
            taken = atoms[level][rng.choice(k, size=m)].astype(np.float64)
            move = taken[:, :, 0]
            if args.affine:
                move = move + np.einsum("nij,nj->ni", taken[:, :, 1:], x)
            x = x + scales[level] * move
        if gaussian:
            return (x + args.sigma * rng.normal(size=(m, dimension))).astype(real)
        return x.astype(real)

    return atoms, shares, sample(count), sample(held_count)


if args.affine and not args.equal_weights:
    raise SystemExit("--affine goes with --equal-weights")


def at(variance: float):
    return jnp.asarray(variance, real)


# how an endpoint is seen, at the temperature of the data
law = {
    "gaussian": Gaussian,
    "poisson": Poisson,
    "negative-binomial": NegativeBinomial,
    "binomial": Binomial,
    "gamma": Gamma,
}[args.observation](at(cold))
if args.equal_weights:
    thetas, weights, y, held = equal_scene(args.n, max(args.n // 4, 200))
    if not gaussian:  # the endpoints were drawn: the data are seen through the law
        seeing = jax.random.split(jax.random.key(args.seed + 11), 2)
        y, held = (
            np.asarray(law.sample(key, jnp.asarray(ends)))
            for key, ends in zip(seeing, (y, held), strict=True)
        )
elif not gaussian:
    raise SystemExit("a law that is no Gaussian goes with --equal-weights")
else:
    thetas, weights, y, held = draw_shift(
        args.seed, tuple(args.ks), dimension, args.sigma, args.n, max(args.n // 4, 200)
    )
data, held_data = jnp.asarray(y), jnp.asarray(held)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "log.jsonl").unlink(missing_ok=True)


def truth_level(index: int, theta: np.ndarray, weight: np.ndarray) -> Level:
    """A level of the truth, drawn as ``[b A]``: shifts, or past level 0 under the affine rule
    affine maps (level 0 moves ``x_0 = 0``: its ``A`` is no parameter of the model)."""
    offset = jnp.asarray(theta[:, :, 0])
    atoms = (
        AffineMaps(offset, jnp.asarray(theta[:, :, 1:]))
        if args.affine and index > 0
        else Shifts(offset)
    )
    return Level(atoms, Logits(jnp.log(jnp.asarray(weight))))


truth = Point(
    Coordinates(
        tuple(
            truth_level(index, theta, weight)
            for index, (theta, weight) in enumerate(zip(thetas, weights, strict=True))
        )
    )
)
truth_model = Model(jnp.asarray(scales), law)


def constant_at(t: float) -> float:
    """What of ``log p_t`` involves neither a datum nor an endpoint: ``−(d/2) log 2πt`` for a
    Gaussian."""
    return law.at(t).constant(dimension)


# The data at a temperature: with --noised the walk sees them as data of the law at t.
blur = law.drawn(jax.random.key(args.seed + 7), data) if args.noised else None
seen = Heated(data, blur, 0.0 if args.sigma_unknown else cold, law)


def judged(t: float) -> float:
    """The temperature a fit made at ``t`` is scored at, on the data as they are.  For the
    Gaussian law it is ``t``.  For any other it is that of the data: the law at ``t`` is one
    of data with less in them, which the data as they are do not have, and its ``−log p``
    grows as ``t`` falls whatever the fit, so that scores at two ``t`` cannot be compared."""
    return t if gaussian else cold


_scoring = Beam(args.paths, 4 * args.paths)
_log_p = jax.jit(lambda x, model, points: expected(x, model, points, _scoring).log_likelihood)


def score(x, model, points, variance: float) -> np.ndarray:
    """``−log p_t`` per datum for the point ``x`` of ``model`` over the paths a beam finds for
    it (``--paths`` of them, four times as many prefixes kept at every level), without the
    law's constant."""
    return -np.asarray(_log_p(x, model.at(at(variance)), points), np.float64) + constant_at(
        variance
    )


_held: dict[float, float] = {}


def held_at(model, x, t: float) -> float:
    """``−log p_t`` per held-out datum for the fit as it is at the temperature ``t`` (scored
    once a temperature: the recorder and ``--stop`` read the same number)."""
    if t not in _held:
        _held[t] = float(score(x, model, held_data, judged(t)).mean())
    return _held[t]


def flat(atoms) -> np.ndarray:
    """The atoms of a level as the dashboard reads them: ``b``, or under the affine rule
    ``(b, vec A)`` row by row, with ``A = 0`` for a level of shifts."""
    parts = [np.asarray(leaf).reshape(leaf.shape[0], -1) for leaf in jax.tree.leaves(atoms)]
    held = np.concatenate(parts, axis=1)
    wide = dimension * (dimension + 1) if args.affine else dimension
    return np.pad(held, ((0, 0), (0, wide - held.shape[1])))


def weights_of(x) -> list[np.ndarray]:
    """``w`` of every level."""
    return [np.exp(np.asarray(logged, np.float64)) for logged in x.value.log_weights()]


# ---------------------------------------------------------------------------- the recorder
recorder = None
if args.db:
    from langevin.recorder import Recorder

    drawn = {
        "data": y,
        "eval_data": held,
        "scales": scales.astype(np.float64),
        "group": np.asarray("affine" if args.affine else "translation"),
    }
    for i, (level, w) in enumerate(zip(truth.value.levels, weights, strict=True)):
        drawn[f"weights_{i}"], drawn[f"atoms_{i}"] = w, flat(level.atoms)
    # ``metric``, ``paths``, ``slots``: the dashboard's own words for a method
    extra = {"seed": args.seed, "scales": [float(v) for v in scales], "eval_n": int(held.shape[0]),
             "metric": "langevin", "paths": args.paths, "slots": args.atoms, "langevin_dirichlet": args.dirichlet, "langevin_rest": args.rest, "langevin_all_paths": args.all_paths,
             "truth_weights": "equal" if args.equal_weights else "simplex", "langevin_caution": args.caution, "langevin_hot": args.hot, "langevin_noise": args.noise,
             "langevin_prior": args.prior, "fit_levels": fitted, "walk_seed": args.seed if args.walk_seed is None else args.walk_seed, "fit_scales": "none" if args.no_scales else "2^-l", "langevin_affine": args.affine, "langevin_noised": args.noised, "langevin_blocks": args.blocks, "langevin_stiff": args.stiff, "langevin_time": args.time if args.stiff > 0 else None, "langevin_sigma_unknown": args.sigma_unknown, "langevin_observation": args.observation, "langevin_amount": args.amount, "langevin_paths": "all" if args.all_paths else "found anew", "langevin_settle": args.settle, "langevin_most": args.most, "langevin_steps": args.steps, "cooling_step": args.step,
             "held_out_paths": args.paths, "langevin_width": args.width or 2 * args.paths}  # fmt: skip
    target: dict[float, float] = {}

    def held_score(state, t: float) -> tuple[float, float]:
        if t not in target:
            target[t] = float(score(truth, truth_model, held_data, judged(t)).mean())
        return held_at(state.model, state.point, t), target[t]

    def shown(state) -> dict[str, np.ndarray]:
        arrays = {}
        for i, weight in enumerate(weights_of(state.point)):
            arrays[f"weights_{i}"] = weight
        for level, its in state.point.value.levels.items():
            # in the units of the truth, which the dashboard scales by s_l: a fit without scales is divided by them
            ratio = 1.0 if args.affine else float(state.model.scales[level] / scales[level])
            arrays[f"atoms_{level}"] = flat(its.atoms) * ratio
        return arrays

    group = "affine" if args.affine else "translation"
    recorder = Recorder(
        args.db,
        drawn,
        {
            "L": depth,
            "k": args.ks[0] if len(set(args.ks)) == 1 else list(args.ks),
            "rho": float(scales[1] / scales[0]) if depth > 1 else 0.5,
            "d": dimension,
            "n": args.n,
            "sigma": args.sigma if gaussian else math.sqrt(cold),
            "group": group,
            "precision": "float32",
            "algorithm": "cascade-clean",
            **extra,
        },
        {
            "priors": [
                *([{"Gaussian": {"variance": 1.0 / dimension}}] if args.prior > 0 else []),
                {"Langevin": {"noise": args.noise}},
            ]
        },
        list(args.ks),
        held_score,
        shown,
        lambda t: constant_at(judged(t)),
        args.experiment,
        args.label,
    )
    print(f"recording to {recorder.db.path} as run {recorder.run_id}", flush=True)


def as_state(model, x):
    """What the recorder is given."""
    return SimpleNamespace(model=model, point=x)


# ------------------------------------------------------------------------------- the walk
hot = args.hot * law.wide(y.astype(np.float64))
cooling = Cooling(hot, cold, args.step)
objective = Objective(PriorTerms(prior=at(args.prior), dirichlet=at(args.dirichlet)))
width = args.width or 2 * args.paths
search = Whole() if args.all_paths else Beam(args.paths, width)
sampler = Sampler(
    objective,
    Pace(caution=at(args.caution), noise=at(args.noise)),
    search,
    args.steps,
    Blocks() if args.blocks else Diagonal(),
)
rule = Settle(args.settle, args.rest, args.most)
stride = Stride(args.stiff, args.caution, args.time) if args.stiff > 0 else None
print(f"N {args.n} d {dimension} scales {scales.tolist()} {args.observation} at the temperature {cold:.3g} truth K {args.ks}; "
      f"fit {args.atoms} atoms a level, {args.paths} paths a datum; {len(cooling.temperatures())} temperatures "
      f"from {hot:.3g}, blocks of {args.steps} steps until the potential falls by <= {args.settle} (at most {args.most}), "
      f"c = {args.caution}, noise {args.noise}, prior weight {args.prior}, prior of the weights {args.dirichlet}, paths {'all' if args.all_paths else f'found anew each step, {width} prefixes kept'}", flush=True)  # fmt: skip

_expected = jax.jit(lambda point, model, points: expected(point, model, points, search))
began = time.time()


def report(stage: Stage) -> None:
    """The row of a stage: printed, logged and recorded."""
    t, model, points, settling = stage.temperature, stage.model, stage.batch, stage.settling
    walk, constant = settling.walk, constant_at(t)
    blocks, settled = int(settling.blocks), bool(settling.settled(rule))
    found = _expected(walk.point, model, points)
    if not bool(jnp.all(jnp.isfinite(found.log_likelihood))):
        raise FloatingPointError(f"the listed likelihood is not finite at t = {t:.3g}")
    nll = -float(jnp.sum(found.log_likelihood)) + args.n * constant  # without the constant
    slots = np.asarray(found.paths.value).reshape(-1, fitted)
    shares = np.asarray(found.shares, np.float64).reshape(-1)
    holding = [
        int((np.bincount(slots[:, level], shares, args.atoms) >= 1.0).sum())
        for level in range(fitted)
    ]
    # how far the atoms of a level are from their mean, ‖b − b̄‖² on average: about 1 under the prior
    spread = [
        float(np.mean(np.sum((a - a.mean(axis=0)) ** 2, axis=1)))
        / (dimension + 1 if args.affine else 1)
        for a in (flat(level.atoms) for level in walk.point.value.levels)
    ]
    # 1 / Σ w²: how many atoms of a level hold its weight (Q with equal weights)
    heavy = [float(1.0 / np.sum(weight**2)) for weight in weights_of(walk.point)]
    row = {"t": t, "nll": nll, "K": [args.atoms] * fitted, "holding": holding, "spread": spread, "heavy": heavy, "unrest": float(settling.unrest), "potential": float(objective.potential(walk.point, model, found)), "steps": blocks * args.steps, "settled": settled, "caution": float(stage.pace.caution),
           "tau": stage.taken * args.caution, "time": round(time.time() - began, 2)}  # fmt: skip
    with open(out / "log.jsonl", "a") as log:
        log.write(json.dumps(row) + "\n")
    print(f"t {t:9.3g}  -ll/N {nll / args.n - constant:10.3f}  atoms holding data {holding}  spread {' '.join(f'{v:.2f}' for v in spread)}  heavy {' '.join(f'{v:.1f}' for v in heavy)}  "
          f"c {row['caution']:.3f} steps {blocks * args.steps:6d}{' ' if settled else '!'} tau {row['tau']:8.3f}  {row['time']:7.1f} s", flush=True)  # fmt: skip
    if recorder:
        recorder.sink(row, as_state(model, walk.point))


best, latest, stopped = Best.none(), None, False
try:
    for stage in annealed(
        sampler,
        begun(Point(Coordinates.centred(fitted, args.atoms, dimension, real, args.affine))),
        Model.geometric(fitted, law.at(at(hot)), 1.0 if args.no_scales else 0.5, real),
        seen,
        cooling,
        rule,
        jax.random.key(args.seed if args.walk_seed is None else args.walk_seed),
        stride,
    ):
        report(stage)
        latest, t = stage, stage.temperature
        if args.stop > 0:
            held_now = held_at(stage.model, stage.settling.walk.point, t)
            best = best.given(stage, held_now - constant_at(judged(t)))  # with the law's constant
            if best.spent(args.stop):
                assert best.stage is not None
                print(f"stopped at t = {t:.3g}: the held-out -ll/N {held_now - constant_at(judged(t)):.3f} has been above its best "
                      f"{best.score:.3f} (at t = {best.stage.temperature:.3g}) for {best.worse} temperatures; the fit returned is that one", flush=True)  # fmt: skip
                stopped = True
                break
except BaseException as err:  # a recorded run must not stay "running"
    if recorder:
        recorder.failed(repr(err) or type(err).__name__)
    raise
assert latest is not None
chosen = best.stage if stopped and best.stage is not None else latest
model, walk, ended = chosen.model, chosen.settling.walk, chosen.temperature
taken, tau = latest.taken, latest.taken * args.caution
elapsed = time.time() - began

# --------------------------------------------------------------------------- the divergence
fit = walk.point
ended = judged(ended)
difference = score(fit, model, held_data, ended) - score(truth, truth_model, held_data, ended)
kl, se = float(difference.mean()), float(difference.std(ddof=1) / math.sqrt(difference.shape[0]))
summary = {
    "atoms": args.atoms, "truth_K": list(args.ks), "kl": kl, "kl_se": se, "kl_median": float(np.median(difference)),
    "scored_at": ended, "train_nll_fit": float(score(fit, model, data, ended).mean()), "train_nll_truth": float(score(truth, truth_model, data, ended).mean()),
    "observation": args.observation, "amount": args.amount,
    "seconds": round(elapsed, 1), "tau": tau, "steps": taken, "temperatures": len(cooling.temperatures()), "precision": "float32",
    "constants": {"caution": args.caution, "noise": args.noise, "hot": args.hot, "prior": args.prior, "dirichlet": args.dirichlet, "rest": args.rest, "all_paths": args.all_paths, "affine": args.affine, "noised": args.noised, "blocks": args.blocks, "sigma_unknown": args.sigma_unknown, "no_scales": args.no_scales, "settle": args.settle, "most": args.most, "steps": args.steps, "step": args.step, "paths": args.paths},
}  # fmt: skip


def boxed(atoms) -> np.ndarray:
    """The atoms of a level as ``fit.npz`` holds them: ``b`` ``(Q, d)``, or under the affine
    rule ``[b A]`` ``(Q, d, d + 1)``."""
    held = flat(atoms)
    if not args.affine:
        return held
    turns = held[:, dimension:].reshape(len(held), dimension, dimension)
    return np.concatenate([held[:, :dimension, None], turns], axis=2)


np.savez(
    out / "fit.npz",
    scales=np.stack([np.asarray(scale) for scale in model.scales]),
    **{f"atoms_{level}": boxed(its.atoms) for level, its in fit.value.levels.items()},
    **{f"weights_{i}": weight.astype(real) for i, weight in enumerate(weights_of(fit))},
)
if recorder:
    recorder.finish(as_state(model, fit), kl, se)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
