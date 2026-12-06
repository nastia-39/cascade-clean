"""Langevin dynamics of the atoms (``langevin.dynamics``) annealed from a hot ``t`` to ``σ²`` on a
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

Scores: a law is scored on held-out data over a list of paths per datum, found from one path by
changing one level at a time (``clear.lists.updated``): an upper bound of ``−log p``, for the
fit and for the truth alike.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [".", ".."]

import clean  # noqa: F401  (full float32 matrix products on the GPU, no preallocation)
import jax
import jax.numpy as jnp
import numpy as np
from clean.scene import draw_shift

from clear.cascade import Cascade
from clear.lists import listed_log_likelihood, updated
from clear.measure import AtomicMeasure
from clear.observation import Gaussian
from clear.rule import Affine, Translation
from langevin.dynamics import (
    Pace,
    begun,
    chains,
    cooled,
    every,
    from_prior,
    potential,
    rested,
    sought,
    stiffness,
    tiered,
    traced,
    unrest,
)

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
ap.add_argument("--sigma", type=float, required=True)
ap.add_argument("--paths", type=int, default=16, help="S: paths listed per datum")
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
    help="the seed of the start and of the noise of the dynamics, and of the paths drawn (default: --seed, which draws the scene)",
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
    "--mobility",
    type=float,
    default=Pace().mobility,
    help="m: the atoms of level l move with the mobility m^l / d, drift and noise alike (1: the same on every level)",
)
ap.add_argument(
    "--draw",
    action="store_true",
    help="draw each datum's paths from its posterior before every step (a Gibbs sweep), with equal shares; default: keep its heaviest paths",
)
ap.add_argument(
    "--spring",
    type=float,
    default=Pace().spring,
    help="λ: the potential gains λ Σ_l v_l⁴, v_l the spread of the atoms of level l about their mean (0: none)",
)
ap.add_argument(
    "--sharp",
    type=float,
    default=Pace().sharp,
    help="κ: the potential gains the charge of the evidence for each distinct position of a level, positions told apart at the width w² = t / κ (0: none)",
)
ap.add_argument(
    "--mass",
    type=float,
    default=Pace().mass,
    help="ρ: the mobility of the logits z of the weights, w = softmax(z): with every step z ← z − (ρ c / G) ∂F/∂z + √(2 ε ρ c / G) ξ, G = N + α Q (0: the weights stay at 1/Q)",
)
ap.add_argument(
    "--evidence",
    type=float,
    default=Pace().evidence,
    help="η: the potential gains η times the charge of the evidence for the weight each atom holds, (d/2) log(1 + N w s_l² / (t d)); it moves the weights alone, so it needs --mass (0: none)",
)
ap.add_argument(
    "--dirichlet",
    type=float,
    default=Pace().dirichlet,
    help="α: the potential gains the prior of the weights, −α Σ log w(z); at 1 uniform on the simplex, and with --noise 1 the walk samples the posterior of the atoms and the weights (0: the improper Π 1/w)",
)
ap.add_argument(
    "--all-paths",
    action="store_true",
    help="keep every path of the cascade for each datum, Q^L of them, each with its responsibility: the gradient is that of the whole sum over paths and nothing is drawn (not with --draw)",
)
ap.add_argument(
    "--each",
    action="store_true",
    help="every atom and every logit moves at its own curvature, that of the weight it holds, with the matching noise and correction (needs --prior > 0 and --dirichlet > 0; not with --floor)",
)
ap.add_argument(
    "--seen",
    action="store_true",
    help="with --each: the curvature of each coordinate is the sum over the data of the squares of their gradients, with its correction (for paths kept: --all-paths)",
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
    help="t is lowered only when, over the last block, no coordinate (of an atom or a logit) was moved by the drift by more than this many standard deviations of what the noise gave it (langevin.dynamics.unrest; without noise it is 0)",
)
ap.add_argument(
    "--floor",
    type=float,
    default=0.0,
    help="c: level l is held at t_l = max(t, c s_{l+1}²), the last level at t (0: every level at t)",
)
ap.add_argument(
    "--release",
    type=float,
    default=8.0,
    help="the levels are all brought to t once t < c s_L² / this",
)
ap.add_argument(
    "--prior",
    type=float,
    default=Pace().prior,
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
ap.add_argument("--seed", type=int, default=0)
ap.add_argument(
    "--affine",
    action="store_true",
    help="the affine rule: an atom is (logit, b, A) and a state moves by x ← x + s_l (b + A x); truth and start from the prior, every coordinate of b and A N(0, 1/d) (with --equal-weights, --each and --seen)",
)
ap.add_argument(
    "--noised",
    action="store_true",
    help="the walk at t sees the data with Gaussian noise of variance t − σ² added (one draw per datum, kept for the whole run and scaled with t): the data pass through the same heat flow as the kernel",
)
ap.add_argument(
    "--centre",
    action="store_true",
    help="the walk starts with every atom of the fit at the origin, not at a draw from the prior",
)
ap.add_argument("--out", default="../runs/langevin_latest")
ap.add_argument("--db", metavar="NAME", help="record the run in the runs database under this name")
ap.add_argument("--experiment", help="with --db: the experiment (slug) the run is added to")
ap.add_argument("--label", default="", help="with --experiment: the run's label there")
args = ap.parse_args()

real = np.float32
depth, dimension, sigma2 = len(args.ks), args.d, args.sigma**2
scales = np.array([0.5 ** (level + 1) for level in range(depth)], real)  # CLAUDE.md §1
fitted = args.levels or depth  # the levels of the fit
if not 0 < fitted <= depth:
    raise SystemExit("--levels is between 1 and the levels of the truth")


def equal_scene(count: int, held_count: int):
    """As ``clean.scene.draw_shift``, with the same atoms for a seed, but every atom of a level
    with the same weight."""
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
        return (x + args.sigma * rng.normal(size=(m, dimension))).astype(real)

    return atoms, shares, sample(count), sample(held_count)


if args.affine and not (args.equal_weights and args.each and args.seen):
    raise SystemExit("--affine goes with --equal-weights, --each and --seen")
if args.equal_weights:
    thetas, weights, y, held = equal_scene(args.n, max(args.n // 4, 200))
else:
    thetas, weights, y, held = draw_shift(
        args.seed, tuple(args.ks), dimension, scales, args.sigma, args.n, max(args.n // 4, 200)
    )
data, held_data = jnp.asarray(y), jnp.asarray(held)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "log.jsonl").unlink(missing_ok=True)


def at(variance: float):
    return jnp.asarray(variance, real)


truth = Cascade(
    tuple(AtomicMeasure.full(jnp.asarray(th if args.affine else th[:, :, 0]), jnp.asarray(w)) for th, w in zip(thetas, weights, strict=True)),
    Affine(dimension) if args.affine else Translation(dimension), Gaussian(at(sigma2)), jnp.asarray(scales),
)  # fmt: skip

_updated = jax.jit(updated)
_sought = jax.jit(lambda cascade, points: sought(cascade, points, args.paths, 4 * args.paths))
_listed = jax.jit(listed_log_likelihood)


def listed(cascade, points, most: int = 20):
    """Lists of ``--paths`` paths for ``points``: found from the coarsest level down
    (``langevin.dynamics.sought``, four times as many prefixes kept a datum), then improved
    one level at a time until the listed mass stops rising; and ``log p`` of each datum on its
    list."""
    lists = _sought(cascade, points)
    before = -math.inf
    for _ in range(most):
        lists = _updated(cascade, lists, points)
        total = float(jnp.sum(_listed(cascade, lists, points)))
        if total - before <= 1e-3:
            break
        before = total
    return lists, _listed(cascade, lists, points)


def score(cascade, points, variance: float) -> np.ndarray:
    """``−log p_t`` per datum on its list, without the kernel's constant."""
    seen = cascade.with_observation(Gaussian(at(variance)))
    constant = 0.5 * dimension * math.log(2.0 * math.pi * variance)
    return -np.asarray(listed(seen, points)[1], np.float64) - constant


_held: dict[float, float] = {}


def held_at(cascade, t: float) -> float:
    """``−log p_t`` per held-out datum for the fit as it is at the temperature ``t`` (scored
    once a temperature: the recorder and ``--stop`` read the same number)."""
    if t not in _held:
        _held[t] = float(score(cascade, held_data, t).mean())
    return _held[t]


def flat(atoms) -> np.ndarray:
    """``[b A]`` as the dashboard reads an affine atom: ``(b, vec A)``, row by row."""
    a = np.asarray(atoms)
    return np.concatenate([a[:, :, 0], a[:, :, 1:].reshape(len(a), -1)], axis=1)


# ---------------------------------------------------------------------------- the recorder
recorder = None
if args.db:
    from record_db import DbRecorder

    drawn = {
        "data": y,
        "eval_data": held,
        "scales": scales.astype(np.float64),
        "group": np.asarray("affine" if args.affine else "translation"),
    }
    for i, (th, w) in enumerate(zip(thetas, weights, strict=True)):
        drawn[f"weights_{i}"], drawn[f"atoms_{i}"] = w, flat(th) if args.affine else th[:, :, 0]
    # ``metric``, ``paths``, ``slots``, ``fixed_weights``: the dashboard's own words for a method
    extra = {"seed": args.seed, "scales": [float(v) for v in scales], "eval_n": int(held.shape[0]),
             "metric": "langevin", "paths": args.paths, "slots": args.atoms, "fixed_weights": args.mass == 0, "langevin_mass": args.mass, "langevin_evidence": args.evidence, "langevin_dirichlet": args.dirichlet, "langevin_rest": args.rest, "langevin_each": args.each, "langevin_seen": args.seen, "langevin_all_paths": args.all_paths,
             "truth_weights": "equal" if args.equal_weights else "simplex", "langevin_caution": args.caution, "langevin_hot": args.hot, "langevin_noise": args.noise,
             "langevin_prior": args.prior, "langevin_mobility": args.mobility, "fit_levels": fitted, "walk_seed": args.seed if args.walk_seed is None else args.walk_seed, "langevin_spring": args.spring, "langevin_sharp": args.sharp, "langevin_floor": args.floor, "langevin_release": args.release, "fit_scales": "none" if args.no_scales else "2^-l", "langevin_centre": args.centre, "langevin_affine": args.affine, "langevin_noised": args.noised, "langevin_paths": "drawn" if args.draw else "heaviest", "langevin_settle": args.settle, "langevin_most": args.most, "langevin_steps": args.steps, "cooling_step": args.step,
             "held_out_paths": args.paths}  # fmt: skip
    target: dict[float, float] = {}

    def held_score(state, t: float) -> tuple[float, float]:
        if t not in target:
            target[t] = float(score(truth, held_data, t).mean())
        return held_at(state.cascade, t), target[t]

    def shown(state) -> dict[str, np.ndarray]:
        arrays = {}
        for i, level in enumerate(state.cascade.levels):
            arrays[f"weights_{i}"] = np.asarray(level.weights, np.float64)
            # in the units of the truth, which the dashboard scales by s_l: a fit without scales is divided by them
            arrays[f"atoms_{i}"] = (
                flat(np.asarray(level.atoms, np.float32))
                if args.affine
                else np.asarray(level.atoms, np.float32)
                * float(state.cascade.scales[i] / scales[i])
            )
        return arrays

    if args.experiment:
        from anneal.db import Runs

        book = Runs.default()
        if book.experiment(args.experiment) is None:
            book.create_experiment(
                args.experiment, "Langevin dynamics of the atoms (cascade-clean, langevin.dynamics)",
                "With a fixed number of unweighted atoms per level moved by Langevin dynamics under the "
                "annealed objective, is the endpoint law recovered?",
            )  # fmt: skip
        book.close()
    recorder = DbRecorder(args.db, None, args.n, dimension, scales, args.sigma, list(args.ks), extra, args.experiment,
                          args.label, drawn=drawn, group="affine" if args.affine else "translation", score=held_score, shown=shown)  # fmt: skip
    spec = {
        "priors": [
            *([{"Gaussian": {"variance": 1.0 / dimension}}] if args.prior > 0 else []),
            *([{"equal weights": {}}] if args.mass == 0 else []),
            {"Langevin": {"noise": args.noise}},
        ]
    }
    with recorder.db.conn:
        recorder.db.conn.execute(
            "UPDATE runs SET objective = ? WHERE id = ?",
            (json.dumps(spec, sort_keys=True), recorder.run_id),
        )
    print(f"recording to {recorder.db.path} as run {recorder.run_id}", flush=True)


def as_state(cascade):
    return SimpleNamespace(
        cascade=cascade, on=[np.asarray(level.support) for level in cascade.levels]
    )


# ------------------------------------------------------------------------------- the walk
centred = y.astype(np.float64) - y.mean(axis=0)
hot = args.hot * float(np.linalg.svd(centred, compute_uv=False)[0] ** 2 / args.n)
drop = args.step * math.log(4.0)
count = max(0, math.ceil(math.log(hot / sigma2) / drop))
temperatures = [hot * math.exp(-drop * index) for index in range(count)] + [sigma2]
pace = Pace(
    at(args.caution),
    at(args.prior),
    at(args.noise),
    at(args.mobility),
    args.draw,
    at(args.spring),
    at(args.sharp),
    at(args.mass),
    at(args.evidence),
    at(args.dirichlet),
    args.each,
    args.seen,
)
print(f"N {args.n} d {dimension} scales {scales.tolist()} sigma {args.sigma} truth K {args.ks}; "
      f"fit {args.atoms} atoms a level, {args.paths} paths a datum; {len(temperatures)} temperatures "
      f"from {hot:.3g}, blocks of {args.steps} steps until the potential falls by <= {args.settle} (at most {args.most}), "
      f"c = {args.caution}, noise {args.noise}, prior weight {args.prior}, weights {'held' if args.mass == 0 else f'moved at {args.mass}'}, evidence {args.evidence}, prior of the weights {args.dirichlet}, paths {'drawn' if args.draw else 'kept as the heaviest'}", flush=True)  # fmt: skip

_traced = jax.jit(lambda walk, key, points: traced(walk, points, key, pace, args.steps))
_cooled = jax.jit(lambda walk, variance, points: cooled(walk, variance, points))
# one standard normal draw per datum: at t the walk sees data + √(t − σ²) · draw
blur = jax.random.normal(jax.random.key(args.seed + 7), data.shape, real) if args.noised else None


def seen(t: float) -> jax.Array:
    """The data the walk sees at ``t``."""
    return data if blur is None else data + math.sqrt(max(t - sigma2, 0.0)) * blur


floors = [args.floor * float(scales[level + 1]) ** 2 for level in range(fitted - 1)] + [
    0.0
]  # c s_{l+1}²; none on the last level
released = args.floor * float(scales[fitted - 1]) ** 2 / args.release
_stiffness = jax.jit(stiffness)

keys = jax.random.split(
    jax.random.key(args.seed if args.walk_seed is None else args.walk_seed), len(temperatures) + 1
)
start = from_prior(
    keys[0],
    fitted,
    args.atoms,
    dimension,
    at(hot),
    real,
    1.0 if args.no_scales else 0.5,
    args.affine,
)
if args.centre:
    start = Cascade(
        tuple(
            AtomicMeasure[jax.Array].full(jnp.zeros_like(level.atoms), level.weights)
            for level in start.levels
        ),
        start.rule,
        start.observation,
        start.scales,
    )
walk = begun(
    start,
    chains(start, args.n, args.paths)
    if args.draw
    else every(start, args.n)
    if args.all_paths
    else listed(start, data)[0],
    data,
)
began = time.time()
best, best_t, best_walk, worse, ended = math.inf, sigma2, None, 0, sigma2
taken, tau = (
    0,
    0.0,
)  # summed here in double precision: late steps are below float32's resolution of the total
try:
    for index, t in enumerate(temperatures):
        points = seen(t)
        walk, before, blocks, settled = _cooled(walk, at(t), points), math.inf, 0, False
        own = (
            [max(t, floor) for floor in floors]
            if args.floor > 0 and t >= released
            else [t] * fitted
        )
        walk = tiered(walk, jnp.asarray(own, real) if own != [t] * fitted else None)
        while blocks < args.most and not settled:
            walk, trace = _traced(walk, jax.random.fold_in(keys[index + 1], blocks), points)
            tau += float(walk.time)
            restless = float(unrest(walk))
            walk = rested(walk)
            mean = float(np.mean(np.asarray(trace, np.float64)))
            if not math.isfinite(mean):
                raise FloatingPointError(f"the potential is not finite at t = {t:.3g}")
            blocks += 1
            settled = before - mean <= args.settle and restless <= args.rest
            before = mean
        taken += blocks * args.steps
        found = walk.found
        if not bool(jnp.all(jnp.isfinite(found.log_likelihood))):
            raise FloatingPointError(f"the listed likelihood is not finite at t = {t:.3g}")
        constant = 0.5 * dimension * math.log(2.0 * math.pi * t)
        nll = -float(jnp.sum(found.log_likelihood)) - args.n * constant  # without the constant
        slots = np.asarray(walk.lists.slots).reshape(-1, fitted)
        shares = np.asarray(found.shares, np.float64).reshape(-1)
        holding = [
            int((np.bincount(slots[:, level], shares, args.atoms) >= 1.0).sum())
            for level in range(fitted)
        ]
        # how far the atoms of a level are from their mean, ‖b − b̄‖² on average: about 1 under the prior
        spread = [
            float(jnp.mean(jnp.sum(((a - jnp.mean(a, axis=0)) ** 2).reshape(len(a), -1), axis=1)))
            / (dimension + 1 if args.affine else 1)
            for a in walk.cascade.atoms
        ]
        # 1 / Σ w²: how many atoms of a level hold its weight (Q with equal weights)
        heavy = [float(1.0 / jnp.sum(level.weights**2)) for level in walk.cascade.levels]
        rate = (
            0.0
            if args.affine
            else float(
                _stiffness(
                    walk.cascade, walk.lists, found.shares, pace.prior, pace.mobility, pace.spring
                )
            )
        )
        row = {"t": t, "nll": nll, "K": [args.atoms] * fitted, "holding": holding, "spread": spread, "heavy": heavy, "unrest": restless, "t_levels": own, "potential": float(potential(walk, pace)), "steps": blocks * args.steps, "settled": settled,
               "tau": tau, "rate": rate, "h": args.caution / rate if rate else None, "time": round(time.time() - began, 2)}  # fmt: skip
        with open(out / "log.jsonl", "a") as log:
            log.write(json.dumps(row) + "\n")
        print(f"t {t:9.3g}  -ll/N {nll / args.n + constant:10.3f}  atoms holding data {holding}  spread {' '.join(f'{v:.2f}' for v in spread)}  heavy {' '.join(f'{v:.1f}' for v in heavy)}  "
              f"rate {rate:9.3g}  steps {blocks * args.steps:6d}{' ' if settled else '!'} tau {row['tau']:8.3f}  {row['time']:7.1f} s", flush=True)  # fmt: skip
        if recorder:
            recorder.shown = None  # the support never changes: a snapshot at every temperature
            recorder.sink(row, as_state(walk.cascade))
        if args.stop > 0:
            held_now = held_at(walk.cascade, t) + constant  # with the kernel's constant
            if held_now < best:
                best, best_t, best_walk, worse = held_now, t, walk, 0
            else:
                worse += 1
            if worse >= args.stop and best_walk is not None:
                print(f"stopped at t = {t:.3g}: the held-out -ll/N {held_now:.3f} has been above its best "
                      f"{best:.3f} (at t = {best_t:.3g}) for {worse} temperatures; the fit returned is that one", flush=True)  # fmt: skip
                walk, ended = best_walk, best_t
                break
except BaseException as err:  # a recorded run must not stay "running"
    if recorder:
        recorder.db.finish(recorder.run_id, time.time() - began, repr(err) or type(err).__name__)
    raise
elapsed = time.time() - began

# --------------------------------------------------------------------------- the divergence
fit = walk.cascade
difference = score(fit, held_data, ended) - score(truth, held_data, ended)
kl, se = float(difference.mean()), float(difference.std(ddof=1) / math.sqrt(difference.shape[0]))
summary = {
    "atoms": args.atoms, "truth_K": list(args.ks), "kl": kl, "kl_se": se, "kl_median": float(np.median(difference)),
    "scored_at": ended, "train_nll_fit": float(score(fit, data, ended).mean()), "train_nll_truth": float(score(truth, data, ended).mean()),
    "seconds": round(elapsed, 1), "tau": tau, "steps": taken, "temperatures": len(temperatures), "precision": "float32",
    "constants": {"caution": args.caution, "noise": args.noise, "hot": args.hot, "prior": args.prior, "mobility": args.mobility, "spring": args.spring, "sharp": args.sharp, "mass": args.mass, "evidence": args.evidence, "dirichlet": args.dirichlet, "rest": args.rest, "each": args.each, "seen": args.seen, "all_paths": args.all_paths, "centre": args.centre, "affine": args.affine, "noised": args.noised, "floor": args.floor, "release": args.release, "no_scales": args.no_scales, "drawn": args.draw, "settle": args.settle, "most": args.most, "steps": args.steps, "step": args.step, "paths": args.paths},
}  # fmt: skip
np.savez(out / "fit.npz", scales=np.asarray(fit.scales), **{f"atoms_{i}": np.asarray(level.atoms) for i, level in enumerate(fit.levels)},
         **{f"weights_{i}": np.asarray(level.weights) for i, level in enumerate(fit.levels)})  # fmt: skip
if recorder:
    recorder.finish(as_state(fit), kl, se)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
