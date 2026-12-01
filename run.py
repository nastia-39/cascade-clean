"""Fit a scene with the algorithm of ALGORITHM.md and report the divergence from the truth.

    python run.py toy --ks 3 3 --d 5 --n 600 --sigma 0.02
    python run.py earlier <scene.npz> --sigma 1e-5

A fit writes ``checkpoint.npz`` in its folder at every state it records; ``--resume`` with that
file (and the same scene options) goes on from it.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import jax

import clean  # noqa: F401  (sets the GPU's float32 precision before jax starts)
from clean.anneal import Constants, Fit
from clean.model import counts
from clean.scene import divergence, draw, load_earlier, nll, truth_state

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["toy", "earlier"])
ap.add_argument("scene", nargs="?")
ap.add_argument("--sigma", type=float, required=True)
ap.add_argument("--ks", type=int, nargs="+", default=[3, 3])
ap.add_argument("--d", type=int, default=5)
ap.add_argument("--n", type=int, default=600)
ap.add_argument("--rho", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="runs/latest")
ap.add_argument("--tol", type=float, default=Constants().tol)
ap.add_argument("--step", type=float, default=Constants().step)
ap.add_argument("--starts", type=int, default=Constants().starts)
ap.add_argument("--cap", type=int, default=8, help="room for atoms per level at the start (doubles when full)")
ap.add_argument("--paths", type=int, default=Constants().paths, help="§9: paths sampled per datum once they are not all enumerated")
ap.add_argument("--every", type=int, default=Constants().every, help="§9: enumerate every path while the arrays hold at most this many")
ap.add_argument("--x64", action="store_true", help="double precision (CLAUDE.md §5 says float32)")
ap.add_argument("--db", metavar="NAME", help="also record the run in the earlier project's runs database, under this name")
ap.add_argument("--experiment", help="with --db: the experiment (slug) the run is added to, created if missing")
ap.add_argument("--label", default="", help="with --experiment: the run's label there")
ap.add_argument("--resume", metavar="FILE", help="go on from a stored state: a checkpoint.npz, or a snapshot of a recorded run")
ap.add_argument("--at", type=float, help="with --resume: the t of the stored state, if the file does not hold it")
ap.add_argument("--elapsed", type=float, help="with --resume: the seconds already spent, if the file does not hold them")
ap.add_argument("--resume-run", metavar="ID", help="with --resume and --db: the recorded run to go on writing to")
args = ap.parse_args()
if args.x64:
    jax.config.update("jax_enable_x64", True)
real = np.float64 if args.x64 else np.float32

if args.kind == "toy":
    # CLAUDE.md §1: s_l = 2^{-l} for --rho 0.5
    scales = np.array([args.rho ** (i + 1) for i in range(len(args.ks))], np.float32)
    thetas, weights, y, held = draw(args.seed, tuple(args.ks), args.d, scales, args.sigma, args.n, max(args.n // 4, 200))
else:
    thetas, weights, y, held, scales = load_earlier(args.scene)
thetas, weights = [t.astype(real) for t in thetas], [w.astype(real) for w in weights]
y, held, scales = y.astype(real), held.astype(real), scales.astype(real)
truth = truth_state(thetas, weights)
sigma2 = args.sigma**2
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
stored = None
if args.resume:
    z = np.load(args.resume)
    stored = {
        "t": float(z["t"]) if "t" in z.files else args.at,
        "elapsed": float(z["elapsed"]) if "elapsed" in z.files else (args.elapsed or 0.0),
        "w": [z[f"weights_{i}"].astype(real) for i in range(len(scales))],
        "theta": [
            np.concatenate([a[:, : y.shape[1], None], a[:, y.shape[1] :].reshape(len(a), y.shape[1], y.shape[1])], axis=2).astype(real)
            for a in (z[f"atoms_{i}"] for i in range(len(scales)))
        ],
    }
    assert stored["t"] is not None, "--at: the t of the stored state"
else:
    (out / "log.jsonl").unlink(missing_ok=True)
consts = Constants(tol=args.tol, step=args.step, starts=args.starts, paths=args.paths, every=args.every, seed=args.seed)
print(f"N {y.shape[0]} d {y.shape[1]} scales {scales.tolist()} sigma {args.sigma} truth K {[t.shape[0] for t in thetas]}", flush=True)
print(f"constants {consts._asdict()}", flush=True)

recorder = None
if args.db:
    from record_db import DbRecorder

    extra = {"slots": args.cap, **{f"clean_{k}": v for k, v in consts._asdict().items()}}
    drawn = None
    if args.kind == "toy":  # the scene drawn above, in the layout of the earlier project's scene files
        extra.update(seed=args.seed, scales=[float(v) for v in scales], eval_n=int(held.shape[0]))
        drawn = {"data": y, "eval_data": held, "scales": scales.astype(np.float64), "group": np.asarray("affine")}
        for i, (th, w) in enumerate(zip(thetas, weights, strict=True)):
            drawn[f"weights_{i}"] = w
            drawn[f"atoms_{i}"] = np.concatenate([th[:, :, 0], th[:, :, 1:].reshape(len(th), -1)], axis=1)
    recorder = DbRecorder(
        args.db, args.scene if args.kind == "earlier" else None, y.shape[0], y.shape[1], scales, args.sigma,
        [t.shape[0] for t in thetas], extra, args.experiment, args.label, held=held, truth=truth, drawn=drawn,
        resume=args.resume_run, elapsed=stored["elapsed"] if stored else 0.0,
    )  # fmt: skip
    if args.resume_run:  # the data must be the run's own
        assert np.array_equal(np.load(recorder.folder / "scene.npz")["data"].astype(real), y), "not the scene of that run"
    print(f"recording to {recorder.db.path} as run {recorder.run_id}", flush=True)



def keep(row: dict, state) -> None:
    """Every state the fit records, stored to go on from (``--resume``); then the recorder."""
    if state is not None and "nll" in row:
        arrays = {"t": row["t"], "elapsed": row["time"]}
        for i, (th, w, on) in enumerate(zip(state.theta, state.w, state.on, strict=True)):
            th = np.asarray(th, np.float64)
            arrays[f"weights_{i}"] = np.where(np.asarray(on), np.asarray(w, np.float64), 0.0)
            arrays[f"atoms_{i}"] = np.concatenate([th[:, :, 0], th[:, :, 1:].reshape(len(th), -1)], axis=1)
        np.savez(out / "checkpoint.tmp.npz", **arrays)
        (out / "checkpoint.tmp.npz").replace(out / "checkpoint.npz")
    if recorder:
        recorder.sink(row, state)


t0 = time.time() - (stored["elapsed"] if stored else 0.0)
fit = Fit(y, scales, sigma2, consts, log=str(out / "log.jsonl"), cap=args.cap, sink=keep, elapsed=stored["elapsed"] if stored else 0.0)
try:
    state = fit.run((fit.stored(stored["theta"], stored["w"], stored["t"]), stored["t"]) if stored else None)
except BaseException as err:  # a recorded run must not stay "running"
    if recorder:
        recorder.db.finish(recorder.run_id, time.time() - t0, repr(err) or type(err).__name__)
    raise
elapsed = time.time() - t0

kl, se = divergence(truth, state, held, scales, sigma2)
train_fit = float(nll(state, y, scales, sigma2).mean())
train_truth = float(nll(truth, y, scales, sigma2).mean())
summary = {
    "K": counts(state), "truth_K": [t.shape[0] for t in thetas], "kl": kl, "kl_se": se,
    "train_nll_fit": train_fit, "train_nll_truth": train_truth, "seconds": round(elapsed, 1),
    "descents": fit.descents, "capped": fit.capped, "precision": real.__name__, "constants": consts._asdict(),
}  # fmt: skip
if stored:  # the counts of descents are those since the fit was taken up again
    summary["resumed_at"] = {"t": stored["t"], "seconds": stored["elapsed"]}
np.savez(
    out / "fit.npz",
    **{f"theta_{i}": np.asarray(a) for i, a in enumerate(state.theta)},
    **{f"w_{i}": np.asarray(a) for i, a in enumerate(state.w)},
    **{f"on_{i}": np.asarray(a) for i, a in enumerate(state.on)},
)
if recorder:
    recorder.finish(state, kl, se)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
