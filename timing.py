"""Where a fit spends its time, measured without touching its code.

    python timing.py run OUT [--budget SECONDS] -- <the arguments of run.py>
    python timing.py report OUT

``run`` wraps the functions of ``clean/`` at run time with clocks, then executes ``run.py`` as
it is.  Every timed call is one line of ``OUT/timing.jsonl``; compilations are taken from JAX's
own monitoring events.  The fit is stopped at the first recorded state after ``--budget``.
Afterwards the parts inside the two compiled functions that cannot be clocked from outside (an
EM step, the evidence) are timed on states of the run, by compiling those parts separately.

Bookkeeping only: nothing here enters the algorithm, and no file of the fit is changed.
"""

from __future__ import annotations

import argparse
import functools
import json
import runpy
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

COMPILE = {
    "/jax/core/compile/jaxpr_trace_duration": "trace",
    "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower",
    "/jax/core/compile/backend_compile_duration": "backend",
}


class TimeUp(Exception):
    pass


def union(spans: list[tuple[float, float]]) -> float:
    """Total length of a set of intervals (nested compilations are not counted twice)."""
    total, end = 0.0, -1.0
    for a, b in sorted(spans):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total


class Clock:
    def __init__(self, path: Path) -> None:
        self.file = open(path, "w")  # noqa: SIM115
        self.t0 = time.time()
        self.stack: list[dict] = []
        self.seen: dict[str, list[dict]] = defaultdict(list)

    def write(self, row: dict) -> None:
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()

    def span(self, event: str, start: float, end: float, **kw: object) -> None:
        if event not in COMPILE:
            return
        if self.stack:
            self.stack[-1]["spans"].append((start, end))
            self.stack[-1]["parts"][COMPILE[event]] += end - start
        self.write({"kind": "compile", "at": round(end - self.t0, 3), "part": COMPILE[event],
                    "s": round(end - start, 4), "fun": str(kw.get("fun_name", "")),
                    "op": self.stack[-1]["op"] if self.stack else None})  # fmt: skip

    def push(self, op: str, info: dict | None) -> dict:
        frame = {"op": op, "start": time.time(), "inner": 0.0, "inner_compile": 0.0, "spans": [],
                 "parts": defaultdict(float), "info": info or {}}  # fmt: skip
        self.stack.append(frame)
        return frame

    def pop(self, frame: dict, failed: str | None = None) -> None:
        assert self.stack.pop() is frame
        end = time.time()
        wall = end - frame["start"]
        comp = union(frame["spans"])
        if self.stack:
            self.stack[-1]["inner"] += wall
            self.stack[-1]["inner_compile"] += comp + frame["inner_compile"]
        row = {"kind": "call", "op": frame["op"], "at": round(frame["start"] - self.t0, 3), "wall": round(wall, 5),
               "own": round(wall - frame["inner"], 5), "compile": round(comp, 5),
               "parts": {k: round(v, 4) for k, v in frame["parts"].items()}, **frame["info"]}  # fmt: skip
        if failed:
            row["failed"] = failed
        self.write(row)


def sizes(state) -> dict:
    """The array sizes of a state, by what they depend on."""
    p = state.paths
    out = {"slots": [int(w.shape[0]) for w in state.w], "table": int(p.lab.shape[0])}
    if p.idx is not None:
        out["lists"] = [int(p.idx.shape[1]), int(p.chains.shape[1]) if p.chains is not None else 0]
        out["open"] = [int(r.shape[0]) for r in p.reps]
    out["groups"] = [[int(g[1].shape[0]) for g in p.pre], [None if g is None else int(g[1].shape[0]) for g in p.suf]]
    if p.cut:
        out["pieces"] = [[None if c is None else int(c[0].shape[0]) for c in row] for row in p.cut]
    return out


def install(clock: Clock, budget: float, kept: dict) -> None:
    import jax
    import jax.monitoring
    import numpy as np

    import clean  # noqa: F401
    import record_db
    from clean import anneal, evidence, lists, model, moves, scene

    jax.monitoring.register_event_time_span_listener(clock.span)
    device = jax.devices()[0]

    def state_in(args, kwargs):
        for a in (*args, *kwargs.values()):
            if isinstance(a, model.State):
                return a
        return None

    def timed(op: str, fn, compiled: bool = False, after=None):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            info = {}
            if compiled:
                st = state_in(args, kwargs)
                sig = sizes(st) if st is not None else {"shapes": [list(a.shape) if hasattr(a, "shape") else a if isinstance(a, (int, str, bool)) else None for a in args]}
                static = {k: v for k, v in kwargs.items() if isinstance(v, (int, str, bool))}
                info = {"sig": sig, "static": static}
            frame = clock.push(op, info)
            failed = None
            try:
                out = fn(*args, **kwargs)
                jax.block_until_ready(out)
                if after:
                    frame["info"].update(after(out, args, kwargs))
                return out
            except BaseException as err:
                failed = type(err).__name__
                raise
            finally:
                clock.pop(frame, failed)

        return inner

    def wrap(mod, name: str, op: str, compiled: bool = False, after=None) -> None:
        setattr(mod, name, timed(op, getattr(mod, name), compiled, after))

    def memory() -> dict:
        try:
            m = device.memory_stats() or {}
            return {"gpu_gb": round(m.get("bytes_in_use", 0) / 2**30, 2), "gpu_peak_gb": round(m.get("peak_bytes_in_use", 0) / 2**30, 2)}
        except Exception:  # noqa: BLE001
            return {}

    def after_evidence(out, args, kwargs):
        st = args[0]
        cap = model.caps(st)
        d = int(st.theta[0].shape[1])
        return {"matrix": int(evidence.layout(cap, d)[2]), "K": model.counts(st), **memory()}

    def after_descend(out, args, kwargs):
        return {"steps": int(out[2]), "K": model.counts(out[0])}

    # the compiled functions
    wrap(anneal, "descend", "descent", True, after_descend)
    wrap(anneal, "laplace", "evidence", True, after_evidence)
    wrap(moves, "splits", "split scores", True)
    wrap(moves, "ghosts", "insertion search", True)
    wrap(moves, "separations", "separations", True)
    wrap(moves, "split_root", "split root", True)
    wrap(lists, "conditional", "lists: weights of the alternatives", True)
    wrap(lists, "_draw", "lists: draw", True)
    # work on the host between them
    wrap(anneal, "packed", "evidence: pack the state")
    wrap(anneal, "grow", "more room on a level")
    for name in ("with_split", "with_ghost", "without", "merged", "transferred"):
        wrap(moves, name, "write a proposal")
    wrap(lists, "build", "lists: build the table")
    wrap(lists, "resample", "lists: redraw (rest)")
    wrap(lists, "twinned", "lists: copy for a new atom")
    wrap(lists, "moved", "lists: copy for a new atom")
    wrap(lists, "start", "lists: first draw")
    wrap(lists, "fresh", "lists: first draw")
    wrap(scene, "nll", "held-out score")
    wrap(scene, "draw", "draw the scene")
    wrap(record_db.DbRecorder, "sink", "database")
    wrap(record_db.DbRecorder, "__init__", "database")
    wrap(record_db.DbRecorder, "finish", "database")
    fit = anneal.Fit
    for name in ("fixed", "best", "candidates", "creations", "removals", "transfers", "mend", "evaluate",
                 "descend", "refreshed", "rehomed", "roomy", "predict", "start", "difference"):  # fmt: skip
        wrap(fit, name, f"loop: {name}")

    record = fit.record

    def recorded(self, state=None, **row):
        kept["fit"] = self
        frame = clock.push("log and checkpoint", None)
        try:
            record(self, state, **row)
        finally:
            clock.pop(frame)
        keys = ("t", "K", "try", "level", "verdict", "steps", "event", "forced", "delta")
        clock.write({"kind": "row", "at": round(time.time() - clock.t0, 3), **{k: row[k] for k in keys if k in row},
                     "state": state is not None})  # fmt: skip
        if state is not None and "nll" in row:
            total = int(np.sum(row["K"]))
            mark = total // 10
            if mark not in kept["states"]:
                kept["states"][mark] = (state, float(row["t"]))
            kept["last"] = (state, float(row["t"]))
            if time.time() - clock.t0 > budget:
                raise TimeUp

    fit.record = recorded


def probes(clock: Clock, kept: dict, reps: int = 3) -> None:
    """Inside the two compiled functions: an EM step in its two halves, the evidence in its
    two halves, each compiled alone here and timed after a first call."""
    import jax
    import jax.numpy as jnp

    from clean import descent, evidence, model

    fit = kept["fit"]
    y, scales = fit.y, fit.scales
    states = dict(kept["states"])
    if "last" in kept:
        states["last"] = kept["last"]

    def clocked(fn, *args):
        out = fn(*args)  # compiles
        jax.block_until_ready(out)
        took = []
        for _ in range(reps):
            a = time.time()
            out = fn(*args)
            jax.block_until_ready(out)
            took.append(time.time() - a)
        return out, statistics.median(took)

    def chol(h):
        diag = jnp.diagonal(h)
        scale = 1.0 / jnp.sqrt(jnp.where(diag > 0, diag, 1.0))
        return jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(h * scale[:, None] * scale[None, :]))))

    for mark, (state, t) in states.items():
        tt = fit.T(t)
        row = {"kind": "probe", "state": str(mark), "K": model.counts(state), "t": t, "sizes": sizes(state)}
        try:
            geo, row["geometry"] = clocked(jax.jit(lambda s: model.geometry(s, scales)), state)
            mom, row["moments"] = clocked(jax.jit(lambda s, tt=tt: descent.moments(s, y, scales, tt)), state)
            _, row["positions_cholesky"] = clocked(jax.jit(lambda s, m, tt=tt: descent.positions(s, m, scales, tt, True)[0]), state, mom)
            _, row["positions_eigen"] = clocked(jax.jit(lambda s, m, tt=tt: descent.positions(s, m, scales, tt, False)[0]), state, mom)
            a = time.time()
            ps = model.packed(state)
            row["pack"] = time.time() - a
            row["matrix"] = int(evidence.layout(model.caps(ps), int(ps.theta[0].shape[1]))[2])
            (_, h, _), row["hessian"] = clocked(jax.jit(lambda s, tt=tt: evidence.reduced(s, y, scales, tt)), ps)
            _, row["cholesky"] = clocked(jax.jit(chol), h)
            del h
        except Exception as err:  # noqa: BLE001 — a probe that does not fit in memory is a result too
            row["failed"] = repr(err)[:300]
        clock.write({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})


def run(out: Path, budget: float, argv: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clock = Clock(out / "timing.jsonl")
    kept: dict = {"states": {}}
    install(clock, budget, kept)
    sys.argv = ["run.py", *argv]
    frame = clock.push("everything", None)
    ended = "finished"
    try:
        runpy.run_path(str(Path(__file__).resolve().parent / "run.py"), run_name="__main__")
    except TimeUp:
        ended = "stopped at the time limit"
    except BaseException as err:  # noqa: BLE001
        ended = f"failed: {err!r}"[:2000]
    finally:
        while clock.stack and clock.stack[-1] is not frame:  # frames left open by the exception
            clock.pop(clock.stack[-1], "open")
        clock.pop(frame)
    clock.write({"kind": "end", "how": ended, "at": round(time.time() - clock.t0, 3)})
    print(f"timing: {ended}", flush=True)
    if "fit" in kept:
        probes(clock, kept)
    clock.write({"kind": "done"})


# --- report ------------------------------------------------------------------------------


def differing(sig: dict, earlier: list[dict]) -> list[str]:
    """Which sizes differ from the most similar earlier call of the same function."""
    best = None
    for old in earlier:
        diff = [k for k in sorted(set(sig) | set(old)) if sig.get(k) != old.get(k)]
        if best is None or len(diff) < len(best):
            best = diff
    return best or []


NAMES = {"slots": "slots per level", "table": "rows of the table of paths", "lists": "entries per list",
         "open": "open-path tables", "groups": "groups of rows", "pieces": "pieces for the evidence",
         "shapes": "array shapes"}  # fmt: skip


def report(out: Path) -> None:
    rows = [json.loads(line) for line in open(out / "timing.jsonl")]
    calls = [r for r in rows if r["kind"] == "call"]
    total = next((r["wall"] for r in calls if r["op"] == "everything"), max(r.get("at", 0.0) for r in rows))
    end = next((r for r in rows if r["kind"] == "end"), {"how": "still running or killed"})
    print(f"ended: {end['how']}")
    print(f"total {total:.0f} s\n")

    ops: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])
    for r in calls:
        if r["op"] == "everything":
            continue
        o = ops[r["op"]]
        o[0] += 1
        o[1] += r["own"]
        o[2] += r["compile"]
    print(f"{'operation':<40}{'calls':>8}{'total s':>10}{'share':>8}{'compile s':>11}{'work s':>9}{'ms/call':>10}")
    for op, (n, own, comp) in sorted(ops.items(), key=lambda kv: -kv[1][1]):
        work = own - comp
        print(f"{op:<40}{n:>8}{own:>10.1f}{100 * own / total:>7.1f}%{comp:>11.1f}{work:>9.1f}{1e3 * work / n:>10.1f}")
    accounted = sum(o[1] for o in ops.values())
    print(f"{'(not inside a timed call)':<40}{'':>8}{total - accounted:>10.1f}{100 * (total - accounted) / total:>7.1f}%\n")

    # compilations: the first use of a function, a size that changed, small operations on the host
    seen: dict[str, list[dict]] = defaultdict(list)
    first, changed, small = 0.0, defaultdict(lambda: [0, 0.0]), defaultdict(float)
    for r in calls:
        if "sig" in r:
            key = r["op"] + json.dumps(r.get("static", {}), sort_keys=True)
            if r["compile"] > 0:
                if not seen[key]:
                    first += r["compile"]
                else:
                    diff = differing(r["sig"], seen[key])
                    c = changed[(r["op"], " + ".join(NAMES.get(k, k) for k in diff) or "nothing seen from outside")]
                    c[0] += 1
                    c[1] += r["compile"]
            if r["sig"] not in seen[key]:
                seen[key].append(r["sig"])
        elif r["compile"] > 0 and r["op"] != "everything":
            small[r["op"]] += r["compile"]
    resized = sum(c[1] for c in changed.values())
    tiny = sum(small.values())
    print(f"compilation {first + resized + tiny:.0f} s = {100 * (first + resized + tiny) / total:.1f}% of the run")
    print(f"  first use of each compiled function        {first:8.1f} s")
    print(f"  compiled again because a size changed      {resized:8.1f} s")
    print(f"  small operations between compiled calls    {tiny:8.1f} s\n")
    # the sizes are of two kinds: the room for atoms, and everything that follows the lists of paths
    kinds: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0.0])
    for (op, what), (n, s) in changed.items():
        slots = NAMES["slots"] in what
        paths = any(v in what for k, v in NAMES.items() if k not in ("slots", "shapes"))
        kind = "both" if slots and paths else "room for atoms" if slots else "sizes that follow the paths" if paths else "other"
        kinds[(op, kind)][0] += n
        kinds[(op, kind)][1] += s
    print(f"{'compiled again: function':<38}{'what changed':<32}{'times':>6}{'s':>9}")
    for (op, kind), (n, s) in sorted(kinds.items(), key=lambda kv: -kv[1][1]):
        print(f"{op:<38}{kind:<32}{n:>6}{s:>9.1f}")
    print("  (for the evidence the room for atoms is the number in use, rounded up to 4)\n")
    print(f"{'in detail: function':<38}{'size that changed':<58}{'times':>6}{'s':>9}")
    for (op, what), (n, s) in sorted(changed.items(), key=lambda kv: -kv[1][1]):
        if s >= 1.0:
            print(f"{op:<38}{what:<58}{n:>6}{s:>9.1f}")
    print()
    for op, s in sorted(small.items(), key=lambda kv: -kv[1]):
        if s >= 0.5:
            print(f"  small operations in {op:<38}{s:8.1f} s")

    # by the kind of trial: from one logged trial to the next
    marks = [r for r in rows if r["kind"] == "row"]
    trials: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0])
    for a, b in zip(marks, marks[1:]):
        if "try" in b:
            v = trials[f"{b['try']} ({b.get('verdict')})"]
            v[0] += 1
            v[1] += b["at"] - a["at"]
            v[2] += b.get("steps", 0)
    print(f"\n{'trial (verdict)':<34}{'trials':>8}{'total s':>10}{'share':>8}{'s/trial':>9}{'EM steps':>10}")
    for name, (n, s, st) in sorted(trials.items(), key=lambda kv: -kv[1][1]):
        print(f"{name:<34}{n:>8}{s:>10.1f}{100 * s / total:>7.1f}%{s / n:>9.2f}{st / n:>10.0f}")

    # by the size of the support
    print(f"\n{'atoms':>7}{'rounds':>8}{'s/round':>9}{'trials':>8}{'s/trial':>9}{'ms/EM step':>12}{'evidence s':>12}{'matrix':>9}{'GPU GB':>8}")
    states = [r for r in marks if r.get("state") and "K" in r]
    bins: dict[int, dict] = defaultdict(lambda: defaultdict(float))
    for a, b in zip(states, states[1:]):
        k = 5 * (sum(a["K"]) // 5)
        bins[k]["rounds"] += 1
        bins[k]["time"] += b["at"] - a["at"]
        bins[k]["trials"] += sum(1 for r in marks if "try" in r and a["at"] < r["at"] <= b["at"])
    for r in calls:
        if r["op"] in ("descent", "evidence") and "K" in r:
            k = 5 * (sum(r["K"]) // 5)
            work = r["own"] - r["compile"]
            if r["op"] == "descent":
                bins[k]["step_s"] += work
                bins[k]["steps"] += r["steps"]
            else:
                bins[k]["ev_s"] += work
                bins[k]["ev_n"] += 1
                bins[k]["matrix"] = max(bins[k]["matrix"], r["matrix"])
                bins[k]["gpu"] = max(bins[k]["gpu"], r.get("gpu_peak_gb", 0))
    for k in sorted(bins):
        b = bins[k]
        if not b["rounds"]:
            continue
        print(f"{f'{k}-{k + 4}':>7}{int(b['rounds']):>8}{b['time'] / b['rounds']:>9.1f}{int(b['trials']):>8}"
              f"{b['time'] / max(b['trials'], 1):>9.2f}{1e3 * b['step_s'] / max(b['steps'], 1):>12.1f}"
              f"{b['ev_s'] / max(b['ev_n'], 1):>12.2f}{int(b['matrix']):>9}{b['gpu']:>8.1f}")  # fmt: skip

    print("\ninside the compiled functions, timed apart on states of the run (seconds per call)")
    for r in rows:
        if r["kind"] == "probe":
            keys = ("geometry", "moments", "positions_cholesky", "positions_eigen", "pack", "hessian", "cholesky")
            print(f"  K {r['K']} matrix {r.get('matrix', '?')}: " + ", ".join(f"{k} {r[k]:.3f}" for k in keys if k in r)
                  + (f"  FAILED {r['failed']}" if "failed" in r else ""))  # fmt: skip


if __name__ == "__main__":
    own, rest = sys.argv[1:], []
    if "--" in own:
        cut = own.index("--")
        own, rest = own[:cut], own[cut + 1 :]
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "report"])
    ap.add_argument("out")
    ap.add_argument("--budget", type=float, default=float("inf"), help="seconds after which the fit is stopped")
    args = ap.parse_args(own)
    if args.what == "run":
        run(Path(args.out), args.budget, rest)
    else:
        report(Path(args.out))
