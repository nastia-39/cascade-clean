"""The loop at fixed ``t`` (ALGORITHM.md §6), cooling (§7) and the whole algorithm (§8)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from . import lists, moves
from .descent import descend
from .evidence import laplace, laplace_alive
from .model import State, caps, counts, every_path, grow, initial, packed


def affine() -> SimpleNamespace:
    """The functions of the affine rule (CLAUDE.md §1: ``φ(x; θ) = b + A x``) that the loop
    calls.  ``clean.shift.kit`` gives the same for the translation rule."""
    return SimpleNamespace(lists=lists, moves=moves, descend=descend, laplace=laplace, packed=packed, grow=grow, initial=initial,
                           laplace_alive=laplace_alive)  # fmt: skip


class Constants(NamedTuple):
    """Everything chosen and not derived (ALGORITHM.md §10; candidates for CLAUDE.md §6)."""

    tol: float = 1e-3
    """§10 "stopping tolerance of the descent": EM stops when a step lowers ``F_t`` by no more
    than this many nats."""
    max_steps: int = 20000
    """A cap on the EM steps of one descent, so that a descent ends.  Not in §10."""
    step: float = 1.0 / 8.0
    """§10 "the factor 1/8 in Δ log t" (§7.3)."""
    starts: int = 16
    """§10 "number of ghost starts per level" (§4.2)."""
    merged: float = 1e-2
    """§10 "when two atoms count as merged" (open, CLAUDE.md §3.5): their separation
    (``moves.separations``) is below ``merged · t``, a tenth of the kernel's width."""
    lost: float = 1.0
    """§10 "a weight as lost" (open, CLAUDE.md §3.5): the atom holds less than this many data.
    The test allows for rounding (``Fit.lost``), so that an atom of exactly this many data is
    not lost by the last digit of its weight."""
    ghost_tol: float = 1e-6
    """§4.2.2 "repeat to a fixed point": the climb stops when ``log g_l`` rises by less."""
    ghost_steps: int = 200
    """A cap on the steps of one climb.  Not in §10."""
    paths: int = 64
    """§9: the paths sampled per datum once the paths are no longer all enumerated."""
    every: int = 4096
    """§9: every path is enumerated while the arrays hold at most this many; beyond, lists."""
    seed: int = 0
    """Of the sampling of paths (§9)."""
    replace: bool = False
    """§9: the lists are drawn with replacement, the repeats merged (shorter lists where a
    datum is sure of its path; a path of small weight is then sometimes left out).  False:
    without replacement, so that few paths are always all listed."""
    keep: bool = False
    """§9, "a list is frozen during a descent": carried through the whole loop at fixed ``t``
    (the user's decision of 2026-12-02), so that the lists are part of the state and a state is
    only ever judged on the lists it keeps.  Nothing is drawn: a list is updated to the
    heaviest paths among its own and their neighbours (``lists.resample``, ``heaviest``).  A
    trial state whose lists are wider than ``paths`` (the twins of §9) is cut to its heaviest
    ``paths`` and descended again before it is judged, and if accepted it keeps those lists.
    Any other update of the lists is taken only if ``−log Z_t`` is not higher on them and no
    atom is lost or merged by it (``Fit.renewed``).  Every change within one loop then lowers
    the same number, so the loop cannot return to a state it has left.  False: the lists are
    drawn anew each round and after each accepted move."""
    fixed: bool = False
    """Numerical only (the user's request of 2026-12-02): arrays whose sizes do not follow the
    support, so that compiled code is not compiled again as atoms are created.  ``Fit``'s
    ``cap`` atoms per level from the first state, the unused ones masked; the paths on lists
    from the first state, in a table with room for every listed path (``lists.build``,
    ``room``); the evidence built at the arrays' size and factored on the coordinates in use
    (``evidence.laplace_alive``; the translation rule's evidence is on the arrays as they are
    and needs no such step).  No value of the algorithm changes.  A level that fills its slots
    still doubles them, and that is recorded."""
    group_room: int = 4096
    """``fixed``: room for the groups of rows that share their atoms from a level on
    (``model.shared``); a level whose groups do not fit sums by the other grouping."""
    piece_room: int = 1024
    """``fixed``: the least number of pieces the evidence cuts the rows into (``model.pieces``)."""
    fold: bool = False
    """What divides structure among the levels (open, CLAUDE.md §3.1): a move that writes two
    adjacent levels as one (``Fit.folds``; the user's decision of 2026-12-02, after a fit that
    put one level's structure on two and had no move to undo it).  Translation rule only."""
    at_once: bool = False
    """§4.3 changed (the user's question of 2026-12-04): a split or an insertion is judged at
    the proposed state, before any descent, by the formula of ``−log Z_t`` there, and the
    descent follows only if it is accepted.  The proposed state is not a fixed point of the
    descent, so the formula is not the Laplace value of §6 there, and the descent that follows
    lowers ``F_t`` but can raise ``−log Z_t``: the loop at fixed ``t`` then has no number that
    every change lowers.  Each such descent is recorded with the change it left (``after``),
    and a loop in which ``Fit.tripwire`` of them end higher than before the move stops the fit
    with an error (a tripwire against a loop that does not end, not part of the algorithm)."""
    every_split: bool = True
    """§4.4, within a level.  True: "the exact version", every split candidate of a level is
    descended and judged (the user's decision of 2026-11-30).  False: only the candidate of
    lowest ``ΔF_t^split``, as the section's ranking has it."""


class Eval(NamedTuple):
    nll: Array
    rest: float
    valid: bool


class Proposal(NamedTuple):
    kind: str
    level: int
    state: State
    slots: tuple[int, ...]
    """The atoms §4.3.2 looks at: the new atom, and for a split the half it came from."""
    note: dict


class Fit:
    def __init__(
        self, y: np.ndarray, scales: np.ndarray, sigma2: float, consts: Constants | None = None,
        log: str | None = None, cap: int = 8, sink: Callable[[dict, State | None], None] | None = None,
        elapsed: float = 0.0, kit: SimpleNamespace | None = None,
    ) -> None:  # fmt: skip
        self.k = kit if kit is not None else affine()  # the rule φ of CLAUDE.md §1
        self.y = jnp.asarray(y)
        self.dtype = self.y.dtype
        self.scales = jnp.asarray(scales, self.dtype)
        self.sigma2 = float(sigma2)
        self.c = consts = consts or Constants()
        self.n, self.d = y.shape
        # Numerical only: a weight is a sum of N responsibilities in the fit's precision, with a
        # relative rounding of at most N · eps.  The threshold is lowered by that much, so that
        # an atom holding exactly ``consts.lost`` data is on one side of it whatever the rounding.
        self.lost = consts.lost * (1.0 - self.n * float(jnp.finfo(self.dtype).eps))
        self.L = int(scales.shape[0])
        self.cap = cap
        # §7.3: Δ log t = (1/8) log(s_l² / s_{l+1}²); one level has no ratio, and the page's
        # s_l = 2^{-l} is used for it
        ratio = float(scales[0] / scales[1]) ** 2 if self.L > 1 else 4.0
        self.dlogt = consts.step * math.log(ratio)
        self.log_file = open(log, "a") if log else None  # noqa: SIM115
        self.sink = sink  # every log row, with the state for the rows that describe one
        self.rng = np.random.default_rng(consts.seed)
        self.key = jax.random.key(consts.seed)
        self.t0 = time.time() - elapsed  # a fit taken up again counts its earlier seconds
        self.stable: tuple[int, float] | None = None
        self.cands: tuple[int, float, list] | None = None
        self.descents = 0
        self.capped = 0
        self.tripwire = 100  # ``Constants.at_once``

    # --- bookkeeping ---------------------------------------------------------------------

    def record(self, state: State | None = None, **row: object) -> None:
        row["time"] = round(time.time() - self.t0, 1)
        if self.sink:
            self.sink(dict(row), state)
        if self.log_file:
            self.log_file.write(json.dumps(row) + "\n")
            self.log_file.flush()
        print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    def T(self, t: float) -> Array:
        return jnp.asarray(t, self.dtype)

    def draw(self) -> Array:
        self.key, sub = jax.random.split(self.key)
        return sub

    def roomy(self, state: State, t: float) -> State:
        """Room for one more atom on every level (a level's arrays double when it is full).
        When the arrays would hold more paths than are enumerated, each datum's list of paths
        is drawn from its responsibilities and the state continues on lists (§9)."""
        for lv, (k, c) in enumerate(zip(counts(state), caps(state), strict=True)):
            if k >= c:
                state = self.grown(state, lv, t)
        return state

    def in_slots(self, state: State) -> State:
        """``Constants.fixed``: the atoms of a state in arrays of at least ``cap`` slots per
        level, without its paths."""
        pad = [max(0, self.cap - c) for c in caps(state)]
        theta = tuple(jnp.pad(th, ((0, p), (0, 0), (0, 0))) for th, p in zip(state.theta, pad, strict=True))
        w = tuple(jnp.pad(v, (0, p)) for v, p in zip(state.w, pad, strict=True))
        on = tuple(jnp.pad(o, (0, p)) for o, p in zip(state.on, pad, strict=True))
        return State(theta, w, on, None)

    def grown(self, state: State, lv: int, t: float) -> State:
        """Twice the room on one level; the paths go on lists first if they would no longer
        all be enumerated (§9)."""
        if self.c.fixed:
            self.record(t=t, event="slots doubled", level=lv, K=counts(state), slots=2 * caps(state)[lv])
        if state.paths.idx is None and 2 * math.prod(caps(state)) > self.c.every:
            chains = self.k.lists.start(state, self.y, self.scales, self.T(t), self.draw(), self.c.paths, replace=self.c.replace, heaviest=self.c.keep)
            state = self.k.lists.with_chains(state, chains)
            self.record(t=t, event="lists", K=counts(state), per_datum=self.c.paths,
                        rows=int(np.asarray(state.paths.use).sum()))  # fmt: skip
        return self.k.grow(state, lv)

    def transfers(self, state: State, t: float) -> list[Proposal]:
        """Where one of two adjacent levels holds a single atom: the same endpoints with the
        atoms of the other level moved onto it (``moves.transferred``).  The level of an atom
        is otherwise fixed at its birth, when the pair it belongs to is still close together
        and the evidence reads it as fine structure; this lets the evidence decide again as the
        atoms move apart.  (Not in ALGORITHM.md: the user's decision of 2026-11-30.)"""
        out = []
        k = counts(state)
        for lv in range(self.L - 1):
            for up in (True, False):
                src, dst = (lv + 1, lv) if up else (lv, lv + 1)
                if k[dst] != 1 or k[src] < 2:
                    continue
                st = state
                while caps(st)[dst] < k[src]:
                    st = self.grown(st, dst, t)
                new = self.k.moves.transferred(st, np.asarray(self.scales), lv, up)
                out.append(Proposal("promote" if up else "demote", lv, new, (), {"atoms": k[src]}))
        return out

    def folds(self, state: State, t: float) -> list[Proposal]:
        """``Constants.fold``.  Where two adjacent levels both hold several atoms: the same
        endpoints with the first of them holding the pairs of their atoms that hold data, the
        later levels moved up by one and the last left with one atom (``moves.folded``).  A
        split is judged when its two halves are still close, and the evidence then reads the
        structure as belonging to a finer level; once the atoms have moved apart it can read
        the same endpoints otherwise, and no other move places them anew when both levels hold
        several atoms (``transfers`` covers one atom).  Judged like every move, by ``−log Z_t``.

        Not derived: a pair is kept if it holds at least ``lost`` data (the criterion of
        §4.3.2), before the descent and after it.  A limit on the cost and not a criterion: the fold is proposed only if every
        level has the slots for it as the arrays are, so that two levels that truly are a
        product of many atoms are not written out as one level of their pairs for a trial."""
        out: list[Proposal] = []
        if not self.c.fold:
            return out
        k, room = counts(state), caps(state)
        for lv in range(self.L - 1):
            if k[lv] < 2 or k[lv + 1] < 2:
                continue
            mass = np.asarray(self.k.moves.pair_mass(state, self.y, self.scales, self.T(t), level=lv), np.float64)
            keep = mass >= self.lost
            need = [*k[:lv], int(keep.sum()), *k[lv + 2 :], 1]
            if need[lv] < 1 or any(a > b for a, b in zip(need, room, strict=True)):
                continue
            new = self.k.moves.folded(state, np.asarray(self.scales), lv, mass, keep)
            while new is not None:
                # a pair can hold data only as long as its neighbours are where the product put
                # them: one that loses its data in the descent is removed, as ``mend`` does
                new, _ = self.descend(new, t)
                on = np.asarray(new.on[lv])
                w = np.where(on, np.asarray(new.w[lv]), np.inf)
                j = int(np.argmin(w))
                if on.sum() < 2 or not w[j] * self.n < self.lost:
                    break
                new = self.rehomed(self.k.moves.without(new, lv, j), lv, j, t)
            if new is not None:
                out.append(Proposal("fold", lv, new, (), {"pairs": need[lv], "atoms": counts(new)[lv]}))
        return out

    def refreshed(self, state: State, t: float) -> State:
        """§9: the lists drawn anew, one level at a time, and cut back to their size."""
        if state.paths.idx is None:
            return state
        return self.k.lists.resample(state, self.y, self.scales, self.T(t), self.draw(), self.c.paths, replace=self.c.replace, heaviest=self.c.keep)

    def rehomed(self, state: State, level: int, k: int, t: float) -> State:
        """After an atom of a level is removed: the lists are redrawn on that level, where
        the removed atom has no weight and is not drawn."""
        if state.paths.idx is None:
            return state
        width = int(state.paths.chains.shape[1])
        return self.k.lists.resample(state, self.y, self.scales, self.T(t), self.draw(), width, levels=(level,), replace=self.c.replace, heaviest=self.c.keep)

    # --- §3 and §2 -----------------------------------------------------------------------

    def descend(self, state: State, t: float) -> tuple[State, int]:
        out, _, steps, _ = self.k.descend(
            state, self.y, self.scales, self.T(t), self.T(self.c.tol), jnp.asarray(self.c.max_steps)
        )
        self.descents += 1
        self.capped += int(steps) >= self.c.max_steps
        return out, int(steps)

    def evaluate(self, state: State, t: float) -> Eval:
        if self.c.fixed and hasattr(self.k, "laplace_alive"):  # a rule whose evidence follows the support
            held = self.k.packed(state, room=self.cap, least=self.c.piece_room)
            nll, rest, valid = self.k.laplace_alive(held, self.y, self.scales, self.T(t))
        else:
            nll, rest, valid = self.k.laplace(self.k.packed(state), self.y, self.scales, self.T(t))
        return Eval(nll, float(rest), bool(valid))

    def difference(self, new: Eval, old: Eval) -> tuple[float, float]:
        """``−log Z_t`` of ``new`` minus that of ``old``: the data part summed per datum (§2),
        and the rest."""
        return float(jnp.sum(new.nll - old.nll)), new.rest - old.rest

    # --- §4.1, §4.2: candidates -----------------------------------------------------------

    def candidates(self, state: State, t: float) -> list[dict]:
        """Per level, the split candidate of lowest ``ΔF_t^split`` and the ghost of largest ``g_l``
        (§4.4, within a level), if any."""
        if self.cands is not None and self.cands[0] == id(state) and self.cands[1] == t:
            return self.cands[2]
        sp = self.k.moves.splits(state, self.y, self.scales, self.T(t))
        out = []
        for lv in range(self.L):
            entry: dict = {"split": None, "ghost": None, "m0": sp[lv].m0, "g": sp[lv].g}
            excess, gain = np.asarray(sp[lv].excess), np.asarray(sp[lv].gain)
            # μ > 2 d t² (§4.1), in order of ΔF_t^split (§4.4): the first is the level's proposal
            # by the ranking, all of them are proposals in the exact version
            entry["splits"] = [
                {
                    "k": int(k), "v": np.asarray(sp[lv].v[k]), "a": float(sp[lv].a[k]),
                    "excess": float(excess[k]), "mu": float(sp[lv].mu[k]), "gain": float(gain[k]),
                }
                for k in np.argsort(gain) if excess[k] > 0
            ]  # fmt: skip
            if entry["splits"]:
                entry["split"] = entry["splits"][0]
            gh = self.k.moves.ghosts(
                state, self.y, self.scales, self.T(t), self.T(self.c.ghost_tol),
                level=lv, starts=min(self.c.starts, self.n), max_steps=self.c.ghost_steps,
            )  # fmt: skip
            logg, near, eps = np.asarray(gh.logg), np.asarray(gh.near), np.asarray(gh.eps)
            ok = (logg > 0) & (near >= self.c.merged * t) & (eps > 0)  # §4.2.3
            if ok.any():
                g = int(np.argmax(np.where(ok, logg, -np.inf)))
                entry["ghost"] = {"theta": np.asarray(gh.theta[g]), "eps": float(eps[g]), "logg": float(logg[g])}
            out.append(entry)
        self.cands = (id(state), t, out)
        self._keep = state  # the id stays valid while the state is alive
        return out

    def has_candidate(self, state: State, t: float) -> bool:
        return any(e["split"] or e["ghost"] for e in self.candidates(state, t))

    def creations(self, state: State, t: float) -> list[Proposal]:
        listed = state.paths.idx is not None
        out = []
        for lv, entry in enumerate(self.candidates(state, t)):
            slot = self.k.moves.free_slot(state, lv)
            for s in entry["splits"] if self.c.every_split else entry["splits"][:1]:
                new = self.k.moves.with_split(state, lv, s["k"], slot, s["v"], s["a"])
                new = self.k.lists.twinned(new, lv, s["k"], slot) if listed else new
                note = {"atom": s["k"], "excess": s["excess"], "a": s["a"], "dF_split": s["gain"]}
                out.append(Proposal("split", lv, new, (slot, s["k"]), note))
            if entry["ghost"]:
                g = entry["ghost"]
                new = self.k.moves.with_ghost(state, lv, slot, g["theta"], g["eps"])
                new = self.k.lists.twinned(new, lv, None, slot) if listed else new
                out.append(Proposal("insert", lv, new, (slot,), {"logg": g["logg"], "eps": g["eps"]}))
        return out

    # --- §5: candidates -------------------------------------------------------------------

    def removals(self, state: State, t: float) -> list[Proposal]:
        out = []
        for lv in range(self.L):
            on = np.asarray(state.on[lv])
            if on.sum() < 2:
                continue
            w = np.where(on, np.asarray(state.w[lv]), np.inf)
            k = int(np.argmin(w))
            out.append(Proposal("remove", lv, self.rehomed(self.k.moves.without(state, lv, k), lv, k, t), (), {"atom": int(k), "points": float(w[k] * self.n)}))
            sep = np.asarray(self.k.moves.separations(state, self.scales, level=lv))
            a, b = np.unravel_index(int(np.argmin(sep)), sep.shape)
            out.append(Proposal("merge", lv, self.merged(state, lv, int(a), int(b)), (), {"atom": int(a), "sep_over_t": float(sep[a, b] / t)}))
        return out

    # --- §4.3, §4.4, §5: descent and acceptance ---------------------------------------------

    def best(self, proposals: list[Proposal], base: Eval, t: float) -> tuple[State, Eval] | None:
        """Try each proposal from the same state; keep the one with the lowest ``−log Z_t``
        if it is lower than before (§4.4, §5)."""
        won, won_delta = None, 0.0
        for p in proposals:
            at_once = self.c.at_once and p.kind in ("split", "insert")  # judged as proposed
            st, steps = (p.state, 0) if at_once else self.descend(p.state, t)
            whole = all(bool(jnp.all(jnp.isfinite(a))) for a in (*st.theta, *st.w))  # a descent can fail in float32
            if self.c.keep and whole and st.paths.idx is not None and int(st.paths.chains.shape[1]) > self.c.paths:
                # the state is judged on the lists it would keep (Constants.keep): its heaviest
                # paths on the level of the move, as many as a list holds
                st = self.k.lists.resample(st, self.y, self.scales, self.T(t), self.draw(), self.c.paths,
                                           levels=(p.level,), heaviest=True)  # fmt: skip
                if not at_once:
                    st, more = self.descend(st, t)
                    steps += more
            verdict = None
            # §4.3.2: the new atom lost its weight, or merged with another.  An atom of any
            # level that lost its weight in the trial counts too: the determinant is invalid
            # there (§2), the formula favours the atom of zero weight, and the fit otherwise
            # cycles between creating an atom that takes over another's data and removing the
            # one left empty
            least = min(float(np.asarray(w)[np.asarray(o)].min()) for w, o in zip(st.w, st.on, strict=True))
            if least * self.n < self.lost:
                verdict = "lost"
            elif p.slots:
                sep = np.asarray(self.k.moves.separations(st, self.scales, level=p.level))
                if sep[p.slots[0]].min() < self.c.merged * t:
                    verdict = "merged"
            row = {"t": t, "try": p.kind, "level": p.level, "K": counts(st), "steps": steps, **p.note}
            if verdict is None:
                ev = self.evaluate(st, t)
                d_nll, d_rest = self.difference(ev, base)
                delta = d_nll + d_rest
                row.update(d_nll=round(d_nll, 2), d_rest=round(d_rest, 2), delta=round(delta, 2))
                if not ev.valid:
                    verdict = "no determinant"
                elif not base.valid:
                    # the determinant of the present state does not exist (§5, reason); a
                    # removal that restores it is taken, a creation cannot be judged
                    removal = p.kind in ("remove", "merge")
                    verdict = "accepted" if removal else "unjudged"
                    delta = -math.inf if removal else delta
                else:
                    verdict = "lower" if delta < 0 else "refused"
                if verdict in ("lower", "accepted") and delta < won_delta:
                    won, won_delta = (st, ev), delta
            row["verdict"] = verdict
            self.record(**{k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
        return won

    def mend(self, state: State, t: float) -> State | None:
        """A state holding an atom that has lost its weight, or two merged atoms, is one where
        the determinant is invalid (§2, §5): the comparison of §5 cannot be made there, and
        the formula of §2, taken at face value, favours an atom of zero weight.  §4.3.2
        refuses such a state when a creation produces it; when the descent produces it, the
        atom is removed, or the pair made one, without a test.  (Not stated in ALGORITHM.md;
        the criteria are those of §4.3.2.)"""
        for lv in range(self.L):
            on = np.asarray(state.on[lv])
            if on.sum() < 2:
                continue
            w = np.where(on, np.asarray(state.w[lv]), np.inf)
            k = int(np.argmin(w))
            if w[k] * self.n < self.lost:
                self.record(t=t, forced="remove", level=lv, points=round(float(w[k] * self.n), 4))
                return self.rehomed(self.k.moves.without(state, lv, k), lv, k, t)
            sep = np.asarray(self.k.moves.separations(state, self.scales, level=lv))
            a, b = np.unravel_index(int(np.argmin(sep)), sep.shape)
            if sep[a, b] < self.c.merged * t:
                self.record(t=t, forced="merge", level=lv, sep_over_t=round(float(sep[a, b] / t), 5))
                return self.merged(state, lv, int(a), int(b))
        return None

    def broken(self, state: State, t: float) -> bool:
        """Whether ``mend`` would change the state: an atom has lost its weight, or two have
        merged."""
        for lv in range(self.L):
            on = np.asarray(state.on[lv])
            if on.sum() < 2:
                continue
            if np.where(on, np.asarray(state.w[lv]), np.inf).min() * self.n < self.lost:
                return True
            if np.asarray(self.k.moves.separations(state, self.scales, level=lv)).min() < self.c.merged * t:
                return True
        return False

    def renewed(self, state: State, base: Eval, t: float) -> tuple[State, Eval, int]:
        """``Constants.keep``: the lists of a descended state, updated if that is no loss.  The
        lists become the heaviest paths among their own and their neighbours (``refreshed``:
        at the state as it is this loses no listed mass), the state is descended on them and
        judged; the result is taken unless ``−log Z_t`` is higher than ``base`` (that of the
        state on the lists it has), or the determinant is lost, or an atom is lost or merged
        that was not before.  Returns the state, its evaluation and the steps descended."""
        if state.paths.idx is None:
            return state, base, 0
        new = self.refreshed(state, t)
        old_p, new_p = state.paths, new.paths
        if old_p.idx.shape == new_p.idx.shape and old_p.lab.shape == new_p.lab.shape and bool(
            jnp.all(old_p.idx == new_p.idx) & jnp.all(old_p.lab == new_p.lab) & jnp.all(old_p.use == new_p.use)
        ):
            return state, base, 0  # the same lists
        new, steps = self.descend(new, t)
        row: dict = {"t": t, "lists": "taken", "K": counts(new), "steps": steps, "rows": int(np.asarray(new.paths.use).sum())}
        ev = None
        if self.broken(new, t) and not self.broken(state, t):
            row["lists"] = "kept: an atom lost or merged"
        else:
            ev = self.evaluate(new, t)
            d_nll, d_rest = self.difference(ev, base)
            row.update(d_nll=round(d_nll, 3), d_rest=round(d_rest, 3), delta=round(d_nll + d_rest, 3))
            if base.valid and not ev.valid:
                row["lists"] = "kept: no determinant"
            elif base.valid and d_nll + d_rest > 0:
                row["lists"] = "kept: higher"
        self.record(**row)
        return (new, ev, steps) if row["lists"] == "taken" else (state, base, 0)

    def merged(self, state: State, level: int, a: int, b: int) -> State:
        new = self.k.moves.merged(state, level, a, b)
        return self.k.lists.moved(new, level, b, a) if state.paths.idx is not None else new

    # --- §6 --------------------------------------------------------------------------------

    def fixed(self, state: State, t: float) -> tuple[State, bool]:
        """The loop at fixed ``t``.  Returns the state, stable at ``t``, and whether any move
        was accepted.  A state already known to be stable at ``t`` is returned as it is: the
        loop is deterministic and would refuse the same proposals again."""
        if self.stable == (id(state), t):
            return state, False
        any_accepted = False
        higher = 0  # ``Constants.at_once``: accepted creations that ended no lower
        if self.c.keep:  # the lists the state has are kept unless their update is no loss
            state, steps = self.descend(self.roomy(state, t), t)
            base = self.evaluate(state, t)
            state, base, more = self.renewed(state, base, t)
            steps += more
        else:
            state, steps = self.descend(self.refreshed(self.roomy(state, t), t), t)
            base = self.evaluate(state, t)
        while True:
            self.record(state, t=t, K=counts(state), steps=steps, nll=round(float(jnp.sum(base.nll)), 2),
                        rest=round(base.rest, 2), valid=base.valid)  # fmt: skip
            mended = self.mend(state, t)
            if mended is not None:
                state, steps = self.descend(mended, t)
                base = self.evaluate(state, t)
                any_accepted = True
                continue
            won = self.best(self.creations(state, t), base, t)
            if won is not None and self.c.at_once:
                # judged as proposed: the descent of §4.3.1 comes now, and what it leaves is
                # recorded against the state before the move
                st, steps = self.descend(won[0], t)
                ev = self.evaluate(st, t)
                d_nll, d_rest = self.difference(ev, base)
                self.record(t=t, after="descent", K=counts(st), steps=steps, d_nll=round(d_nll, 2),
                            d_rest=round(d_rest, 2), delta=round(d_nll + d_rest, 2), valid=ev.valid)  # fmt: skip
                if not ev.valid or not d_nll + d_rest < 0:
                    higher += 1
                    if higher >= self.tripwire:
                        raise RuntimeError(f"at t = {t}: {higher} accepted creations ended no lower after their descent")
                won = (st, ev)
            if won is None:
                won = self.best(self.removals(state, t), base, t)
            if won is None:
                won = self.best(self.transfers(state, t) + self.folds(state, t), base, t)
            if won is None:
                break
            # the accepted state is already a fixed point of the descent (§4.3.1); on lists
            # (§9) they are drawn anew for it, and it is descended and judged on them
            state, base = won
            steps = 0
            any_accepted = True
            listed = state.paths.idx is not None
            state = self.roomy(state, t)
            if self.c.keep and listed:
                state, base, steps = self.renewed(state, base, t)
            elif state.paths.idx is not None:
                state, steps = self.descend(self.refreshed(state, t), t)
                base = self.evaluate(state, t)
        self.stable = (id(state), t)
        self._stable_state = state
        return state, any_accepted

    # --- §7 --------------------------------------------------------------------------------

    def start(self) -> tuple[State, float]:
        """§7.1."""
        cov = np.cov(np.asarray(self.y, dtype=np.float64).T)
        t = float(np.linalg.eigvalsh(np.atleast_2d(cov))[-1])
        if self.c.fixed:  # one atom per level in its slots, and the one path on every datum's list
            chains = np.full((self.n, self.c.paths, self.L), -1, np.int64)
            chains[:, 0, :] = 0
            one = self.in_slots(self.k.initial(self.L, self.d, 1, self.dtype))
            state = self.k.lists.with_chains(one, chains, room=self.c.group_room)
        else:
            state = self.k.initial(self.L, self.d, self.cap, self.dtype)
        while True:
            state, _ = self.descend(state, t)
            if not self.has_candidate(state, t):
                return state, t
            t *= math.exp(self.dlogt)

    def predict(self, state: State, t: float) -> float:
        """§7.2: with the fit frozen, the largest ``t`` not above the present one at which a
        candidate appears; ``0`` if there is none above ``σ²``."""
        if self.has_candidate(state, t):
            return t
        root = 0.0
        for lv, entry in enumerate(self.candidates(state, t)):
            r = self.k.moves.split_root(entry["m0"], entry["g"], state.on[lv], self.T(self.sigma2), self.T(t), self.d)
            root = max(root, float(r))
        tj = t * math.exp(-self.dlogt)
        while tj >= max(root, self.sigma2):  # the step lattice
            for lv in range(self.L):
                gh = self.k.moves.ghosts(
                    state, self.y, self.scales, self.T(tj), self.T(self.c.ghost_tol),
                    level=lv, starts=min(self.c.starts, self.n), max_steps=self.c.ghost_steps,
                )  # fmt: skip
                ok = (np.asarray(gh.logg) > 0) & (np.asarray(gh.near) >= self.c.merged * tj) & (np.asarray(gh.eps) > 0)
                if ok.any():
                    return tj
            tj *= math.exp(-self.dlogt)
        return root

    # --- §8 --------------------------------------------------------------------------------

    def stored(self, thetas: list[np.ndarray], weights: list[np.ndarray], t: float) -> State:
        """A state of an earlier fit from its stored arrays (atoms ``(cap_l, d, d+1)``, weights
        ``(cap_l,)`` that are zero off the support), to go on from at ``t``.  Bookkeeping, not
        the algorithm: the lists of §9 are not stored and are drawn anew (``lists.fresh``)."""
        theta = tuple(jnp.asarray(th, self.dtype) for th in thetas)
        w = tuple(jnp.asarray(v, self.dtype) for v in weights)
        on = tuple(v > 0 for v in w)
        cap = tuple(int(v.shape[0]) for v in w)
        if self.c.fixed:
            return self.k.lists.fresh(self.in_slots(State(theta, w, on, None)), self.y, self.scales, self.T(t), self.draw(),
                                      self.c.paths, self.c.tol, replace=self.c.replace, heaviest=self.c.keep,
                                      room=self.c.group_room)  # fmt: skip
        if math.prod(cap) <= self.c.every:
            return State(theta, w, on, every_path(cap))
        return self.k.lists.fresh(State(theta, w, on, None), self.y, self.scales, self.T(t), self.draw(), self.c.paths, self.c.tol,
                                  replace=self.c.replace, heaviest=self.c.keep)  # fmt: skip

    def run(self, resume: tuple[State, float] | None = None) -> State:
        """§8.  ``resume``: a state of an earlier fit and its ``t``; the loop at fixed ``t`` is
        entered there, as it was when the state was recorded."""
        if resume is None:
            state, t = self.start()
            self.record(event="start", t=t, K=counts(state))
        else:
            state, t = resume
            self.record(event="resume", t=t, K=counts(state))
            state, _ = self.fixed(state, t)
        done = False
        while not done:
            t_next = self.predict(state, t)
            self.record(event="predict", t=t, t_next=t_next, K=counts(state))
            if t_next < self.sigma2:
                break
            t = t_next
            while True:  # until a move is accepted
                state, accepted = self.fixed(state, t)
                if accepted:
                    break
                t *= math.exp(-self.dlogt)  # §7.3
                if t < self.sigma2:
                    done = True
                    break
        t = self.sigma2
        state, _ = self.fixed(state, t)
        self.record(event="end", t=t, K=counts(state), descents=self.descents, capped=self.capped)
        return state
