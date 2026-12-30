"""The fits kept of a run, read back for the animation of its page (``Frames``).

A run keeps its fit at every temperature, one ``.npz`` each, beside ``scene.npz``: the truth's
levels, the data and the scales, so that a page can draw the fit over what it is fitting.
``Frames.frames`` reads every ``stride``-th of them, and the fit returned; ``Frames.scene``
gives what is drawn beneath: the truth and the data, with one two-dimensional view fixed for
the whole run: the plane itself in two dimensions, the data's top two principal directions
above.  Above two dimensions the projection is done here: the data, the truth and the atoms
of every frame are sent as their coordinates in that plane.  It is linear, so it commutes
with the gauge and with the composition of the levels, and it is what keeps a fit in many
dimensions drawable.

**Each level in its own plane.**  The plane of the data is that of the coarse levels: the
atoms of a fine level projected on it are noise.  So every level also carries ``o``, its
atoms in **that level's** plane, the top two principal directions of the truth's atoms there
(``Plane``), and for every atom of the fit its nearest atom of the truth ``n`` with the
distance ``e`` in the full space, in units of the least distance between two atoms of the
truth at that level.  The plane is a picture; ``e`` is the measurement.

**The gauge.**  The endpoints do not change when the atoms of a level are all shifted and the
level above takes the shift back.  Every set of levels sent, the truth and each frame, is
put in one gauge first (``Law.fixed``: every level but the coarsest centred), so that the
view by level compares like with like.  The tree and the endpoints do not depend on it.

**The affine rule.**  An atom ``(b, A)`` is one point of ``R^{d(1+d)}``, drawn and matched as
such in its level's plane.  The tree of prefixes and the endpoints are the maps applied along
every path, made here and sent as ``tree`` (the page composes shifts itself, which is wrong
for these); in the plane of the data an atom is shown at ``b + A x̄``, its move of the mean of
the states its level reads.

**The rule of fields** (``dyadic``).  An atom is the coordinates of its two fields one after
the other, ``(a, vec b)``: those of its logit ``f(x) = a · φ(x)`` and of its move
``v(x) = bᵀ ψ(x)``, on the features ``exp(−|x|²/2λ²) x^α / (λ^|α| √α!)`` cut at a few orders
(``Fields``).  It is one point of that space of coordinates, drawn and matched as such in its
level's plane.  The weight an atom is kept with is its mass ``π_j``, which is added to its
logit as ``log π_j``; a fit kept with atoms that weigh the same has none.  The tree and the
endpoints are made here as for the affine rule: a state ``x`` read by a level goes to
``x + s v_j(x)`` with the weight ``softmax_j f_j(x)``.  In the plane of the data an atom is
shown at its move of the mean of the states its level reads.  No gauge is taken: the
coordinates are the atom.

Nothing here uses JAX.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .store import Store

__all__ = ["Fields", "Frames", "Law", "Plane", "Tree"]

type Level = tuple[np.ndarray, np.ndarray]
"""``(weights, atoms)`` of a level."""

TREE_NODES = 20_000
"""The most prefixes of a level a ``Tree`` keeps, the heaviest.  It is not lowered to the
number of data: the truth and a fit do not have the same prefixes among their heaviest, and
a prefix of one whose match is left out of the other reads as not fitted."""
NEGLIGIBLE = 0.01
"""The part of the mass of a level its negligible atoms hold at most, the lightest of it: a
``Tree`` goes through the others only (in step with the page's ``NEGLIGIBLE``)."""
CACHE = 50_000
"""The frames kept read, by file; the oldest are dropped beyond it."""


class Law:
    """The levels of a truth or of a fit, as arrays."""

    @staticmethod
    def read(path: Path) -> list[Level]:
        """The levels of a file of the store, coarse to fine."""
        with np.load(path) as held:
            names = sorted(
                int(key[len("weights_") :]) for key in held.files if key.startswith("weights_")
            )
            return [
                (np.asarray(held[f"weights_{i}"], float), np.asarray(held[f"atoms_{i}"], float))
                for i in names
            ]

    @staticmethod
    def fixed(levels: list[Level], scales: list[float]) -> list[Level]:
        """``levels`` in the gauge of the page, every endpoint unchanged: from the finest
        level up, level ``l`` loses its weighted mean and level ``l − 1`` gains it, in its
        own units.  A level without mass is left alone."""
        out = [(np.asarray(w, float), np.asarray(a, float)) for w, a in levels]
        for level in range(len(out) - 1, 0, -1):
            w, atoms = out[level]
            if not np.sum(w) > 0.0:
                continue
            mean: np.ndarray = (w / np.sum(w)) @ atoms
            above_w, above = out[level - 1]
            out[level] = (w, atoms - mean)
            out[level - 1] = (above_w, above + scales[level] / scales[level - 1] * mean)
        return out

    @staticmethod
    def listed(weights: np.ndarray, atoms: np.ndarray) -> dict[str, Any]:
        """A level as the page takes it."""
        return {"w": np.asarray(weights, float).tolist(), "a": np.asarray(atoms, float).tolist()}


@dataclass(frozen=True)
class Plane:
    """The plane a level is drawn in, and the truth's atoms there to match against."""

    basis: np.ndarray
    """``(k, 2)``."""
    cover: float
    """The share of the spread of the truth's atoms about their mean that the plane holds."""
    sep: float
    """The least distance between two atoms of the truth (0 with fewer than two)."""
    atoms: np.ndarray
    """The truth's atoms with mass, ``(K, k)``."""

    @staticmethod
    def principal(points: np.ndarray) -> np.ndarray:
        """``(d, 2)``: the plane itself in two dimensions, else the top two principal
        directions of ``points`` (with zeros below rank two)."""
        d = points.shape[-1]
        if d <= 2:
            basis = np.zeros((d, 2))
            basis[:d, :d] = np.eye(d)
            return basis
        centred = points - points.mean(axis=0)
        if d > len(points):  # the top eigenvectors of the N × N Gram: the same plane
            _, vectors = np.linalg.eigh(centred @ centred.T)
            basis = centred.T @ vectors[:, ::-1][:, :2]
            norms = np.linalg.norm(basis, axis=0)
            basis = basis / np.where(norms > 0.0, norms, 1.0)
        else:
            _, _, turned = np.linalg.svd(centred, full_matrices=False)
            basis = turned[:2].T
        if basis.shape[1] < 2:
            basis = np.concatenate([basis, np.zeros((d, 2 - basis.shape[1]))], axis=1)
        return basis

    @classmethod
    def of(cls, weights: np.ndarray, atoms: np.ndarray) -> Plane:
        """The plane of a level of the truth, in its gauge."""
        kept = np.asarray(atoms, float)[np.asarray(weights) > 0.0]
        k = kept.shape[-1]
        if k <= 2 or len(kept) < 2:
            basis = np.zeros((k, 2))
            basis[: min(k, 2), : min(k, 2)] = np.eye(min(k, 2))
        else:
            basis = cls.principal(kept)
        centred = kept - kept.mean(axis=0) if len(kept) else kept
        total = float(np.sum(centred**2))
        cover = float(np.sum((centred @ basis) ** 2)) / total if total > 0.0 else 1.0
        sep = 0.0
        if len(kept) >= 2:
            squares = np.sum(kept**2, axis=1)
            apart = squares[:, None] + squares[None, :] - 2.0 * kept @ kept.T
            np.fill_diagonal(apart, np.inf)
            sep = float(np.sqrt(max(float(np.min(apart)), 0.0)))
        return cls(basis, cover, sep, kept)

    def matched(self, weights: np.ndarray, atoms: np.ndarray) -> dict[str, Any]:
        """A level in this plane (``o``) with, for every atom, its nearest atom of the truth
        ``n`` and the distance to it in the full space in units of ``sep`` (``e``); ``−1``
        and ``null`` for an atom without mass or of another dimension."""
        atoms = np.asarray(atoms, float)
        fits = atoms.shape[-1] == self.basis.shape[0]
        own = atoms @ self.basis if fits else np.zeros((len(atoms), 2))
        near = [-1] * len(atoms)
        error: list[float | None] = [None] * len(atoms)
        if len(self.atoms) and fits:
            apart = (
                np.sum(atoms**2, 1)[:, None]
                + np.sum(self.atoms**2, 1)[None, :]
                - 2.0 * atoms @ self.atoms.T
            )
            nearest = np.argmin(apart, axis=1)
            distance = np.linalg.norm(atoms - self.atoms[nearest], axis=1)
            unit = self.sep if self.sep > 0.0 else 1.0
            for i in np.flatnonzero(np.asarray(weights) > 0.0):
                near[i], error[i] = int(nearest[i]), float(distance[i] / unit)
        return {"o": own.tolist(), "n": near, "e": error}

    def measured(self) -> dict[str, Any]:
        """What the page says of the plane."""
        return {"cover": self.cover, "sep": self.sep}


@dataclass(frozen=True)
class Fields:
    """The features the fields of a run are sums of, and an atom read as its two fields."""

    length: float
    """``λ``."""
    d: int
    orders: int
    """The degrees the moves are cut at."""
    logit_orders: int
    """The degrees the logits are cut at."""

    @classmethod
    def read(cls, path: Path, d: int) -> Fields:
        """Those of the scene kept at ``path``, in ``d`` dimensions."""
        with np.load(path) as held:
            return cls(float(held["length"]), d, int(held["orders"]), int(held["logit_orders"]))

    def count(self, orders: int) -> int:
        """The features of ``orders`` orders."""
        return sum(math.comb(self.d + degree - 1, degree) for degree in range(orders))

    def features(self, states: np.ndarray, orders: int) -> np.ndarray:
        """``(n, F)``: every feature of ``orders`` orders at every one of ``states``
        ``(n, d)``, in the order ``dyadic.model.basis`` has them: by degree, and within a
        degree by the variables a monomial is the product of."""
        scaled = np.asarray(states, float) / self.length
        terms: list[np.ndarray] = []
        for degree in range(orders):
            every = list(itertools.combinations_with_replacement(range(self.d), degree))
            factors = np.asarray(every, int).reshape(len(every), degree)
            weights = np.asarray(
                [
                    1.0 / math.sqrt(math.prod(math.factorial(n) for n in Counter(one).values()))
                    for one in every
                ]
            )
            terms.append(np.prod(scaled[:, factors], axis=-1) * weights)
        envelope = np.exp(-0.5 * np.sum(scaled**2, axis=-1, keepdims=True))
        return envelope * np.concatenate(terms, axis=-1)

    def split(self, atoms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(a, b)`` of atoms kept as ``(a, vec b)``: ``(R, G)`` and ``(R, F, d)``."""
        atoms = np.asarray(atoms, float)
        wide = self.count(self.logit_orders)
        return atoms[:, :wide], atoms[:, wide:].reshape(len(atoms), -1, self.d)

    def shares(
        self, atoms: np.ndarray, states: np.ndarray, masses: np.ndarray | None = None
    ) -> np.ndarray:
        """The weight of every atom of ``atoms`` at every one of ``states``, ``(R, n)``:
        ``softmax_j (log π_j + f_j(x))`` with ``π = masses`` (one mass where none is given)."""
        raw = self.split(atoms)[0] @ self.features(states, self.logit_orders).T
        if masses is not None:
            raw = raw + np.log(np.asarray(masses, float))[:, None]
        raw = raw - raw.max(axis=0, keepdims=True)
        share = np.exp(raw)
        return share / share.sum(axis=0, keepdims=True)

    def moved(
        self, atoms: np.ndarray, states: np.ndarray, taken: np.ndarray, at: np.ndarray
    ) -> np.ndarray:
        """``(k, d)``: the move of the atom ``taken[i]`` at the state ``at[i]``, for every
        ``i``: of the pairs asked alone, not of every atom at every state."""
        features = self.features(states, self.orders)[at]
        return np.einsum("kfd,kf->kd", self.split(atoms)[1][taken], features)

    def read_at(
        self, atoms: np.ndarray, states: np.ndarray, masses: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """What the atoms ``atoms`` are at the states ``states``: the weight of every atom
        ``(R, n)`` (``shares``) and its move ``(R, n, d)``."""
        return self.shares(atoms, states, masses), np.einsum(
            "rfd,nf->rnd", self.split(atoms)[1], self.features(states, self.orders)
        )


@dataclass(frozen=True)
class Tree:
    """The prefixes of a law of affine rules or of fields, level by level."""

    levels: list[dict[str, np.ndarray]]
    """Per level: ``x`` the states after it ``(n, d)``, ``w`` the weights of their paths,
    ``par`` the place of each one's input state among the level above's (the start for level
    0), ``slot`` the atom taken, ``inc`` the input states of the level and ``inc_w`` their
    weights."""
    start: np.ndarray

    @staticmethod
    def split(atoms: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
        """``(b, A)`` of atoms kept as ``(b, vec A)``."""
        atoms = np.asarray(atoms, float)
        return atoms[..., :d], atoms[..., d:].reshape(*atoms.shape[:-1], d, d)

    @staticmethod
    def carrying(w: np.ndarray) -> np.ndarray:
        """The atoms of the weights ``w`` that are not negligible, by their places: the
        heaviest that hold all but ``NEGLIGIBLE`` of the mass, atoms of one weight together."""
        order = np.argsort(-w, kind="stable")
        held = np.cumsum(w[order])
        if not order.size or held[-1] <= 0.0:
            return np.flatnonzero(w > 0.0)
        last = int(np.count_nonzero(held < (1.0 - NEGLIGIBLE) * held[-1] * (1.0 - 1e-9)))
        return np.flatnonzero(w >= w[order[min(last, order.size - 1)]])

    @classmethod
    def of(
        cls,
        levels: list[Level],
        scales: list[float],
        start: np.ndarray,
        nodes: int,
        fields: Fields | None = None,
    ) -> Tree:
        """The tree of ``levels`` from ``start``, at most ``nodes`` prefixes a level: of
        affine rules, or with ``fields`` of atoms that are fields.  It goes through the
        atoms that carry weight (``carrying``): a path through a negligible atom would take
        the place of one that holds mass, and the weights of a level are shared among the
        atoms it goes through."""
        d = start.shape[0]
        states, weights = start[None, :], np.ones(1)
        out: list[dict[str, np.ndarray]] = []
        for level, (w, atoms) in enumerate(levels):
            alive = cls.carrying(np.asarray(w, float))
            # the weights of every (atom, state) first, then the moves of the heaviest alone
            if fields is not None:
                weight = fields.shares(atoms[alive], states, w[alive]) * weights[None, :]
            else:
                even = w[alive] / np.sum(w[alive]) if alive.size else w[alive]
                weight = even[:, None] * weights[None, :]
            order = np.argsort(-weight.reshape(-1), kind="stable")[:nodes]
            taken, at = np.unravel_index(order, weight.shape)
            if fields is not None:
                move = fields.moved(atoms[alive], states, taken, at)
            else:
                b, turn = cls.split(atoms[alive], d)
                move = b[taken] + np.einsum("kij,kj->ki", turn[taken], states[at])
            out.append(
                {
                    "x": states[at] + scales[level] * move,
                    "w": weight.reshape(-1)[order],
                    "par": at,
                    "slot": alive[taken],
                    "inc": states,
                    "inc_w": weights,
                }
            )
            states, weights = out[-1]["x"], out[-1]["w"]
        return cls(out, start)

    def means(self, levels: list[Level], scales: list[float]) -> list[Level]:
        """Per level ``(weights, b + A x̄)``, ``x̄`` the weighted mean of the input states of
        the level, in the gauge of shifts."""
        d = self.start.shape[0]
        out: list[Level] = []
        for (w, atoms), level in zip(levels, self.levels, strict=True):
            mean = (level["inc_w"] / np.sum(level["inc_w"])) @ level["inc"]
            b, turn = self.split(atoms, d)
            out.append((w, b + turn @ mean))
        return Law.fixed(out, scales)

    def moves(self, levels: list[Level], fields: Fields) -> list[Level]:
        """Per level ``(weights, v_j(x̄))`` of atoms that are fields: the move of every atom
        at ``x̄``, the weighted mean of the input states of the level."""
        out: list[Level] = []
        for (w, atoms), level in zip(levels, self.levels, strict=True):
            mean = (level["inc_w"] / np.sum(level["inc_w"])) @ level["inc"]
            out.append((w, fields.read_at(atoms, mean[None, :])[1][:, 0, :]))
        return out

    def shown(self, basis: np.ndarray, scales: list[float]) -> dict[str, Any]:
        """The page's ``tree``: ``start`` in the plane of the data, and per level ``xy`` the
        positions of its nodes one after another, ``p`` each node's place in the level
        above, ``w`` and ``s`` its atom.  Positions to ``10⁻⁴ s_l``, weights to four digits
        of the heaviest."""

        def places(resolution: float) -> int:
            return max(0, int(np.ceil(-np.log10(resolution)))) if resolution > 0.0 else 17

        levels: list[dict[str, Any]] = []
        for level, scale in zip(self.levels, scales, strict=True):
            w = level["w"]
            top = float(np.max(w)) if w.size else 1.0
            levels.append(
                {
                    "xy": np.round((level["x"] @ basis).reshape(-1), places(1e-4 * scale)).tolist(),
                    "p": level["par"].astype(int).tolist(),
                    "w": np.round(w, places(1e-4 * top)).tolist(),
                    "s": level["slot"].astype(int).tolist(),
                }
            )
        return {"start": (self.start @ basis).tolist(), "levels": levels}


class Frames:
    """The animation of the runs of a store."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self._truths: dict[tuple[str, float], dict[str, Any]] = {}
        self._shown: dict[tuple[str, float], dict[str, Any]] = {}

    # ------------------------------------------------------------------------ the truth
    def _truth(self, run_id: str) -> dict[str, Any]:
        """The scene of a run as the frames are compared with it, read once a file: the
        data, the scales, the truth in its gauge with the plane of every level, and the
        plane of the data; under the affine rule also the truth's tree."""
        path = self.store.folder(run_id) / "scene.npz"
        key = (str(path), path.stat().st_mtime)
        if key in self._truths:
            return self._truths[key]
        levels = Law.read(path)
        with np.load(path) as held:
            data = np.asarray(held["data"], float)
            scales = [float(scale) for scale in held["scales"]]
            group = str(held["group"])
        d = data.shape[-1]
        truth: dict[str, Any] = {"data": data, "scales": scales, "group": group, "d": d}
        truth["basis"] = Plane.principal(data if len(data) >= 2 else np.zeros((1, d)))
        nodes = TREE_NODES
        if group == "affine":
            start = np.zeros(d)  # CLAUDE.md §1: x_0 is the origin
            tree = Tree.of(levels, scales, start, nodes)
            truth |= {"levels": levels, "tree": tree, "means": tree.means(levels, scales)}
            truth["planes"] = [Plane.of(w, atoms) for w, atoms in levels]
        elif group == "fields":
            fields = Fields.read(path, d)
            tree = Tree.of(levels, scales, np.zeros(d), nodes, fields)
            truth |= {"levels": levels, "tree": tree, "fields": fields}
            truth["means"] = tree.moves(levels, fields)
            truth["planes"] = [Plane.of(w, atoms) for w, atoms in levels]
        else:
            truth["levels"] = Law.fixed(levels, scales)
            truth["planes"] = [Plane.of(w, atoms) for w, atoms in truth["levels"]]
        self._truths[key] = truth
        return truth

    def _fitted(self, run_id: str, truth: dict[str, Any]) -> int:
        """The levels of the fit: those of its first fit kept, else the truth's."""
        for row in self.store.snapshots(run_id):
            if row["path"].exists():
                return len(Law.read(row["path"]))
        return len(truth["levels"])

    def scene(self, run_id: str) -> dict[str, Any]:
        """What the animation draws beneath the fit: the truth and the data in the plane of
        the data, the scales, and the levels of the fit."""
        truth = self._truth(run_id)
        d, basis, planes = truth["d"], truth["basis"], truth["planes"]
        out: dict[str, Any] = {
            "scales": truth["scales"],
            "group": truth["group"],
            "levels": self._fitted(run_id, truth),
        }
        if truth["group"] in ("affine", "fields"):
            out["truth"] = self._affine(truth["levels"], truth["means"], truth, True)
            out["tree"] = truth["tree"].shown(basis, truth["scales"])
        else:
            flat = d > 2
            out["truth"] = [
                {
                    **Law.listed(w, atoms @ basis if flat else atoms),
                    **plane.matched(w, atoms),
                    **plane.measured(),
                }
                for (w, atoms), plane in zip(truth["levels"], planes, strict=True)
            ]
        if d > 2 or truth["group"] in ("affine", "fields"):  # sent in the plane of the data
            return {
                **out,
                "data": (truth["data"] @ basis).tolist(),
                "basis": np.eye(2).tolist(),
                "d": 2,
                "projected": d,
            }
        return {**out, "data": truth["data"].tolist(), "basis": basis.tolist(), "d": d}

    # ----------------------------------------------------------------------- the frames
    def frames(self, run_id: str, stride: int = 1, after: int = -1) -> list[dict[str, Any]]:
        """The fits kept past the ``after``-th, every ``stride``-th, and with ``after < 0``
        the fit returned last: ``{"seq", "t", "born", "levels": [{"w", "a", …}, …]}`` each."""
        stride = max(1, stride)
        truth = self._truth(run_id)
        rows = self.store.snapshots(run_id)
        kept = [row for row in rows if row["seq"] >= 0]
        final = [row for row in rows if row["seq"] < 0]
        out: list[dict[str, Any]] = []
        for place, row in enumerate(kept):
            if row["seq"] <= after or place % stride:
                continue
            frame = self._frame(row, truth)
            if frame is not None:
                out.append(frame)
        if final and after < 0:
            last = self._frame(final[0], truth)
            if last is not None:
                last["seq"] = kept[-1]["seq"] + 1 if kept else 0
                last["t"] = out[-1]["t"] if out else 0.0
                last["final"] = True
                out.append(last)
        return out

    def _frame(self, row: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any] | None:
        """One fit kept, in the gauge of the page and matched to the truth; ``None`` where
        its file is gone."""
        path: Path = row["path"]
        if not path.exists():
            return None
        key = (str(path), path.stat().st_mtime)
        if key not in self._shown:
            while len(self._shown) >= CACHE:
                self._shown.pop(next(iter(self._shown)))
            self._shown[key] = self._levels(Law.read(path), truth)
        # ``born``: no atom is added along a fit; the page asks for the word
        return {"seq": int(row["seq"]), "t": float(row["t"]), "born": False, **self._shown[key]}

    def _levels(self, levels: list[Level], truth: dict[str, Any]) -> dict[str, Any]:
        """The levels of a fit as a frame carries them, with their tree under the affine
        rule."""
        scales, basis, planes = truth["scales"], truth["basis"], truth["planes"]
        if truth["group"] in ("affine", "fields"):
            nodes = TREE_NODES
            fields: Fields | None = truth.get("fields")
            tree = Tree.of(levels, scales, np.zeros(truth["d"]), nodes, fields)
            means = tree.means(levels, scales) if fields is None else tree.moves(levels, fields)
            return {
                "levels": self._affine(levels, means, truth, False),
                "tree": tree.shown(basis, scales),
            }
        fixed = Law.fixed(levels, scales)
        flat = truth["d"] > 2
        return {
            "levels": [
                {
                    **Law.listed(w, atoms @ basis if flat else atoms),
                    **(planes[i].matched(w, atoms) if i < len(planes) else {}),
                }
                for i, (w, atoms) in enumerate(fixed)
            ]
        }

    @staticmethod
    def _affine(
        levels: list[Level], means: list[Level], truth: dict[str, Any], measured: bool
    ) -> list[dict[str, Any]]:
        """The levels of a law of affine rules or of fields as the page takes them: ``a``
        the mean move of every atom in the plane of the data, and the atom as one point of
        its coordinates, ``(b, vec A)`` or ``(a, vec b)``, matched to the truth's in its
        level's plane."""
        planes: list[Plane] = truth["planes"]
        out: list[dict[str, Any]] = []
        for level, ((w, atoms), (_, mean)) in enumerate(zip(levels, means, strict=True)):
            entry = Law.listed(w, mean @ truth["basis"])
            if level < len(planes):
                entry |= planes[level].matched(w, atoms)
                if measured:
                    entry |= planes[level].measured()
            out.append(entry)
        return out
