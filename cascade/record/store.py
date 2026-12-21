"""The fits kept (``Store``): one SQLite file and, beside it, a folder of arrays for every fit.

    runs/runs.db           the runs, their rows along the cooling, what they came to, and the
                           experiments that compare them
    runs/<id>/scene.npz    the scene: the data, the held-out data, the scales, the truth
    runs/<id>/NNNNNN.npz   the fit at the NNNNNN-th temperature
    runs/<id>/final.npz    the fit returned

A **run** is one fit: an id (eight hex digits), a name saying why it was made, its settings.
An **experiment** is a named comparison of runs: a slug, a title, a question, notes and a
conclusion; a run may be in several, with a label in each.

A level is kept as ``weights_<l>`` ``(Q,)`` and ``atoms_<l>`` ``(Q, d)``, or under the affine
rule ``(Q, d (1 + d))``: ``(b, vec A)`` row by row.

Bookkeeping only: nothing here enters a fit.  ``cascade.log`` writes, ``dashboard.py`` reads;
the database is opened for one piece of work at a time, so the two do not hold each other up.
"""

from __future__ import annotations

import json
import math
import re
import secrets
import shutil
import sqlite3
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .labels import method_label, scene_label

__all__ = ["Arrays", "Store"]

type Arrays = dict[str, npt.NDArray[Any]]

TABLES = """
CREATE TABLE IF NOT EXISTS runs (
    id       TEXT PRIMARY KEY,         -- eight random hex digits
    name     TEXT NOT NULL,            -- why the fit was made
    params   TEXT NOT NULL,            -- JSON: the settings of fit.py
    seed     INTEGER NOT NULL,
    status   TEXT NOT NULL,            -- running | done | failed
    created  REAL NOT NULL,
    finished REAL,
    elapsed  REAL,                     -- seconds
    error    TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    run_id   TEXT NOT NULL REFERENCES runs(id),
    seq      INTEGER NOT NULL,         -- the step the row was kept at, from 1
    t        REAL NOT NULL,
    nll      REAL,                     -- −ℓ(t)/N on the data
    alive    TEXT NOT NULL,            -- JSON: the atoms of every level
    eval_nll REAL,                     -- −ℓ/N on the held-out data
    eval_target_nll REAL,              -- the same for the truth
    d_t      REAL,                     -- D_t: KL of the data from the fit, both blurred to t
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS trace (
    run_id    TEXT NOT NULL REFERENCES runs(id),
    seq       INTEGER NOT NULL,        -- the step, from 1: every one of the fit
    t         REAL NOT NULL,
    nll       REAL,                    -- −ℓ(t)/N on the data
    potential REAL,                    -- F, what the step descends
    PRIMARY KEY (run_id, seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS results (
    run_id      TEXT NOT NULL REFERENCES runs(id),
    level       INTEGER NOT NULL,      -- −1: the endpoint law
    alive       INTEGER NOT NULL,
    truth_atoms INTEGER NOT NULL,
    kl          REAL,                  -- KL(truth ‖ fit), held-out, nats a datum (endpoint row)
    kl_se       REAL,
    w2          REAL,                  -- the transport distance of the two endpoint laws
    w2_floor    REAL,                  -- the same for the truth with weights counted from data
    PRIMARY KEY (run_id, level)
);
CREATE TABLE IF NOT EXISTS experiments (
    id         TEXT PRIMARY KEY,
    slug       TEXT NOT NULL UNIQUE,   -- for addresses and the shell: [a-z0-9-]
    title      TEXT NOT NULL,
    question   TEXT NOT NULL DEFAULT '',
    notes      TEXT NOT NULL DEFAULT '',
    conclusion TEXT NOT NULL DEFAULT '',
    created    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS experiment_runs (
    experiment_id TEXT NOT NULL REFERENCES experiments(id),
    run_id        TEXT NOT NULL REFERENCES runs(id),
    label         TEXT NOT NULL DEFAULT '',  -- the run's name in this comparison
    position      INTEGER NOT NULL,
    PRIMARY KEY (experiment_id, run_id)
);
CREATE TABLE IF NOT EXISTS chains (
    id       TEXT PRIMARY KEY,         -- eight random hex digits
    name     TEXT NOT NULL,            -- why the chain was made
    params   TEXT NOT NULL,            -- JSON: the settings of chain.py
    status   TEXT NOT NULL,            -- running | done | failed | stopped
    created  REAL NOT NULL,
    finished REAL,
    error    TEXT
);
CREATE TABLE IF NOT EXISTS links (
    chain_id TEXT NOT NULL REFERENCES chains(id),
    position INTEGER NOT NULL,         -- from 0: the fits before it on its way from the first
    run_id   TEXT NOT NULL REFERENCES runs(id),
    from_run TEXT REFERENCES runs(id), -- the fit it starts from a point of; none for the first
    from_seq INTEGER,                  -- the step of that fit the point was kept at
    t_start  REAL NOT NULL,            -- the temperature it starts at
    before   TEXT NOT NULL,            -- JSON: the atoms of every level of that point
    after    TEXT NOT NULL,            -- JSON: the same once those that are one were made one
    PRIMARY KEY (chain_id, run_id)     -- a tree has several fits at a position
);
CREATE TABLE IF NOT EXISTS scheduled (
    id       TEXT PRIMARY KEY,         -- eight random hex digits
    chain_id TEXT NOT NULL REFERENCES chains(id),
    from_run TEXT NOT NULL REFERENCES runs(id),  -- the fit it is to start from a point of
    from_seq INTEGER NOT NULL,         -- the step of that fit the point was kept at
    position INTEGER NOT NULL,         -- its place in the chain: one more than that fit's
    t        REAL NOT NULL,            -- the temperature of that step
    created  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS ui (
    key   TEXT PRIMARY KEY,            -- e.g. 'index.columns'
    value TEXT NOT NULL                -- JSON
);
"""

SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")

_DIM = "MAX(1, COALESCE(json_extract(e.params, '$.d'), 1))"
_BEST = (
    "FROM steps s WHERE s.run_id = e.id AND s.eval_nll IS NOT NULL ORDER BY s.eval_nll, s.seq"
    " LIMIT 1"
)
SORT_KEYS: dict[str, str] = {
    "id": "e.id",
    "name": "LOWER(e.name)",
    "added": "e.created",
    "status": "LOWER(e.status)",
    "seed": "e.seed",
    "elapsed": "e.elapsed",
    "endpoint": f"(SELECT r.kl FROM results r WHERE r.run_id = e.id AND r.level = -1) / {_DIM}",
    "transport": "(SELECT r.w2 / r.w2_floor FROM results r WHERE r.run_id = e.id AND r.level = -1)",
    "train": (
        f"COALESCE((SELECT s.nll {_BEST}), (SELECT s.nll FROM steps s WHERE s.run_id = e.id"
        f" ORDER BY s.seq DESC LIMIT 1)) / {_DIM}"
    ),
    "eval": f"(SELECT s.eval_nll {_BEST}) / {_DIM}",
    "target": f"(SELECT s.eval_target_nll {_BEST}) / {_DIM}",
}
"""The columns of the index sorted in the database, each by its expression."""
LABELLED = {"scene": scene_label, "method": method_label}
"""The columns of the index whose text is made from the settings: sorted here."""
_COUNTED = (
    "SELECT x.*, (SELECT COUNT(*) FROM experiment_runs m WHERE m.experiment_id = x.id)"
    " AS runs FROM experiments x"
)


def _finite(value: float | None) -> float | None:
    """SQLite has no ``inf`` or ``nan``: they are kept as NULL."""
    return value if value is not None and value == value and abs(value) != float("inf") else None


def _run(row: sqlite3.Row) -> dict[str, Any]:
    """A row of ``runs``, its settings read."""
    held = dict(row)
    held.pop("sort_key", None)
    held["params"] = json.loads(held["params"])
    return held


class Store:
    """The fits kept under one folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "runs.db"
        root.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            db.executescript(TABLES)
            kept = {row["name"] for row in db.execute("PRAGMA table_info(steps)")}
            if "d_t" not in kept:  # a store made before D_t was kept
                db.execute("ALTER TABLE steps ADD COLUMN d_t REAL")
            keyed = {row["name"] for row in db.execute("PRAGMA table_info(links)") if row["pk"]}
            if "run_id" not in keyed:  # a store made when a chain had one fit at a position
                db.execute("ALTER TABLE links RENAME TO links_before")
                db.executescript(TABLES)
                db.execute("INSERT INTO links SELECT * FROM links_before")
                db.execute("DROP TABLE links_before")

    @contextmanager
    def _open(self) -> Generator[sqlite3.Connection]:
        """The database opened for one piece of work, kept on leaving it and closed.  One
        connection is not held for the life of the store: the dashboard answers every
        request on a thread of its own, and a connection stays with the thread it was
        opened on."""
        db = sqlite3.connect(self.path, timeout=30.0)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @classmethod
    def default(cls) -> Store:
        """``runs/`` of the repository this file is in."""
        return cls(Path(__file__).resolve().parents[2] / "runs")

    def folder(self, run_id: str) -> Path:
        """The folder of the arrays of a run."""
        return self.root / run_id

    def _save(self, run_id: str, file: str, arrays: Arrays) -> None:
        saved: Any = np.savez  # typed with ``allow_pickle`` among the arrays
        saved(self.folder(run_id) / f"{file}.npz", **arrays)

    # ------------------------------------------------------------------------- written
    def begin(
        self,
        name: str,
        params: dict[str, Any],
        scene: Arrays,
        experiment: str | None = None,
        label: str = "",
    ) -> str:
        """A fit begun: its row, ``running``, and its folder with the scene; its id.  With
        ``experiment`` (a slug) it is put in that experiment as ``label``; an experiment
        there is none of is made, to be given its title and question on its page."""
        created = time.time()
        while True:
            run_id = secrets.token_hex(4)
            try:
                with self._open() as db:
                    db.execute(
                        "INSERT INTO runs (id, name, params, seed, status, created)"
                        " VALUES (?, ?, ?, ?, 'running', ?)",
                        (run_id, name, json.dumps(params), int(params.get("seed", 0)), created),
                    )
            except sqlite3.IntegrityError:  # the id is taken: another
                continue
            break
        self.folder(run_id).mkdir(parents=True)
        self._save(run_id, "scene", scene)
        if experiment:
            if self.experiment(experiment) is None:
                self.create_experiment(experiment, experiment)
            self.add_to_experiment(experiment, run_id, label)
        return run_id

    def step(
        self,
        run_id: str,
        seq: int,
        t: float,
        nll: float,
        alive: list[int],
        held: float | None,
        held_truth: float | None,
        atoms: Arrays,
        resolved: float | None = None,
    ) -> None:
        """The ``seq``-th temperature of a fit: ``−ℓ(t)/N`` on the data, the atoms of every
        level, ``−ℓ/N`` on the held-out data for the fit and for the truth, the fit there,
        and ``D_t`` of it (``resolved``) where it was told."""
        self._save(run_id, f"{seq:06d}", atoms)
        row = (
            run_id,
            seq,
            t,
            _finite(nll),
            json.dumps(alive),
            _finite(held),
            _finite(held_truth),
            _finite(resolved),
        )
        with self._open() as db:
            db.execute(
                "INSERT OR REPLACE INTO steps (run_id, seq, t, nll, alive, eval_nll,"
                " eval_target_nll, d_t) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )

    def finish(
        self,
        run_id: str,
        seconds: float,
        levels: list[tuple[int, int]],
        kl: float,
        kl_se: float,
        transport: tuple[float, float] | None,
        atoms: Arrays,
    ) -> None:
        """The fit ended: the fit returned, per level its atoms and the truth's
        (``levels``), the divergence from the truth with its standard error, and the
        transport distance with its floor where it was scored."""
        self._save(run_id, "final", atoms)
        fitted = int(np.prod([kept for kept, _ in levels]))
        true = int(np.prod([its for _, its in levels]))
        w2, floor = transport or (None, None)
        rows: list[tuple[Any, ...]] = [
            (run_id, level, kept, its, None, None, None, None)
            for level, (kept, its) in enumerate(levels)
        ]
        end = (_finite(kl), _finite(kl_se), _finite(w2), _finite(floor))
        rows.append((run_id, -1, fitted, true, *end))
        with self._open() as db:
            db.executemany("INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        self._close(run_id, seconds, None)

    def failed(self, run_id: str, seconds: float, error: str) -> None:
        """The fit stopped by ``error``: it does not stay ``running``."""
        self._close(run_id, seconds, error)

    def stopped(self, run_id: str, seconds: float) -> None:
        """The fit stopped by whoever ran it: no failure, and it does not stay ``running``."""
        self._close(run_id, seconds, None, "stopped")

    def _close(
        self, run_id: str, seconds: float, error: str | None, status: str | None = None
    ) -> None:
        with self._open() as db:
            db.execute(
                "UPDATE runs SET status = ?, finished = ?, elapsed = ?, error = ? WHERE id = ?",
                (status or ("failed" if error else "done"), time.time(), seconds, error, run_id),
            )

    def delete(self, run_id: str) -> bool:
        """A run gone with all that was kept of it: its rows, its places in experiments and
        its folder.  ``False`` where there is no such run."""
        if self.run(run_id) is None:
            return False
        with self._open() as db:
            for table in ("steps", "trace", "results", "experiment_runs"):
                db.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))  # noqa: S608
            db.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        shutil.rmtree(self.folder(run_id), ignore_errors=True)
        return True

    # ---------------------------------------------------------------------------- read
    def runs(self) -> list[dict[str, Any]]:
        """Every run, the latest first."""
        with self._open() as db:
            rows = db.execute("SELECT * FROM runs ORDER BY created DESC, id").fetchall()
        return [_run(row) for row in rows]

    def runs_page(
        self, sort: str = "added", descending: bool = True, offset: int = 0, limit: int | None = 25
    ) -> tuple[list[dict[str, Any]], int]:
        """One page of the runs in the order of the index's column ``sort`` (anything not a
        column: ``added``), and how many runs there are.  Blanks come last either way; ties
        fall back on the latest first.  ``limit = None``: every run from ``offset`` on."""
        with self._open() as db:
            (total,) = db.execute("SELECT COUNT(*) FROM runs").fetchone()
            if sort in LABELLED:
                rows = db.execute("SELECT e.* FROM runs e").fetchall()
            else:
                key = SORT_KEYS.get(sort, SORT_KEYS["added"])
                direction = "DESC" if descending else "ASC"
                page = "" if limit is None else " LIMIT ? OFFSET ?"
                rows = db.execute(
                    f"SELECT e.*, {key} AS sort_key FROM runs e"  # noqa: S608 — a fixed key
                    f" ORDER BY sort_key IS NULL, sort_key {direction}, e.created DESC, e.id{page}",
                    [] if limit is None else [limit, offset],
                ).fetchall()
        if sort not in LABELLED:
            return [_run(row) for row in rows], total
        label = LABELLED[sort]
        read = sorted((_run(row) for row in rows), key=lambda run: (-run["created"], run["id"]))
        labelled = sorted(
            (run for run in read if label(run["params"])),
            key=lambda run: label(run["params"]).lower(),
            reverse=descending,
        )
        ordered = labelled + [run for run in read if not label(run["params"])]
        return ordered[offset : None if limit is None else offset + limit], total

    def run(self, run_id: str) -> dict[str, Any] | None:
        """One run, or ``None``."""
        with self._open() as db:
            row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return None if row is None else _run(row)

    def fitted_scales(self, run_id: str) -> list[float] | None:
        """The scales of the cascade the run fitted: one for every level where it was fitted
        with none (``no_scales``), else those of its scene; ``None`` where they were not
        kept.  What the atoms of its fits kept are multiplied by to move a state."""
        run = self.run(run_id)
        if run is None or "scales" not in run["params"]:
            return None
        params = run["params"]
        scales = [float(scale) for scale in params["scales"]]
        levels = max(len(scales), int(params.get("levels") or 0))
        return [1.0] * levels if params.get("no_scales") else scales

    def traced(
        self,
        run_id: str,
        seq: npt.NDArray[Any],
        t: npt.NDArray[Any],
        nll: npt.NDArray[Any],
        potential: npt.NDArray[Any],
    ) -> None:
        """Steps of a fit one after another, a place of every array each: the temperature,
        ``−ℓ(t)/N`` on the data and the potential of every one, kept in one batch."""
        rows = [
            (run_id, int(step), *(float(v) if math.isfinite(v) else None for v in values))
            for step, *values in zip(seq, t, nll, potential, strict=True)
        ]
        with self._open() as db:
            db.executemany("INSERT OR REPLACE INTO trace VALUES (?, ?, ?, ?, ?)", rows)

    def trace(
        self, run_id: str, most: int = 2000, span: tuple[int, int] | None = None
    ) -> list[dict[str, Any]]:
        """Every step of a run, hot to cold, or those from ``span[0]`` to ``span[1]``; one
        in so many where they are more than ``most``, the last among them."""
        first, last = span or (0, 2**62)
        with self._open() as db:
            (count,) = db.execute(
                "SELECT COUNT(*) FROM trace WHERE run_id = ? AND seq BETWEEN ? AND ?",
                (run_id, first, last),
            ).fetchone()
            stride = max(1, -(-count // most))
            rows = db.execute(
                "SELECT seq, t, nll, potential FROM trace WHERE run_id = ?1"
                " AND seq BETWEEN ?3 AND ?4 AND (seq % ?2 = 0 OR seq = (SELECT MAX(seq)"
                " FROM trace WHERE run_id = ?1 AND seq BETWEEN ?3 AND ?4))"
                " ORDER BY seq",
                (run_id, stride, first, last),
            ).fetchall()
        return [dict(row) for row in rows]

    def steps(self, run_id: str, after: int = -1) -> list[dict[str, Any]]:
        """The rows of the temperatures of a run past the ``after``-th, hot to cold."""
        with self._open() as db:
            rows = db.execute(
                "SELECT * FROM steps WHERE run_id = ? AND seq > ? ORDER BY seq", (run_id, after)
            ).fetchall()
        return [{**dict(row), "alive": json.loads(row["alive"])} for row in rows]

    def snapshots(self, run_id: str) -> list[dict[str, Any]]:
        """The fits kept of a run, hot to cold: ``{"seq", "t", "path"}`` each, the fit
        returned last as ``seq = −1``."""
        folder = self.folder(run_id)
        with self._open() as db:
            rows = db.execute(
                "SELECT seq, t FROM steps WHERE run_id = ? ORDER BY seq", (run_id,)
            ).fetchall()
        kept: list[dict[str, Any]] = [
            {"seq": int(row["seq"]), "t": float(row["t"]), "path": folder / f"{row['seq']:06d}.npz"}
            for row in rows
        ]
        final = folder / "final.npz"
        return kept + ([{"seq": -1, "t": 0.0, "path": final}] if final.exists() else [])

    def results(self, run_id: str) -> list[dict[str, Any]]:
        """What a run came to: the endpoint law's row (``level = −1``), then one per level."""
        with self._open() as db:
            rows = db.execute(
                "SELECT * FROM results WHERE run_id = ? ORDER BY level", (run_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def nll_summary(self, run_id: str) -> dict[str, Any] | None:
        """``−ℓ/N`` of a run on the data, on the held-out data and for the truth there, read
        off one row so that they share ``t``: the row of the best held-out score, with the
        last scored row and the count; without held-out scores the last row's ``−ℓ/N`` on the
        data alone.  ``None`` for a run with no rows."""
        q = "SELECT t, nll, eval_nll, eval_target_nll FROM steps WHERE run_id = ?"
        scored = " AND eval_nll IS NOT NULL ORDER BY "
        with self._open() as db:
            best = db.execute(q + scored + "eval_nll, seq LIMIT 1", (run_id,)).fetchone()
            if best is None:
                last = db.execute(q + " ORDER BY seq DESC LIMIT 1", (run_id,)).fetchone()
                return (
                    None if last is None else {"t": last["t"], "train": last["nll"], "eval": None}
                )
            last = db.execute(q + scored + "seq DESC LIMIT 1", (run_id,)).fetchone()
            (count,) = db.execute(
                "SELECT COUNT(eval_nll) FROM steps WHERE run_id = ?", (run_id,)
            ).fetchone()
        return {
            "t": best["t"],
            "train": best["nll"],
            "eval": best["eval_nll"],
            "target": best["eval_target_nll"],
            "last_t": last["t"],
            "last_train": last["nll"],
            "last_eval": last["eval_nll"],
            "scores": count,
        }

    # --------------------------------------------------------------------------- chains
    def chain_begun(self, name: str, params: dict[str, Any]) -> str:
        """A chain of fits begun, ``running``: its id."""
        chain_id = secrets.token_hex(4)
        with self._open() as db:
            db.execute(
                "INSERT INTO chains (id, name, params, status, created)"
                " VALUES (?, ?, ?, 'running', ?)",
                (chain_id, name, json.dumps(params), time.time()),
            )
        return chain_id

    def link(
        self,
        chain_id: str,
        position: int,
        run_id: str,
        t_start: float,
        source: tuple[str, int] | None = None,
        before: list[int] | None = None,
        after: list[int] | None = None,
    ) -> None:
        """A fit of a chain at ``position`` is the run ``run_id``, begun at ``t_start`` from
        the point the run ``source[0]`` kept at its step ``source[1]``, whose levels had
        ``before`` atoms and, those that are one made one, ``after``.  The first fit of a
        chain has no source."""
        from_run, from_seq = source or (None, None)
        row = (
            chain_id,
            position,
            run_id,
            from_run,
            from_seq,
            t_start,
            json.dumps(before or []),
            json.dumps(after or []),
        )
        with self._open() as db:
            db.execute("INSERT OR REPLACE INTO links VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)

    def chain_ended(self, chain_id: str, error: str | None = None, stopped: bool = False) -> None:
        """The chain is over: ``done``, ``failed`` by ``error``, or ``stopped`` by whoever
        ran it."""
        status = "stopped" if stopped else "failed" if error else "done"
        with self._open() as db:
            db.execute(
                "UPDATE chains SET status = ?, finished = ?, error = ? WHERE id = ?",
                (status, time.time(), None if stopped else error, chain_id),
            )

    def chain_resumed(self, chain_id: str) -> None:
        """A chain that was over is ``running`` again: fits are being added to it."""
        with self._open() as db:
            db.execute(
                "UPDATE chains SET status = 'running', finished = NULL, error = NULL WHERE id = ?",
                (chain_id,),
            )

    def schedule(self, run_id: str, seq: int) -> str:
        """A fit of a level more scheduled, to start from the point the fit ``run_id`` of a
        chain kept at its step ``seq`` (``cascade.scheduled`` makes it): its id.  Refused
        where the run is no fit of a chain or kept no point there."""
        link = self.link_of(run_id)
        if link is None:
            raise ValueError(f"the run {run_id} is no fit of a chain")
        if not (self.folder(run_id) / f"{seq:06d}.npz").is_file():
            raise ValueError(f"the run {run_id} kept no point at step {seq}")
        scheduled_id = secrets.token_hex(4)
        with self._open() as db:
            row = db.execute(
                "SELECT t FROM steps WHERE run_id = ? AND seq = ?", (run_id, seq)
            ).fetchone()
            if row is None:
                raise ValueError(f"the run {run_id} kept no point at step {seq}")
            db.execute(
                "INSERT INTO scheduled VALUES (?, ?, ?, ?, ?, ?, ?)",
                (scheduled_id, link["chain_id"], run_id, seq, link["position"] + 1, row["t"],
                 time.time()),
            )  # fmt: skip
        return scheduled_id

    def scheduled(self) -> list[dict[str, Any]]:
        """The fits scheduled and not begun, the oldest first."""
        with self._open() as db:
            rows = db.execute("SELECT * FROM scheduled ORDER BY created, id").fetchall()
        return [dict(row) for row in rows]

    def unschedule(self, scheduled_id: str) -> None:
        """A fit scheduled is so no more: it is being begun, or is not wanted."""
        with self._open() as db:
            db.execute("DELETE FROM scheduled WHERE id = ?", (scheduled_id,))

    def kept(self, run_id: str, seq: int) -> dict[str, npt.NDArray[Any]]:
        """The arrays kept with the step ``seq`` of a run: the point it left."""
        with np.load(self.folder(run_id) / f"{seq:06d}.npz") as arrays:
            return {name: arrays[name] for name in arrays.files}

    def chains(self) -> list[dict[str, Any]]:
        """Every chain, the latest first, its settings read."""
        with self._open() as db:
            rows = db.execute("SELECT * FROM chains ORDER BY created DESC, id").fetchall()
        return [{**dict(row), "params": json.loads(row["params"])} for row in rows]

    def chain(self, chain_id: str) -> dict[str, Any] | None:
        """One chain, or ``None``."""
        found = [chain for chain in self.chains() if chain["id"] == chain_id]
        return found[0] if found else None

    def links(self, chain_id: str) -> list[dict[str, Any]]:
        """The fits of a chain, the first first."""
        with self._open() as db:
            rows = db.execute(
                "SELECT * FROM links WHERE chain_id = ? ORDER BY position, rowid", (chain_id,)
            ).fetchall()
        return [
            {**dict(row), "before": json.loads(row["before"]), "after": json.loads(row["after"])}
            for row in rows
        ]

    def link_of(self, run_id: str) -> dict[str, Any] | None:
        """The chain a run is a fit of and its place there, or ``None``."""
        with self._open() as db:
            row = db.execute(
                "SELECT chain_id, position FROM links WHERE run_id = ?", (run_id,)
            ).fetchone()
        return None if row is None else dict(row)

    def ends(self) -> dict[str, dict[str, Any]]:
        """Where every run stands, by its id: the last row kept of it (``steps``, ``t``,
        ``nll``), its last held-out score with that of the truth (``eval_nll``,
        ``eval_target_nll``, and ``d_t``), and what it came to where it has ended (``kl``,
        ``kl_se``,
        ``w2``, ``w2_floor``).  ``None`` for what a run has not."""
        last = "(SELECT MAX(seq) FROM steps WHERE run_id = e.id"
        with self._open() as db:
            rows = db.execute(
                "SELECT e.id, kept.seq AS steps, kept.t, kept.nll, scored.eval_nll,"
                " scored.eval_target_nll, scored.d_t, r.kl, r.kl_se, r.w2, r.w2_floor FROM runs e"
                f" LEFT JOIN steps kept ON kept.run_id = e.id AND kept.seq = {last})"  # noqa: S608
                f" LEFT JOIN steps scored ON scored.run_id = e.id AND scored.seq = {last}"
                " AND eval_nll IS NOT NULL)"
                " LEFT JOIN results r ON r.run_id = e.id AND r.level = -1"
            ).fetchall()
        return {row["id"]: {key: row[key] for key in row.keys() if key != "id"} for row in rows}

    def coldest(self, run_id: str) -> float | None:
        """The lowest temperature a run reached, ``None`` for a run with no rows."""
        with self._open() as db:
            (t,) = db.execute("SELECT MIN(t) FROM steps WHERE run_id = ?", (run_id,)).fetchone()
        return t

    # ------------------------------------------------------------------- the dashboard's
    def ui_get(self, key: str) -> Any:
        """What the dashboard keeps under ``key``; ``None`` if nothing."""
        with self._open() as db:
            row = db.execute("SELECT value FROM ui WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row["value"])

    def ui_set(self, key: str, value: Any) -> None:
        """``value`` kept for the dashboard under ``key``."""
        with self._open() as db:
            db.execute(
                "INSERT OR REPLACE INTO ui (key, value) VALUES (?, ?)", (key, json.dumps(value))
            )

    # --------------------------------------------------------------------- experiments
    def create_experiment(self, slug: str, title: str, question: str = "") -> str:
        """A new experiment; its id.  ``slug``: lowercase letters, digits and dashes, not
        taken."""
        if not SLUG.match(slug):
            raise ValueError(f"experiment slug {slug!r}: lowercase letters, digits and '-' only")
        if self.experiment(slug) is not None:
            raise ValueError(f"an experiment {slug!r} exists already")
        while True:
            experiment_id = secrets.token_hex(4)
            try:
                with self._open() as db:
                    db.execute(
                        "INSERT INTO experiments (id, slug, title, question, created)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (experiment_id, slug, title, question, time.time()),
                    )
            except sqlite3.IntegrityError:  # the id is taken: another
                continue
            return experiment_id

    def experiment(self, key: str) -> dict[str, Any] | None:
        """One experiment by its id or its slug, with ``runs``, how many it holds."""
        with self._open() as db:
            row = db.execute(_COUNTED + " WHERE x.id = ? OR x.slug = ?", (key, key)).fetchone()
        return None if row is None else dict(row)

    def experiments(self) -> list[dict[str, Any]]:
        """Every experiment, the latest first, each with how many runs it holds."""
        with self._open() as db:
            rows = db.execute(_COUNTED + " ORDER BY x.created DESC, x.id").fetchall()
        return [dict(row) for row in rows]

    def update_experiment(self, key: str, **fields: str) -> bool:
        """``title``, ``question``, ``notes``, ``conclusion`` or ``slug`` of an experiment
        set; ``False`` where there is no such experiment."""
        allowed = {"title", "question", "notes", "conclusion", "slug"}
        if not fields or set(fields) - allowed:
            raise ValueError(f"update_experiment: fields among {sorted(allowed)}")
        if "slug" in fields and not SLUG.match(fields["slug"]):
            raise ValueError(
                f"experiment slug {fields['slug']!r}: lowercase letters, digits and '-' only"
            )
        found = self.experiment(key)
        if found is None:
            return False
        sets = ", ".join(f"{field} = ?" for field in fields)
        with self._open() as db:
            db.execute(
                f"UPDATE experiments SET {sets} WHERE id = ?",  # noqa: S608 — fields checked
                (*fields.values(), found["id"]),
            )
        return True

    def delete_experiment(self, key: str) -> bool:
        """An experiment gone; its runs stay.  ``False`` where there is none."""
        found = self.experiment(key)
        if found is None:
            return False
        with self._open() as db:
            db.execute("DELETE FROM experiment_runs WHERE experiment_id = ?", (found["id"],))
            db.execute("DELETE FROM experiments WHERE id = ?", (found["id"],))
        return True

    def add_to_experiment(self, key: str, run_id: str, label: str = "") -> bool:
        """A run put in an experiment, last, as ``label`` (a run already there keeps its
        place and takes the label when one is given).  ``False`` where either is missing."""
        found = self.experiment(key)
        if found is None or self.run(run_id) is None:
            return False
        with self._open() as db:
            there = db.execute(
                "SELECT 1 FROM experiment_runs WHERE experiment_id = ? AND run_id = ?",
                (found["id"], run_id),
            ).fetchone()
            if there is None:
                (last,) = db.execute(
                    "SELECT COALESCE(MAX(position), -1) FROM experiment_runs"
                    " WHERE experiment_id = ?",
                    (found["id"],),
                ).fetchone()
                db.execute(
                    "INSERT INTO experiment_runs (experiment_id, run_id, label, position)"
                    " VALUES (?, ?, ?, ?)",
                    (found["id"], run_id, label, last + 1),
                )
        if there is not None and label:
            self.label_in_experiment(key, run_id, label)
        return True

    def remove_from_experiment(self, key: str, run_id: str) -> bool:
        """A run taken out of an experiment (the run stays); ``False`` if it was not in it."""
        found = self.experiment(key)
        if found is None:
            return False
        with self._open() as db:
            done = db.execute(
                "DELETE FROM experiment_runs WHERE experiment_id = ? AND run_id = ?",
                (found["id"], run_id),
            )
        return done.rowcount > 0

    def label_in_experiment(self, key: str, run_id: str, label: str) -> bool:
        """The name of a run in one experiment; ``False`` if it is not in it."""
        found = self.experiment(key)
        if found is None:
            return False
        with self._open() as db:
            done = db.execute(
                "UPDATE experiment_runs SET label = ? WHERE experiment_id = ? AND run_id = ?",
                (label, found["id"], run_id),
            )
        return done.rowcount > 0

    def experiment_runs(self, key: str) -> list[dict[str, Any]]:
        """The runs of an experiment in their order, each with its ``label`` there."""
        found = self.experiment(key)
        if found is None:
            return []
        with self._open() as db:
            rows = db.execute(
                "SELECT e.*, m.label AS label, m.position AS position FROM experiment_runs m"
                " JOIN runs e ON e.id = m.run_id WHERE m.experiment_id = ? ORDER BY m.position",
                (found["id"],),
            ).fetchall()
        return [_run(row) for row in rows]

    def experiments_of(self, run_id: str) -> list[dict[str, Any]]:
        """The experiments a run is in: ``{id, slug, title, label}`` each, the latest first."""
        with self._open() as db:
            rows = db.execute(
                "SELECT x.id, x.slug, x.title, m.label FROM experiment_runs m"
                " JOIN experiments x ON x.id = m.experiment_id WHERE m.run_id = ?"
                " ORDER BY x.created DESC",
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]
