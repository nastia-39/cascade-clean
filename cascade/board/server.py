"""The server of the board: the store as JSON, and the Elm app that shows it.

    .venv/bin/elm make src/Main.elm --optimize --output ../static/board.js   # in cascade/board/elm
    python -m cascade.board.server                  # runs/ of this repository, port 8710

Standard library only.

    GET /api/runs        every run, the latest first: what the table of the runs shows
    GET /api/run/<id>    one run: the same, with the rows kept of it and its levels
    GET /api/motion/<id> its particles at the steps kept, over the data and the truth
    GET /board.js        the Elm app compiled
    GET <anything else>  the page the app runs in: the app reads the address itself

A run is told in three parts beside its own row: ``data`` (the settings that fix the truth and
the data), ``params`` (the settings of the fit that differ from their defaults, as
``cascade.record.labels`` words them) and ``metrics`` (where it stands, ``Store.ends``).

It listens on this machine alone.  A fit may be writing while this reads.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cascade.board.motion import Motion
from cascade.record.labels import method_label
from cascade.record.store import Store

__all__ = ["Answer", "Board", "Serving"]

STATIC = Path(__file__).resolve().parent / "static"
"""Where the page and the compiled app are."""
UNBUILT = "the Elm app is not compiled: see the top of cascade/board/server.py"


@dataclass(frozen=True)
class Answer:
    """What a request is answered with."""

    status: int
    kind: str
    body: str

    @classmethod
    def json(cls, value: Any, status: int = 200) -> Answer:
        """``value`` as strict JSON: a float that is not finite becomes ``null``."""
        return cls(status, "application/json", json.dumps(cls._finite(value), allow_nan=False))

    @classmethod
    def file(cls, name: str, kind: str) -> Answer:
        """The file ``name`` of ``STATIC``; refused where it is not there."""
        path = STATIC / name
        if not path.is_file():
            return cls(503, "text/plain; charset=utf-8", UNBUILT)
        return cls(200, kind, path.read_text(encoding="utf-8"))

    @classmethod
    def missing(cls) -> Answer:
        return cls.json({"error": "not found"}, 404)

    @classmethod
    def _finite(cls, value: Any) -> Any:
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {key: cls._finite(held) for key, held in value.items()}  # pyright: ignore[reportUnknownVariableType]
        if isinstance(value, list | tuple):
            return [cls._finite(held) for held in value]  # pyright: ignore[reportUnknownVariableType]
        return value


class Board:
    """What every address of the board is answered with, from one store."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.motion = Motion(store)

    def get(self, address: str) -> Answer:
        """The answer to ``GET address``."""
        parts = [part for part in address.split("?")[0].split("/") if part]
        if parts == ["board.js"]:
            return Answer.file("board.js", "text/javascript; charset=utf-8")
        if parts[:1] != ["api"]:
            return Answer.file("index.html", "text/html; charset=utf-8")
        if parts == ["api", "runs"]:
            ends = self.store.ends()
            return Answer.json(
                [self.told(run, ends.get(run["id"], {})) for run in self.store.runs()]
            )
        if len(parts) == 3 and parts[1] == "run":
            return self.run(parts[2])
        if len(parts) == 3 and parts[1] == "motion":
            moved = self.motion.of(parts[2]) if self.store.run(parts[2]) else None
            return Answer.missing() if moved is None else Answer.json(moved)
        return Answer.missing()

    def run(self, run_id: str) -> Answer:
        """One run with the rows kept of it and, where it has ended, its levels."""
        run = self.store.run(run_id)
        if run is None:
            return Answer.missing()
        levels = [
            {"level": row["level"], "alive": row["alive"], "truth": row["truth_atoms"]}
            for row in self.store.results(run_id)
            if row["level"] >= 0
        ]
        steps = [
            {
                "seq": row["seq"],
                "t": row["t"],
                "nll": row["nll"],
                "held_out": row["eval_nll"],
                "truth": row["eval_target_nll"],
                "d_t": row["d_t"],
                "alive": row["alive"],
            }
            for row in self.store.steps(run_id)
        ]
        told = self.told(run, self.store.ends().get(run_id, {}))
        return Answer.json({"run": told, "steps": steps, "levels": levels})

    @staticmethod
    def told(run: dict[str, Any], end: dict[str, Any]) -> dict[str, Any]:
        """A run as the app reads it: its row, its ``data``, ``params`` and ``metrics``."""
        params: dict[str, Any] = run["params"]
        law = str(params.get("observation", "gaussian"))
        label = method_label(params)
        ks: list[Any] = params.get("ks") or []
        return {
            "id": run["id"],
            "name": run["name"],
            "status": run["status"],
            "error": run["error"],
            "created": run["created"],
            "elapsed": run["elapsed"],
            "data": {
                "ks": [int(k) for k in ks],
                "d": params.get("d"),
                "n": params.get("n"),
                "law": law,
                "noise": params.get("sigma") if law == "gaussian" else params.get("amount"),
                "affine": bool(params.get("affine")),
                "equal_weights": bool(params.get("equal_weights")),
                "seed": params.get("seed"),
            },
            "params": label.split(" · ") if label else [],
            "metrics": {
                "kl": end.get("kl"),
                "kl_se": end.get("kl_se"),
                "nll": end.get("nll"),
                "held_out": end.get("eval_nll"),
                "truth": end.get("eval_target_nll"),
                "d_t": end.get("d_t"),
                "t": end.get("t"),
                "steps": end.get("steps"),
            },
        }


class Serving(BaseHTTPRequestHandler):
    """The board over HTTP."""

    board: Board

    @classmethod
    def at(cls, board: Board, port: int) -> ThreadingHTTPServer:
        """A server of ``board`` on this machine alone, at ``port`` (any free one at 0);
        every request is answered on a thread of its own."""
        bound = type("Bound", (cls,), {"board": board})
        return ThreadingHTTPServer(("127.0.0.1", port), bound)

    def do_GET(self) -> None:  # noqa: N802 — the name the server calls
        answer = self.board.get(self.path)
        sent = answer.body.encode()
        self.send_response(answer.status)
        self.send_header("Content-Type", answer.kind)
        self.send_header("Content-Length", str(len(sent)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(sent)

    def log_message(self, format: str, *args: Any) -> None:
        """Nothing is logged: the app asks every few seconds."""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8710)
    port = ap.parse_args().port
    print(f"http://127.0.0.1:{port}", flush=True)
    Serving.at(Board(Store.default()), port).serve_forever()
