"""The dashboard: a small local server over the store, its pages live.

    python -m cascade.record.dashboard                 # runs/ of this repository, port 8700
    python -m cascade.record.dashboard --port 9000

Standard library only.  The index refreshes its table every three seconds, a run's page
extends its figures every two seconds while the run is going:

    GET /                           the runs
    GET /run/<id>                   a run's page
    GET /experiments                the experiments
    GET /experiment/<slug>          an experiment's page: its runs compared
    GET /api/run/<id>               one run's row (its status)
    GET /api/table?sort&dir&page&size   the index table as HTML
    GET /api/steps/<id>?after=<seq> the rows of a run past the seq-th temperature
    GET /api/scene/<id>             the truth, the data and the plane they are drawn in
    GET /api/frames/<id>?stride=R&after=<seq>   every R-th fit kept: the animation
    GET /api/experiment/<slug>/data its plots' series; …/members its runs table (HTML)
    POST /api/delete/<id>           a run and all that was kept of it gone
    POST /api/layout                the index's column order and widths
    POST /api/experiments/new       {slug, title, question?}
    POST /api/experiment/<slug>/add {runs: [id, …], label?}; …/remove {runs}; …/label {run, label}
    POST /api/experiment/<slug>/update {title?, question?, notes?, conclusion?, slug?}; …/delete

It listens on this machine alone.  A fit may be writing while this reads: the store opens the
database for one piece of work at a time.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .frames import Frames
from .pages import LAYOUT_KEY, PAGE_SIZE, Pages
from .store import Store

__all__ = ["Answer", "Dashboard", "Serving"]

HTML = "text/html; charset=utf-8"
JSON = "application/json"


@dataclass(frozen=True)
class Answer:
    """What a request is answered with."""

    status: int
    kind: str
    body: str

    @classmethod
    def page(cls, body: str) -> Answer:
        return cls(200, HTML, body)

    @classmethod
    def json(cls, value: Any, status: int = 200) -> Answer:
        """``value`` as strict JSON: a float that is not finite becomes ``null``, which the
        browser's ``JSON.parse`` takes (it refuses ``Infinity``)."""
        return cls(status, JSON, json.dumps(cls._finite(value), allow_nan=False))

    @classmethod
    def refused(cls, status: int, why: str) -> Answer:
        return cls.json({"error": why}, status)

    @classmethod
    def _finite(cls, value: Any) -> Any:
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {key: cls._finite(held) for key, held in value.items()}  # pyright: ignore[reportUnknownVariableType]
        if isinstance(value, list | tuple):
            return [cls._finite(held) for held in value]  # pyright: ignore[reportUnknownVariableType]
        return value


MISSING = Answer(404, "text/plain; charset=utf-8", "not found")


class Dashboard:
    """What every address of the dashboard is answered with, from one store."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.pages = Pages(store)
        self.frames = Frames(store)

    # ------------------------------------------------------------------------------ GET
    def get(self, address: str) -> Answer:
        """The answer to ``GET address``."""
        url = urlparse(address)
        parts = [part for part in url.path.split("/") if part]
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        store = self.store
        if not parts:
            return Answer.page(self.pages.index())
        if parts == ["experiments"]:
            return Answer.page(self.pages.experiments())
        if len(parts) == 2 and parts[0] == "run":
            return MISSING if store.run(parts[1]) is None else Answer.page(self.pages.run(parts[1]))
        if len(parts) == 2 and parts[0] == "experiment":
            if store.experiment(parts[1]) is None:
                return MISSING
            return Answer.page(self.pages.experiment(parts[1]))
        if parts[0] != "api":
            return MISSING
        if parts[1:] == ["table"]:
            table, _ = self.pages.table(
                query.get("sort", "added"),
                query.get("dir", "desc") != "asc",
                int(query.get("page", "1")),
                int(query.get("size", str(PAGE_SIZE))),
            )
            return Answer.page(table)
        if len(parts) == 3 and store.run(parts[2]) is not None:
            run_id, after = parts[2], int(query.get("after", "-1"))
            if parts[1] == "run":
                return Answer.json(store.run(run_id))
            if parts[1] == "steps":
                return Answer.json(store.steps(run_id, after))
            if parts[1] == "scene":
                return Answer.json(self.frames.scene(run_id))
            if parts[1] == "frames":
                stride = int(query.get("stride", "1"))
                return Answer.json(self.frames.frames(run_id, stride, after))
        if len(parts) == 4 and parts[1] == "experiment":
            found = store.experiment(parts[2])
            if found is not None and parts[3] == "data":
                return Answer.json(self.pages.payload(parts[2]))
            if found is not None and parts[3] == "members":
                return Answer.page(self.pages.members(found["slug"]))
        return MISSING

    # ----------------------------------------------------------------------------- POST
    def post(self, address: str, body: dict[str, Any]) -> Answer:
        """The answer to ``POST address`` with the JSON object ``body``; a refusal answers
        ``{error}`` with 400 or 404."""
        parts = [part for part in urlparse(address).path.split("/") if part]
        if parts[:1] != ["api"]:
            return MISSING
        if parts[1:] == ["layout"]:
            layout = self._layout(body)
            if layout is None:
                return Answer.refused(400, "not a layout")
            self.store.ui_set(LAYOUT_KEY, layout)
            return Answer.json({"saved": True})
        if len(parts) == 3 and parts[1] == "delete":
            deleted = self.store.delete(parts[2])
            return Answer.json({"deleted": True}) if deleted else MISSING
        try:
            return self._experiment(parts, body)
        except ValueError as err:
            return Answer.refused(400, str(err))

    @staticmethod
    def _layout(value: dict[str, Any]) -> dict[str, Any] | None:
        """A posted column layout ``{order: [id, …], widths: {id: px}}``, cleaned; ``None``
        if it is not one (ids are short strings, widths positive numbers)."""
        order, widths = value.get("order", []), value.get("widths", {})
        if not isinstance(order, list) or not isinstance(widths, dict):
            return None
        names: list[Any] = order  # pyright: ignore[reportUnknownVariableType]
        sizes: dict[Any, Any] = widths  # pyright: ignore[reportUnknownVariableType]
        if not all(isinstance(name, str) and len(name) <= 40 for name in names):
            return None
        clean = {
            name: round(float(width))
            for name, width in sizes.items()
            if isinstance(name, str)
            and len(name) <= 40
            and isinstance(width, int | float)
            and 0 < width < 5000
        }
        return {"order": names[:100], "widths": clean}

    def _experiment(self, parts: list[str], body: dict[str, Any]) -> Answer:
        """The edits of the experiments."""
        store = self.store
        if parts[1:] == ["experiments", "new"]:
            slug, title = str(body.get("slug", "")).strip(), str(body.get("title", "")).strip()
            made = store.create_experiment(slug, title or slug, str(body.get("question", "")))
            return Answer.json({"id": made, "slug": slug})
        if len(parts) != 4 or parts[1] != "experiment":
            return Answer.refused(404, "no such action")
        key, action = parts[2], parts[3]
        if store.experiment(key) is None:
            return Answer.refused(404, f"no experiment {key!r}")
        runs = [str(run) for run in body.get("runs", [])][:500]
        if action == "add":
            label = str(body.get("label", "")) if len(runs) == 1 else ""
            missing = [run for run in runs if not store.add_to_experiment(key, run, label)]
            return Answer.json({"added": len(runs) - len(missing), "missing": missing})
        if action == "remove":
            return Answer.json(
                {"removed": sum(store.remove_from_experiment(key, run) for run in runs)}
            )
        if action == "label":
            run, label = str(body.get("run", "")), str(body.get("label", ""))
            if store.label_in_experiment(key, run, label):
                return Answer.json({"saved": True})
            return Answer.refused(404, "that run is not in it")
        if action == "update":
            allowed = ("title", "question", "notes", "conclusion", "slug")
            fields = {name: str(value) for name, value in body.items() if name in allowed}
            if not fields.get("title", "x").strip():
                fields.pop("title")
            return Answer.json(
                {"saved": store.update_experiment(key, **fields) if fields else True}
            )
        if action == "delete":
            return Answer.json({"deleted": store.delete_experiment(key)})
        return Answer.refused(404, "no such action")


class Serving(BaseHTTPRequestHandler):
    """The dashboard over HTTP."""

    dashboard: Dashboard

    @classmethod
    def at(cls, dashboard: Dashboard, port: int) -> ThreadingHTTPServer:
        """A server of ``dashboard`` on this machine alone, at ``port`` (any free one at
        0); every request is answered on a thread of its own."""
        bound = type("Bound", (cls,), {"dashboard": dashboard})
        return ThreadingHTTPServer(("127.0.0.1", port), bound)

    def do_GET(self) -> None:  # noqa: N802 — the name the server calls
        self._send(self.dashboard.get(self.path))

    def do_POST(self) -> None:  # noqa: N802 — the name the server calls
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 <= size <= 65536:
            self._send(Answer.refused(400, "a JSON object of at most 64 kB"))
            return
        try:
            body: Any = json.loads(self.rfile.read(size)) if size else {}
        except ValueError:
            body = None
        if not isinstance(body, dict):
            self._send(Answer.refused(400, "a JSON object of at most 64 kB"))
            return
        self._send(self.dashboard.post(self.path, body))  # pyright: ignore[reportUnknownArgumentType]

    def _send(self, answer: Answer) -> None:
        sent = answer.body.encode()
        self.send_response(answer.status)
        self.send_header("Content-Type", answer.kind)
        self.send_header("Content-Length", str(len(sent)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(sent)

    def log_message(self, format: str, *args: Any) -> None:
        """Nothing is logged: the pages ask every few seconds."""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8700)
    port = ap.parse_args().port
    print(f"http://127.0.0.1:{port}", flush=True)
    Serving.at(Dashboard(Store.default()), port).serve_forever()
