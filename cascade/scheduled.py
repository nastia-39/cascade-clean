"""The fits scheduled on the board, made one at a time.

    python -m cascade.scheduled --fan 5      # what follows is said to every fit

A fit of a level more is scheduled from a point a fit of a chain kept (``Store.schedule``:
a click on the board).  This waits for such fits and makes each with
``python -m cascade.chain --branch RUN:STEP``, the oldest first, in a process of its own; it
begins one only while nothing computes on the GPU, so that one fit runs at a time.

Nothing here uses JAX.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass

from cascade.record.store import Store

__all__ = ["Scheduled"]


@dataclass(frozen=True)
class Scheduled:
    """The maker of the fits scheduled in one store."""

    store: Store
    pause: float = 5.0
    """Seconds between two looks at the store."""
    told: tuple[str, ...] = ()
    """What is said to every fit beside its point: ``--fan 5``."""

    @staticmethod
    def free() -> bool:
        """Whether nothing computes on the GPU."""
        asked = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        return not subprocess.run(asked, capture_output=True, text=True, check=True).stdout.strip()

    def command(self, waiting: dict[str, object]) -> list[str]:
        """What makes the fit ``waiting``: the chain's own settings are read by it, the name
        and the noise said here are only what the command line asks for."""
        point = f"{waiting['from_run']}:{waiting['from_seq']}"
        return [
            sys.executable, "-m", "cascade.chain",
            "--name", "scheduled", "--sigma", "1", "--branch", point, *self.told,
        ]  # fmt: skip

    def next(self) -> bool:
        """The oldest fit scheduled made, where there is one and the GPU is free; whether
        one was."""
        waiting = self.store.scheduled()
        if not waiting or not self.free():
            return False
        self.store.unschedule(waiting[0]["id"])
        print(f"from {waiting[0]['from_run']} at step {waiting[0]['from_seq']}", flush=True)
        subprocess.run(self.command(waiting[0]), check=False)
        return True

    def __call__(self) -> None:
        """Every fit scheduled made, now and from now on."""
        while True:
            if not self.next():
                time.sleep(self.pause)


if __name__ == "__main__":
    Scheduled(Store.default(), told=tuple(sys.argv[1:]))()
