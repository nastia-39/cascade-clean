"""What the levels of a fit are given before a step is taken: the kernel of every fit, the
prior of every level, and where the level 0 begins.

They come of the settings in one of two ways.  As said: one kernel for every fit
(``--width``), the prior ``--gamma`` and the start ``--start``.  Or, with ``--theta2``, of
the lengths of the data (``dyadic.model.lengths``): a kernel a quarter of the one before for
every level more, the priors of the lengths, and the level 0 begun at a draw of its prior.
The maps of a level begin at a draw of theirs, every entry ``N(0, 1/D)``, in either.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dyadic.model.kernel import Gaussian
from dyadic.model.lengths import Lengths
from dyadic.model.prior import Prior
from dyadic.scene.start import Normal, Start
from dyadic.scene.target import Scene
from dyadic.settings import Settings

__all__ = ["Given"]


@dataclass(frozen=True)
class Given:
    """What the levels of a fit are given (the top of this file)."""

    kernels: tuple[Gaussian, ...]
    """Of the fit of the levels ``0 … i``, at the place ``i``."""
    of_shifts: Prior
    of_maps: Prior
    begins: Start
    """Where the particles of the level 0 begin."""
    lengths: Lengths | None = None
    """The lengths they come of; none where they are as said."""

    @classmethod
    def of(cls, settings: Settings, scene: Scene) -> Given:
        """For a fit of ``scene`` with ``settings``."""
        if settings.theta2 > 0.0:
            lengths = Lengths.of(scene.data, settings.k, settings.theta2)
            kernels = tuple(
                Gaussian.of(lengths.variance(level)) for level in range(settings.stages)
            )
            return cls(
                kernels,
                Prior.of(lengths.of_shifts, settings.a),
                Prior.of(lengths.of_maps, settings.a),
                Normal(lengths.spread),
                lengths,
            )
        kernel = Gaussian.of(settings.variance)
        return cls(
            (kernel,) * settings.stages,
            Prior.of(settings.gamma, settings.a),
            Prior.of(settings.gamma * settings.d, settings.a),
            settings.begins,
        )

    @property
    def variances(self) -> list[float]:
        """``t_i`` of every kernel."""
        return [float(kernel.variance) for kernel in self.kernels]

    @property
    def told(self) -> dict[str, Any]:
        """What is given, in plain numbers."""
        return {
            "t": self.variances,
            "gamma": float(self.of_shifts.precision),
            "lambda": float(self.of_maps.precision),
            "length2": self.lengths.square if self.lengths else None,
        }
