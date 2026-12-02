"""The model of ``../../CLAUDE.md`` §1 and the algorithm of ``ALGORITHM.md`` beside it, as
typed classes.

``jx`` is the typed boundary to JAX; ``geometry`` the kinds of geometric object; ``measure``,
``rule`` and ``observation`` the parts of the model; ``cascade`` the model.
"""

from . import jx
from .jx import Scalar

__all__ = ["Scalar", "jx"]
