"""The algorithm of ALGORITHM.md, with every path enumerated (CLAUDE.md §5: exact first)."""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

# Numerical only: by default the GPU multiplies float32 matrices with a 10-bit mantissa
# (TensorFloat-32, relative error 2e-4 measured here), coarser than the noise of the data.
# Full float32 everywhere.
jax.config.update("jax_default_matmul_precision", "highest")
