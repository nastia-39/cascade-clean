"""A fit of a cascade from the origin to data: levels of atoms, each the field of its logit
and the field of its move, opened one after the other; a datum is an endpoint of a path seen
through a Gaussian kernel, ``q(y) = Σ_π w_π N(y; e_π, t I)``, and every atom takes a part of
a step by its own block.

    numbers         the numbers of the package, float32 and int32
    data            the data, cut into batches that fit a memory budget

    model/          what is fitted
        logits          weights held as logits
        particles       weighted positions: the endpoints of a cascade and their weights
        basis           the features of a field of the paper, cut at a few orders
        level           the atoms of a level: the fields of their logits and of their moves
        cascade         the point of a fit: levels of fields from the origin
        kernel          how a particle explains a datum: ``N(y; x, t I)``
        below           what lies below a level, and the kernel it gives

    em/             one step
        moments         what the data say of every particle, with the shares held
        expectation     every datum against every particle, a batch at a time: how a truth is scored
        paths           the E-step of a cascade, through a few prefixes a datum
        blocks          the potential of a cascade and the step of every atom by its block
        step            the part ``c`` of the way to a whole step: ``θ ← θ + c (θ* − θ)``

    fit/            steps until the fit is over
        settled         when a fit is over
        loop            steps taken on the device until one is to be kept

    scene/          what a fit is run on, and how it is judged
        target          a truth drawn at random, with data and held-out data
        score           how far a fit is from the truth

    settings        every number of a run, and its command line
    given           what the levels are given: the kernel of every fit
    record          what is kept of a fit, in the store the board reads or in a folder
    __main__        ``python -m dyadic --name "why" ...``

A folder imports only from those above it in this list.  Nothing here imports the package
``cascade`` but ``record`` and ``__main__``, for the store.

**Numerical only.**  Every array is float32.  The products of matrices are set to full
precision, and the memory of the GPU is not taken ahead of its use, wherever this package is
imported.
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # before JAX takes the GPU

import jax  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")  # pyright: ignore[reportUnknownMemberType]
