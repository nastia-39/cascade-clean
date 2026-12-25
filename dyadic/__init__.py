"""A fit of a mixture of Gaussians by weighted particles: ``q(y) = Σ_j w_j N(y; x_j, t I)``,
moved by steps of EM taken in part, in the positions and the logits of the weights; and of
a cascade of several levels, opened one after the other, whose endpoints are the particles.

    numbers         the numbers of the package, float32 and int32
    data            the data, cut into batches that fit a memory budget

    model/          what is fitted
        logits          the weights of a level, held as logits
        particles       the point of a fit of one level: positions and logits
        maps            the atoms of a level after the level 0: matrices and logits
        cascade         the point of a fit of several levels: shifts, then maps a level
        kernel          how a particle explains a datum: ``N(y; x, t I)``
        prior           the prior of the atoms and of the weights
        lengths         the length of every level, and the kernel and prior it gives

    em/             one step
        moments         what the data say of every particle, with the shares held
        expectation     the E-step: every datum against every particle, a batch at a time
        objective       the potential ``F`` and the M-step, both from the moments
        paths           the E-step of a cascade, through a few prefixes a datum
        blocks          the potential of a cascade and the M-step of every atom apart
        step            the part ``c`` of the way to the M-step: ``z ← z + c (z* − z)``

    fit/            steps until the fit is over
        settled         when a fit is over
        loop            steps taken on the device until one is to be kept

    scene/          what a fit is run on, and how it is judged
        target          a truth drawn at random, with data and held-out data
        start           where the particles begin
        score           how far a fit is from the truth

    settings        every number of a run, and its command line
    given           what the levels are given: kernels, priors, where they begin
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
