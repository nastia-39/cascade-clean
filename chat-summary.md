# Summary of the whole chat: repeating ideas and recurring problems

Source: the full chat (about 1,190 user messages), read from the start in eight consecutive parts.
Run ids are given where a claim rests on a run. "One seed" applies to almost every result below.

## 1. The goal

Data are endpoints of a cascade: start at the origin, and at each of L levels add (or apply) one
of a few atoms chosen at random. With K atoms per level there are K·L atoms and K^L endpoints.
The goal is to learn the atoms from about K·L data points, not K^L.

## 2. The ideas that keep coming back

Each line is one idea that was raised several times under different names.

| # | Idea | Forms it took | Where it stands |
|---|------|---------------|-----------------|
| 1 | **Anneal**: start hot with all atoms together, cool, let atoms split | every fit | kept throughout; never tested whether it is needed |
| 2 | **When to cool** | settle rule, mean-drift test, per-atom sway, standard error of block means, curvature test, fixed steps (10, 100, 300, 1,000, 2,500, 10,000), "leave when the potential stops improving" | changed about 15 times; no rule can see a split that is about to happen |
| 3 | **Spare atoms**: many copies per level so there is something to split | Q = 20, 25, 50, 100, 200 | needed for splitting, and the source of most failures (see problems 1, 2) |
| 4 | **A price on atoms** so that spare capacity is harmless | Dirichlet weight prior (1, 0.5, 0.01, 0), Gaussian prior on positions, evidence charge on weights, count term, spread term, kernel count | each worked once and failed elsewhere; none is reliable |
| 5 | **Tell the levels apart** | scales s_l, mobility 4^l per level, temperature floor per level, fixed temperature bands with one current level, variance budget, two open levels, hand-over statistics | bands + one current level worked for 3 and 5 levels (3514ec41, e097cf97), failed on a level with 40 atoms (709896ea) |
| 6 | **Cheaper sum over paths** | heaviest paths, beam, sampled paths, fan, product of levels, exact pair table | every approximation failed somewhere; only the exact sum never caused a failure |
| 7 | **Step size and metric** | prior metric, empirical Fisher, data held per atom, block metric, row-block Newton for affine, step from measured stiffness | solved real instabilities; never the cause of the main failure |
| 8 | **Noise** | Langevin noise at full strength, at 0.1, off; data noised to the temperature; tiny jitter | data noising fixed the level swap in joint Langevin fits (4aafca10, 0f655127); later dropped ("no noising for data") |
| 9 | **One level at a time, then hand over** | staged fit, chain, tree of branches, greedy descent | hand-over point could not be chosen reliably; every score preferred the over-refined end |
| 10 | **Splits or births decided by evidence** | proposed at least 4 times | ruled out each time: not parallelizable, needs second derivatives |
| 11 | **Uncertain atoms / lifted geometry** | atom with a spread, sqrt(w) and log(w) embeddings | discussion and toy simulations only; nothing carried into the fit |
| 12 | **Extensions** | affine atoms, Poisson and other count laws, a learned frame for wide data, real data (PBMC) | all built and run; each inherited the main problem below |

## 3. The problems that keep coming back

1. **Structure lands on the wrong level.** A coarse level takes the next level's structure, or two
   levels swap, or a level over-splits and never merges back. This is the failure in every one of
   the eight parts, roughly 40 times. Explanations given and later withdrawn: near-tie in the
   threshold, spare copies, mobility, stay length, late frame, number of paths.
   What is established: with plenty of data the likelihood cannot distinguish the shared
   description from the unshared one, so anything small decides.

2. **An atom that holds no data cannot move.** It feels no force, so it cannot come back or be
   recruited. Spares either die, get emptied by the weight prior, or pile up as duplicates.

3. **Cooling runs ahead of the fit.** Every rule for leaving a temperature is a clock or a
   stationarity test. A level that has not finished splitting gets passed, and the mistake is
   permanent.

4. **Short path lists starve atoms.** Lists filled with copies of one prefix leave atoms unlisted,
   with zero force (measured several times).

5. **Kernel width is fragile.** Too narrow splits true atoms; too wide hides light ones. No single
   width shows all of one level and none of the next unless the level is round.

6. **A level's size is not its resolution.** The 40-atom level spans a factor of 55 in variance
   across directions, so no temperature band contains it.

7. **Affine atoms.** Mixed atoms without a prior on them; not identifiable when a level has at
   most d+1 input states; the cheap exact tricks for translations do not carry over.

8. **Slowness.** Thousands of steps per temperature; raised by the user about 15 times.

9. **Model choice by score fails.** Held-out likelihood and evidence both pick the over-refined
   fit when data are plentiful.

10. **Errors in the search or the score that looked like failures of the model.** A path search
    that started from unused atoms (KL 431,599), an approximate Poisson score for partial paths
    (KL 4.4 where the fixed score gave 0.25), a series approximation that gave a negative KL.
    Each cost several runs and several wrong explanations before it was measured.

11. **The starting temperature.** Too hot, too cold or simply untested, about 6 times.

## 4. What actually worked

| Setting | Result | Caveat |
|---------|--------|--------|
| Joint Langevin with data noised to the temperature | 2 levels KL 0.107; 5 levels KL 0.28; affine K=d=10, L=7: 10 atoms on every level | one seed each; later about 1 walk in 3 failed; slow |
| Joint affine Langevin with derived step noise (68183e7e) | 5/5/5/5/5, KL 0.92 | two changes made at once |
| Evidence charge on weights, 2 levels (a1e99ed2) | 5/5, KL 0.06 | only at one rate; 6 seeds gave 2 clean |
| Temperature bands, one current level | 3 levels KL 0.37; 5 levels of 7 | fails on a 40-atom level |
| All levels together, exact sum, Q=20, prior 1, N=2,000 (53e0cd62) | 5/5/5, KL 0.025 | every endpoint seen 16 times, so not a test of the goal |
| Same, N=50, Q = 5, 6, 8 | endpoints exactly right, KL 2.1 to 2.4 | the only result that tests the goal; fails at Q=20 |

## 5. Patterns in how the work went

- **A fix, then a new failure.** Most fixes addressed the last run's symptom. The same underlying
  problem (3.1) returned under a new name.
- **Explanations given before measuring.** Causes were asserted and withdrawn at least 20 times.
- **Thin evidence.** One seed, often two changes at once, many runs stopped before the end.
- **The goal was almost never tested.** Nearly all runs used 2,000 to 5,000 points on targets
  with 25 to a few thousand endpoints. Only the last few runs used fewer points than endpoints.
- **The requirements moved.** The prior was removed, then required. Data noising was "crucial",
  then dropped. Langevin noise was required, then unwanted. Each change reopened settled questions.
- **Requirements that stayed fixed:** one objective; continuous dynamics; no births or splits;
  parallelizable; nothing ad hoc; must work for affine; few atoms per level.

## 6. What is left, stated plainly

1. Problems 3.1 and 3.2 are one problem: spare capacity is needed to split, and spare capacity is
   what lets a level take structure that belongs to another.
2. With few atoms per level and few data, the simplest fit works on one target. Whether that holds
   for other seeds, uneven weights, more levels, and affine atoms is untested.
3. A price that makes large Q harmless without births has not been found.
4. Whether annealing is needed at all with few atoms per level has not been tested.
