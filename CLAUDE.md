# Cascade, from the theory

A clean room.  This page is the only reference: the algorithm is derived from it, not adapted
from earlier code.  The earlier project is in `../cascade`; it is consulted only when the user
asks a specific question about it ("was this tried, and what happened"), never as a source of
design.

The algorithm derived from this page is written out in `ALGORITHM.md`.  That file follows this
page; where they disagree, this page is right and that file is to be corrected.

## 1. Model

Levels $l = 1, \dots, L$, each with a probability measure $\mu_l$ on increment parameters
$\theta$.  A path draws $\theta_l \sim \mu_l$ independently and moves a state from the origin:

$$x_0 = 0, \qquad x_l = x_{l-1} + s_l\,\phi(x_{l-1}; \theta_l), \qquad l = 1, \dots, L.$$

- $x_{l-1}$ is the input state of level $l$; $x_L = e(\theta_1, \dots, \theta_L)$ is the endpoint.
- $\phi(x; \theta) = b$ (translation, $\theta = b$) or $\phi(x; \theta) = b + A x$ (affine rule,
  $\theta = (b, A)$).  *To confirm: which of the two the clean room starts with.*
- The scales are known: $s_l = 2^{-l}$, so $s_l^2 = 4^{-l}$.
- Each $\mu_l$ is a finite set of atoms, $\mu_l = \sum_{k=1}^{K_l} w_{l,k}\, \delta_{\theta_{l,k}}$,
  and the atoms are parameters.
- Prior: atoms are i.i.d. with every coordinate $N(0, 1/d)$; the weights of a level are uniform
  on the simplex.  In high dimension the atoms of a level then have norm near 1 and are nearly
  orthogonal, with high probability.
- A datum is an endpoint seen through Gaussian noise of known variance $\sigma^2$:
  $y = x_L + \sigma \xi$, $\xi \sim N(0, I_d)$.

With $k_t$ the Gaussian density of variance $t$, the data law at $t = \sigma^2$ is

$$p_t(y \mid \mu) = \int k_t\big(y - e(\theta_1, \dots, \theta_L)\big)\, d\mu_1(\theta_1) \cdots d\mu_L(\theta_L).$$

The unknowns are the measures $\mu_1, \dots, \mu_L$, that is the support sizes $K_l$, the atoms
and the weights; the data are $y_1, \dots, y_N$.  What is
to be recovered is the **endpoint law** (the law of $x_L$): a fit is judged by its KL divergence
from the true endpoint law, not by agreement level by level.

## 2. What follows from the model alone

1. **Likelihood.**  $\mathcal L_t(\mu) = -\sum_n \log p_t(y_n \mid \mu)$.  Each $\mu_l$ enters
   linearly inside the logarithm, so $\mathcal L_t$ is convex in each $\mu_l$ with the others
   fixed, and not jointly.
2. **First variation.**  $g_l(\theta) = \frac{1}{N} \sum_n p_t(y_n \mid \theta_l = \theta) / p_t(y_n)$.
   With the other levels fixed, $\mu_l$ is optimal iff $g_l \le 1$ everywhere, with equality on
   its support.
3. **Descent.**  Mass: $\dot w = w\,(g_l - 1)$.  Position: $\dot\theta = \nabla g_l(\theta)$.
   Started from finitely many atoms the flow keeps their number; its fixed points have
   $g_l = 1$ and $\nabla g_l = 0$ on the atoms.  The condition $g_l \le 1$ off the atoms is
   not enforced by the flow.
4. **Temperature.**  Replace $\sigma^2$ by $t \ge \sigma^2$.  For large $t$ one atom per level
   is optimal; structure appears as $t$ falls to $\sigma^2$.  The data have noise $\sigma^2$,
   so $t > \sigma^2$ is a search device and not a model of the data: claims are made only at
   $t = \sigma^2$.
5. **What the likelihood does not determine.**  It sees only the endpoint law.  How structure
   is divided among the levels is not fixed by it.
6. **Evidence.**  With the prior of §1, supports of different size are compared by integrating
   the atoms and weights out.  A birth is a change of $K_l$, and it is judged by the evidence.

## 3. Open decisions (the user's; settle before writing code)

Decided and moved to §1–2: the prior on $\mu_l$ (atoms as i.i.d. draws, evidence), the scales,
and the meaning of $t > \sigma^2$.

1. **What divides structure among the levels** (§2.5).  Proposed in `ALGORITHM.md` §4.4: the
   prior, through the evidence compared across levels.  Not tested.
2. **How the condition $g_l \le 1$ off the atoms is checked**, given that $\theta$ has $d$ or
   $d + d^2$ coordinates.  Proposed in `ALGORITHM.md` §4.2: zero-weight atoms started from the
   worst-explained data.  How many starts are enough is open.
3. **How $t$ is lowered.**  Proposed in `ALGORITHM.md` §7: to the next accepted birth and no
   further.  Not tested.
4. **Whether the scales should be $s_l = \sqrt2^{\,-l}$ instead.**  It doubles the levels above
   the noise and leaves no margin between levels below $d$ of a few hundred.
5. **When two atoms count as merged, and a weight as lost.**

## 4. Direction for an algorithm (a sketch; nothing here is decided)

1. At fixed atoms and fixed $t$: descend (§2.3) to a fixed point.  The EM step is one such
   descent: weights $w \leftarrow w\, g_l$, positions by maximizing the frozen-responsibility
   objective.
2. Check $g_l \le 1$ off the atoms (§2.2).  Where it fails, put mass there and return to 1.
3. When it holds, lower $t$; stop at $\sigma^2$.

Step 2 needs an acceptance test, and by §2.6 it is the evidence.  `ALGORITHM.md` works this
sketch out; its parts that answer §3 are proposals until decided there.

## 5. Working rules

- Every component of the code names the line of this page it implements.  Whatever cannot
  (a tolerance, a factor, a threshold) is listed in §6 with its reason.
- Exact first: scenes small enough to enumerate every path, so that no behavior comes from
  sampling.  Sampling comes later, as an approximation that must reproduce the exact results.
- This page changes only by the user's decision; a decision made is moved from §3 into §1–2.

Carried over from the earlier project at the user's standing request (delete any that should
not apply here):

- Formulas in chat as `$...$` / `$$...$$`.  Say "input states of level $l$".  $x_0$ is the origin.
- The state is translated in plain Euclidean space, $x_l = x_{l-1} + z_l$; no lifted, group or
  contraction constructions.
- float32 only.
- GPU: one run at a time; never pause or benchmark against a live run.

## 6. Heuristics in use

None yet.
