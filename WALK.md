# The Langevin cascade, as it runs now

What `src/langevin/run.py` does with the flags of runs `4aafca10` (2 levels) and `0f655127`
(5 levels): `--each --seen --noised --noise 1 --prior 1 --mass 1 --dirichlet 1`.

## Model and state

- Levels $l = 0, \dots, L-1$ with known scales $s_l = 2^{-(l+1)}$.
- Each level has $Q$ atoms. Atom $k$ of level $l$ is a position $\theta_{l,k} \in \mathbb R^d$ and a
  logit $z_{l,k}$; the weights are $w_l = \mathrm{softmax}(z_l)$.
- A path $\kappa = (\kappa_0, \dots, \kappa_{L-1})$ picks one atom per level. Starting from
  $x_0 = 0$ it ends at $e_\kappa = \sum_l s_l\, \theta_{l,\kappa_l}$ with probability
  $\pi_\kappa = \prod_l w_{l,\kappa_l}$.
- The state of the walk is all positions and all logits together, $L\,Q\,(d+1)$ numbers.
  $Q$ is fixed and larger than needed ($Q = 50$ for a truth of 5 atoms per level).

## 1. The objective

At temperature $t$, with $k_t$ the Gaussian density of variance $t$ and $\tilde y_n$ the
noised data of §4:

$$F_t(\theta, z) = -\sum_{n=1}^{N} \log \sum_{\kappa} \pi_\kappa\, k_t(\tilde y_n - e_\kappa)
\;+\; \frac{\gamma d}{2} \sum_{l,k} \|\theta_{l,k}\|^2
\;-\; \alpha \sum_{l,k} \log w_{l,k}(z).$$

- First term: the data. The sum over paths runs over the $S$ paths kept for datum $n$
  (its heaviest ones, refreshed every step), or over all $Q^L$ paths with `--all-paths`.
- Second term: the prior of the atoms, every coordinate $N(0, 1/d)$, at $\gamma = 1$.
- Third term: the prior of the weights written in the logits. At $\alpha = 1$ the weights of a
  level are uniform on the simplex.

The walk samples $e^{-F_t/\varepsilon}$ with $\varepsilon = 1$: the posterior of the atoms and
the weights at kernel variance $t$.

## 2. The metric

Each coordinate moves at its own speed $D = c / G$, with $c = 0.1$ and $G$ the curvature the
data that are there give it, plus the prior's. With $r_{n,k}$ the share of datum $n$ held by
atom $k$ of level $l$, and $a_{n,k} \in \mathbb R^d$ the gradient of datum $n$'s log-density in
$\theta_{l,k}$, $a_{n,k} = \frac{s_l}{t} \sum_{\kappa \ni k} r_{n,\kappa}\, (\tilde y_n - e_\kappa)$:

$$G^{\theta}_{l,k,i} = \gamma d + \sum_n a_{n,k,i}^2, \qquad
G^{z}_{l,k} = \alpha\,(1 + Q\, w_{l,k}) + \sum_n (r_{n,k} - w_{l,k})^2 .$$

This is the empirical Fisher information, coordinate by coordinate (diagonal). It depends on
the state only, not on anything drawn, which is why it needs kept paths and refuses drawn ones.

## 3. The step

One Euler step of Langevin dynamics with a state-dependent diagonal metric, for every
coordinate $x$ (a position coordinate or a logit) at once:

$$x \;\leftarrow\; x \;-\; D\, \frac{\partial F_t}{\partial x} \;+\; \varepsilon\, \frac{\partial D}{\partial x}
\;+\; \sqrt{2\, \varepsilon\, D}\; \xi, \qquad \xi \sim N(0, 1).$$

- The drift $-D\, \partial F_t / \partial x$ is the gradient of the one objective above.
- The correction $\varepsilon\, \partial D/\partial x = -\varepsilon\, c\, (\partial G/\partial x)/G^2$
  is what keeps $e^{-F_t/\varepsilon}$ the law of the walk when $D$ varies with the state. It is
  computed in closed form from the same per-datum sums as $G$.
- The noise has variance $2 \varepsilon D$ per step, tied to the drift through the same $D$.
- After the step the logits of a level are shifted so their weights sum to one, and floored.
- Each datum's list of $S$ paths is then refreshed against the new state.

Nothing else moves the state: no births, deaths, merges or relocation moves.

## 4. The data noising

At temperature $t$ the walk sees

$$\tilde y_n = y_n + \sqrt{t - \sigma^2}\; \xi_n, \qquad \xi_n \sim N(0, I_d),$$

with one $\xi_n$ per datum, drawn once and kept for the whole run; only its scale changes
with $t$. At $t = \sigma^2$ the data are the data.

Reason: replacing $\sigma^2$ by $t$ in the kernel passes the model through the heat flow for
time $t - \sigma^2$. The data are passed through the same flow, so the model at $t$ is fitted
to data it describes. Without this the kernel is wider than the data, any atom that adds
spread is penalised in proportion to $s_l^2$, and each new structure goes to the finest level.

## 5. The schedule

- Start: $t_0 = 100 \times$ the largest eigenvalue of the covariance of the data. Atoms start
  as draws from the prior with equal weights (the start is forgotten within the first block).
- Cooling: $t \leftarrow t \cdot 4^{-1/8} \approx 0.84\, t$, down to $t = \sigma^2$.
- At each $t$: blocks of 200 steps. The temperature is lowered when both hold:
  - the mean of $F_t$ over a block fell by at most 2 nats from the block before;
  - the mean drift over the block is within 4 standard deviations of what noise alone
    would give, for every coordinate.

  At most 50 blocks are spent at one $t$.
- End: at $t = \sigma^2$. The fit is scored there by its KL divergence from the true endpoint
  law on held-out data.

## Settings of the two runs

| | 2 levels (`4aafca10`) | 5 levels (`0f655127`) |
|---|---|---|
| Truth | $K = (5, 5)$ | $K = (5, 5, 5, 5, 5)$ |
| $d$, $N$, $Q$, $\sigma$ | 15, 2000, 50, $10^{-5}$ | 15, 2000, 50, $10^{-5}$ |
| Paths per datum | all 2500 | 16 kept of $50^5$ |
| Time | 668 s | 219 s |
| Loaded atoms per level at the end | 5, 5 | 5, 5, 5, 5, 5 |
| Held-out KL (nats) | 0.11 ± 0.02 | 0.28 ± 0.03 |

One seed each.
