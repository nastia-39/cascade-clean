"""Which held-out points carry the divergence of a fit: for each, the true path, how many
training points lie on that path, and how far the fit's best endpoint is from the true one.

    python outliers.py <scene.npz> --sigma 1e-5 --fit runs/l2_f32/fit.npz | --earlier <final.npz>
"""

import argparse

import jax.numpy as jnp
import numpy as np

import clean  # noqa: F401
from clean.model import State, from_atoms, geometry, responsibilities
from clean.scene import load_earlier, truth_state

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("--sigma", type=float, required=True)
ap.add_argument("--fit")
ap.add_argument("--earlier")
args = ap.parse_args()
thetas, weights, y, held, scales = load_earlier(args.scene)
d = y.shape[1]
L = len(thetas)
if args.fit:
    z = np.load(args.fit)
    fit = State(*[tuple(jnp.asarray(z[f"{n}_{i}"].astype(np.float32) if n != "on" else z[f"{n}_{i}"]) for i in range(L)) for n in ("theta", "w", "on")])
else:
    z = np.load(args.earlier)
    ft, fw = [], []
    for lv in range(L):
        a, w = z[f"atoms_{lv}"], z[f"weights_{lv}"]
        keep = w > 0
        th = np.zeros((int(keep.sum()), d, d + 1), np.float32)
        th[:, :, 0] = a[keep][:, :d]
        if lv > 0:
            th[:, :, 1:] = a[keep][:, d:].reshape(-1, d, d)
        ft.append(th)
        fw.append(w[keep].astype(np.float32))
    fit = from_atoms(ft, fw, cap=max(t.shape[0] for t in ft))
truth = truth_state(thetas, weights)
sc, t = jnp.asarray(scales), jnp.asarray(args.sigma**2, jnp.float32)
gt, gf = geometry(truth, sc), geometry(fit, sc)


def paths(geo, data):
    nll, r, _ = responsibilities(geo, jnp.asarray(data), t)
    return np.asarray(nll, np.float64), np.asarray(jnp.argmax(r, axis=1))


nt_h, pt_h = paths(gt, held)
nf_h, pf_h = paths(gf, held)
_, pt_y = paths(gt, y)
train_on = np.bincount(pt_y, minlength=gt.e.shape[0])
diff = nf_h - nt_h
order = np.argsort(-diff)
print(f"held-out {held.shape[0]}: KL {diff.mean():.1f}; points above 50 nats: {(diff > 50).sum()}, "
      f"they carry {diff[diff > 50].sum() / diff.sum():.4f} of it; median {np.median(diff):.2f}, "
      f"mean of the rest {diff[diff <= 50].mean():.2f}")
print(f"true paths with no training point: {(train_on[np.asarray(gt.live)] == 0).sum()} of {int(np.asarray(gt.live).sum())}; "
      f"with one: {(train_on[np.asarray(gt.live)] == 1).sum()}")
et, ef = np.asarray(gt.e), np.asarray(gf.e)
for i in order[: min(12, int((diff > 50).sum()))]:
    miss = np.linalg.norm(ef[pf_h[i]] - et[pt_h[i]]) / args.sigma
    print(f"  point {i}: {diff[i]:.3g} nats; true path {pt_h[i]} has {train_on[pt_h[i]]} training points; "
          f"the fit's endpoint is {miss:.3g} σ from the true one")
