"""Score a fit of the earlier project with this project's divergence, on the same held-out data.

    python compare_earlier.py <scene.npz> <snapshot.npz> --sigma 1e-5
"""

import argparse

import numpy as np

import clean  # noqa: F401
from clean.model import from_atoms
from clean.scene import divergence, load_earlier, nll, truth_state

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("snapshot")
ap.add_argument("--sigma", type=float, required=True)
args = ap.parse_args()
thetas, weights, y, held, scales = load_earlier(args.scene)
d = y.shape[1]
z = np.load(args.snapshot)
fit_t, fit_w = [], []
for lv in range(len(thetas)):
    a, w = z[f"atoms_{lv}"], z[f"weights_{lv}"]
    keep = w > 0
    th = np.zeros((int(keep.sum()), d, d + 1), np.float32)
    th[:, :, 0] = a[keep][:, :d]
    if lv > 0:
        th[:, :, 1:] = a[keep][:, d:].reshape(-1, d, d)
    fit_t.append(th)
    fit_w.append(w[keep].astype(np.float32))
truth = truth_state(thetas, weights)
fit = from_atoms(fit_t, fit_w, cap=max(t.shape[0] for t in fit_t))
kl, se = divergence(truth, fit, held, scales, args.sigma**2)
print(f"K {[t.shape[0] for t in fit_t]} KL {kl:.1f} ± {se:.1f} nats per datum; "
      f"train nll fit {nll(fit, y, scales, args.sigma**2).mean():.2f} truth {nll(truth, y, scales, args.sigma**2).mean():.2f}")
