"""Determinism check: refit one private model and compare it with the stored grid.

Refits realization 0 at epsilon = 2 on fold 0 and compares the coefficients with
the grid written by ``01_fit_primary.py`` (stored in float32). Takes seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.model_selection import GroupKFold

from educator_review_dp import config  # noqa: E402
from educator_review_dp.objective_perturbation import fit_cms_logistic  # noqa: E402


def main() -> None:
    z = np.load(config.GRID_NPZ)
    x = z["x"].astype(float)
    y = z["y"].astype(int)
    ids = z["ids"]
    folds = list(GroupKFold(n_splits=5).split(x, y, ids))
    tr, _te = folds[0]
    rng = np.random.default_rng(np.random.SeedSequence([config.MASTER_SEED, 0, 2, 0]))
    fit = fit_cms_logistic(x[tr], y[tr], epsilon=2.0, C=1.0, data_norm=1.0, rng=rng, max_iter=200)
    stored = z["coefs"][2, 0, 0].astype(np.float32)
    gap = float(np.max(np.abs(fit["coef"].astype(np.float32) - stored)))
    print(f"converged={fit['success']}  grad_norm={fit['grad_norm']:.3e}  float32 coefficient gap={gap:.3e}")
    if not fit["success"] or gap > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
