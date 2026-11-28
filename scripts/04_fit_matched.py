"""Deterministic reference trained with the private objective but zero noise (b = 0).

The matched reference isolates the effect of the noise draw from the effect of the
private objective: it uses the same regularization and the same linear-term-free
loss as the private fits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from educator_review_dp import config  # noqa: E402
from educator_review_dp.objective_perturbation import fit_cms_matched, objective_gap_is_only_linear_term  # noqa: E402

OUT = config.MATCHED


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(config.GRID_NPZ)
    x = z["x"]
    y = z["y"]
    ids = z["ids"]
    folds = list(GroupKFold(n_splits=5).split(x, y, ids))
    epsilons = [float(v) for v in z["epsilons"]]

    # The matched and private objectives must differ only by the linear noise term.
    tr0, _te0 = folds[0]
    rng = np.random.default_rng(0)
    noise = rng.normal(size=x.shape[1] + 1)
    theta = rng.normal(size=x.shape[1] + 1)
    gaps = {str(eps): objective_gap_is_only_linear_term(x[tr0], y[tr0], eps, 1.0, 1.0, noise, theta) for eps in epsilons}
    if max(gaps.values()) > 1e-10:
        raise SystemExit(f"MATCHED_OBJECTIVE_GATE FAIL {gaps}")

    coef_m = np.zeros((len(epsilons), 5, x.shape[1]))
    intercept_m = np.zeros((len(epsilons), 5))
    proba_m = np.zeros((len(epsilons), len(y)))
    diag_rows = []
    for ei, eps in enumerate(epsilons):
        for fold, (tr, te) in enumerate(folds):
            fit = fit_cms_matched(x[tr], y[tr], epsilon=eps, C=1.0, data_norm=1.0, max_iter=200)
            if not fit["success"] or not np.isfinite(fit["grad_norm"]):
                raise SystemExit(f"matched fit failed eps={eps} fold={fold}")
            coef_m[ei, fold] = fit["coef"]
            intercept_m[ei, fold] = fit["intercept"]
            raw = x[te] @ fit["coef"] + fit["intercept"]
            proba_m[ei, te] = 1.0 / (1.0 + np.exp(-raw))
            cal = fit["calibration"]
            diag_rows.append(
                {
                    "epsilon": eps,
                    "fold": fold,
                    "n_train": fit["n_train"],
                    "success": fit["success"],
                    "n_iter": fit["n_iter"],
                    "grad_norm": fit["grad_norm"],
                    "objective": fit["objective"],
                    "intercept": fit["intercept"],
                    "max_abs_coef": float(np.max(np.abs(fit["coef"]))),
                    "epsilon_prime": cal["epsilon_prime"],
                    "delta": cal["delta"],
                    "lambda": cal["lambda"],
                    "lam_total": fit["lam_total"],
                    "noise_beta": cal["noise_beta"],
                    "radius": cal["radius"],
                    "c_alg": cal["c_alg"],
                }
            )
        print("fitted", eps, flush=True)

    # Deterministic models with Delta=0 must coincide across epsilon.
    coincide = {}
    for ei, eps in enumerate(epsilons):
        if diag_rows[ei * 5]["delta"] == 0.0:
            coincide[str(eps)] = float(np.max(np.abs(coef_m[ei] - coef_m[1])) + np.max(np.abs(intercept_m[ei] - intercept_m[1])))

    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        config.MATCHED_NPZ,
        coef=coef_m,
        intercept=intercept_m,
        proba=proba_m,
        epsilons=np.array(epsilons),
        objective_identity_gap=json.dumps(gaps),
    )
    pd.DataFrame(diag_rows).to_csv(OUT / "cms_matched_diagnostics.csv", index=False)
    print("MATCHED_FIT_DONE", flush=True)


if __name__ == "__main__":
    main()
