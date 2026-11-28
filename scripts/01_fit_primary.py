"""Fit the objective-perturbation grid and the non-private reference.

Streams are independent across epsilon, realization, and fold. A realization is one
privacy draw of the training mechanism, not an independent educational sample.
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from educator_review_dp import config, data  # noqa: E402
from educator_review_dp.objective_perturbation import fit_cms_logistic, predict_proba  # noqa: E402

EPSILONS = config.EPSILONS
N_REALIZATIONS = config.N_REALIZATIONS
MASTER = config.MASTER_SEED
N_WORKERS = int(os.environ.get("N_WORKERS", 8))

X = Y = IDS = FOLDS = None


def _init(x, y, ids, folds):
    global X, Y, IDS, FOLDS
    X, Y, IDS, FOLDS = x, y, ids, folds


def _one(job):
    epsilon_index, realization = job
    epsilon = float(EPSILONS[epsilon_index])
    proba = np.zeros(len(Y), dtype=np.float64)
    coefs = np.zeros((5, X.shape[1]), dtype=np.float64)
    intercepts = np.zeros(5, dtype=np.float64)
    rows = []
    for fold, (tr, te) in enumerate(FOLDS):
        rng = np.random.default_rng(np.random.SeedSequence([MASTER, realization, epsilon_index, fold]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = fit_cms_logistic(X[tr], Y[tr], epsilon=epsilon, C=1.0, data_norm=1.0, rng=rng, max_iter=200)
        counts = {}
        for item in caught:
            key = type(item.message).__name__
            counts[key] = counts.get(key, 0) + 1
        proba[te] = predict_proba(X[te], fit["coef"], fit["intercept"])
        coefs[fold] = fit["coef"]
        intercepts[fold] = fit["intercept"]
        rows.append(
            {
                "epsilon": epsilon,
                "realization": int(realization),
                "fold": fold,
                "n_iter": fit["n_iter"],
                "success": fit["success"],
                "grad_norm": fit["grad_norm"],
                "max_abs_coef": float(np.max(np.abs(fit["coef"]))),
                "intercept": fit["intercept"],
                "noise_norm": fit["noise_norm"],
                "epsilon_prime": fit["calibration"]["epsilon_prime"],
                "delta": fit["calibration"]["delta"],
                "n_warnings": int(sum(counts.values())),
                "warning_classes": "|".join(f"{k}:{v}" for k, v in sorted(counts.items())),
                "proba_finite": bool(np.isfinite(proba[te]).all()),
            }
        )
    return epsilon_index, realization, proba, coefs, intercepts, rows


def main():
    config.PRIMARY.mkdir(parents=True, exist_ok=True)
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    frame = data.build_model_frame(config.RAW)
    x = frame[data.FEATURE_NAMES].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=int)
    ids = frame["id_student"].to_numpy()
    folds = [(tr, te) for tr, te in GroupKFold(n_splits=5).split(x, y, ids)]
    proba_ref = np.zeros(len(y))
    coef_ref = np.zeros((5, x.shape[1]))
    intercept_ref = np.zeros(5)
    for fold, (tr, te) in enumerate(folds):
        model = LogisticRegression(C=1.0, solver="lbfgs", fit_intercept=True, max_iter=500)
        model.fit(x[tr], y[tr])
        proba_ref[te] = model.predict_proba(x[te])[:, 1]
        coef_ref[fold] = model.coef_.ravel()
        intercept_ref[fold] = float(model.intercept_.ravel()[0])
    jobs = [(ei, r) for ei in range(len(EPSILONS)) for r in range(N_REALIZATIONS)]
    proba = np.zeros((len(EPSILONS), N_REALIZATIONS, len(y)), dtype=np.float32)
    coefs = np.zeros((len(EPSILONS), N_REALIZATIONS, 5, x.shape[1]), dtype=np.float32)
    intercepts = np.zeros((len(EPSILONS), N_REALIZATIONS, 5), dtype=np.float32)
    diagnostics = []
    done = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init, initargs=(x, y, ids, folds)) as pool:
        for epsilon_index, realization, p, c, b, rows in pool.map(_one, jobs, chunksize=4):
            proba[epsilon_index, realization] = p
            coefs[epsilon_index, realization] = c
            intercepts[epsilon_index, realization] = b
            diagnostics.extend(rows)
            done += 1
            if done % 100 == 0:
                print(f"completed {done}/{len(jobs)} in {time.time()-started:.0f}s", flush=True)
    np.savez_compressed(
        config.GRID_NPZ,
        proba_dp=proba,
        coefs=coefs,
        intercepts=intercepts,
        proba_ref=proba_ref,
        coef_ref=coef_ref,
        intercept_ref=intercept_ref,
        y=y,
        ids=ids,
        x=x,
        module=frame["code_module"].to_numpy(),
        presentation=frame["code_presentation"].to_numpy(),
        epsilons=EPSILONS,
        n_realizations=N_REALIZATIONS,
        master_seed=MASTER,
    )
    pd.DataFrame(diagnostics).to_csv(config.PRIMARY / "fit_diagnostics.csv", index=False)
    print(f"GRID_DONE {time.time()-started:.0f}s invalid {(pd.DataFrame(diagnostics).success == False).sum()}", flush=True)


if __name__ == "__main__":
    main()
