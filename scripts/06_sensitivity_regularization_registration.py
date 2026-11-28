"""Prespecified sensitivities: regularization grid and earliest-registration cohort.

Neither setting is chosen from the primary results. Each uses 80 mechanism realizations
and the same objective-perturbation estimator.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from educator_review_dp import config, data  # noqa: E402
from educator_review_dp.objective_perturbation import fit_cms_logistic, predict_proba  # noqa: E402
from educator_review_dp.review import alert_mask, labels_from_scores, signed_scores, tie_keys  # noqa: E402

RAW = config.RAW
EPSILONS = [0.5, 1.0, 2.0, 4.0, 8.0]
N_REAL = 80
REGULARIZATION_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)


def earliest_frame():
    original = data.one_registration

    def _earliest(frame):
        frame = frame.copy()
        frame["_ord"] = frame["date_registration"].fillna(10**9)
        frame = frame.sort_values(["id_student", "_ord", "code_module", "code_presentation"])
        return frame.groupby("id_student", as_index=False).head(1).reset_index(drop=True)

    data.one_registration = _earliest
    try:
        return data.build_model_frame(RAW)
    finally:
        data.one_registration = original


def fit_setting(frame, C, tag, master):
    x = frame[data.FEATURE_NAMES].to_numpy(float)
    y = frame["y"].to_numpy(int)
    ids = frame["id_student"].to_numpy()
    folds = [(tr, te) for tr, te in GroupKFold(5).split(x, y, ids)]
    proba_ref = np.zeros(len(y))
    coef_ref = np.zeros((5, x.shape[1]))
    for fold, (tr, te) in enumerate(folds):
        model = LogisticRegression(C=C, solver="lbfgs", fit_intercept=True, max_iter=500)
        model.fit(x[tr], y[tr])
        proba_ref[te] = model.predict_proba(x[te])[:, list(model.classes_).index(1)]
        coef_ref[fold] = model.coef_.ravel()
    keys = tie_keys(ids)
    ref_alert = np.zeros(len(y), dtype=bool)
    direction_ref = np.empty(len(y), dtype=np.int8)
    for fold, (_tr, te) in enumerate(folds):
        ref_alert[te], _ = alert_mask(proba_ref[te], keys[te], 0.15)
        direction_ref[te], _, _ = labels_from_scores(signed_scores(x[te], coef_ref[fold]))
    rows = []
    for ei, eps in enumerate(EPSILONS):
        aucs, jacs, discs = [], [], []
        for r in range(N_REAL):
            proba = np.zeros(len(y))
            direction = np.empty(len(y), dtype=np.int8)
            alert = np.zeros(len(y), dtype=bool)
            for fold, (tr, te) in enumerate(folds):
                rng = np.random.default_rng(np.random.SeedSequence([master, ei, r, fold, int(round(C * 100))]))
                fit = fit_cms_logistic(x[tr], y[tr], epsilon=eps, C=C, data_norm=1.0, rng=rng)
                proba[te] = predict_proba(x[te], fit["coef"], fit["intercept"])
                direction[te], _, _ = labels_from_scores(signed_scores(x[te], fit["coef"]))
                alert[te], _ = alert_mask(proba[te], keys[te], 0.15)
            fold_auc = [roc_auc_score(y[te], proba[te]) for _tr, te in folds]
            joint = ref_alert & alert
            union = ref_alert | alert
            aucs.append(float(np.mean(fold_auc)))
            jacs.append(float(joint.sum() / max(union.sum(), 1)))
            discs.append(float(np.mean(direction_ref[joint] != direction[joint])) if joint.any() else np.nan)
        ref_auc = float(np.mean([roc_auc_score(y[te], proba_ref[te]) for _tr, te in folds]))
        row = {"tag": tag, "C": C, "epsilon": eps, "ref_auc": ref_auc, "auc": float(np.mean(aucs)), "jaccard": float(np.mean(jacs)), "discordance": float(np.nanmean(discs)), "n": N_REAL}
        print(tag, row, flush=True)
        rows.append(row)
    return rows


def _regularization(C):
    frame = data.build_model_frame(RAW)
    return fit_setting(frame, C, "regularization", config.REGULARIZATION_SEED)


def _earliest(_unused):
    frame = earliest_frame()
    print("earliest_n", len(frame), float(frame.y.mean()), flush=True)
    return fit_setting(frame, 1.0, "earliest_registration", config.REGISTRATION_SEED)


def main():
    started = time.time()
    config.SENSITIVITY.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("N_WORKERS", 4))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_regularization, C) for C in REGULARIZATION_GRID]
        futures.append(pool.submit(_earliest, None))
        for future in futures:
            rows.extend(future.result())
    pd.DataFrame(rows).to_csv(config.SENSITIVITY / "sensitivity.csv", index=False)
    print("SENSITIVITY_DONE", round(time.time() - started), flush=True)


if __name__ == "__main__":
    main()
