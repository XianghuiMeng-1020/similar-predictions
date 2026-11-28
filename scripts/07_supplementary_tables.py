"""Supplementary tables computed from the fitted grid.

Cohort accounting, feature ranges, headline metrics, direction transitions by
category, capacity sweep, a 0.50 probability-threshold sensitivity, pooled queue,
family-normalized evidence, evidence-gap and selection-margin quintiles,
calibration slopes, module heterogeneity, privacy parameters and the matched
deterministic comparison.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from educator_review_dp import config, data  # noqa: E402
from educator_review_dp.objective_perturbation import fit_cms_matched, predict_proba, privacy_calibration  # noqa: E402
from educator_review_dp.review import alert_mask, labels_from_scores, signed_scores, summary, tie_keys  # noqa: E402

FAMILIES = [np.array([0, 1, 2]), np.array([3, 4, 5, 6, 7]), np.array(range(8, 14))]
NAMES = ["engagement", "assessment", "pacing", "human"]
SCALE = math.sqrt(14)


def pct(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q))


def directions_from_coefs(x, folds, coefs):
    """coefs: (realizations, folds, features) or (folds, features)."""
    single = coefs.ndim == 2
    if single:
        coefs = coefs[None, ...]
    n_real, _n_folds, _d = coefs.shape
    out = np.empty((n_real, len(x)), dtype=np.int8)
    for fold, (_tr, te) in enumerate(folds):
        beta = coefs[:, fold]
        xt = x[te]
        blocks = [xt[:, ix] @ beta[:, ix].T for ix in FAMILIES]
        scores = np.stack(blocks, axis=-1)
        evidence = np.maximum(scores, 0.0)
        top = evidence.max(axis=2)
        close = np.abs(evidence - top[..., None]) <= 1e-12
        n_positive = ((evidence > 1e-12) & close).sum(axis=2)
        labels = np.full(top.shape, 3, dtype=np.int8)
        ok = (top > 1e-12) & (n_positive == 1)
        labels[ok] = evidence.argmax(axis=2)[ok].astype(np.int8)
        out[:, te] = labels.T
    return out[0] if single else out


def signed_family(x, folds, coefs, normalize=False):
    scores = np.zeros((len(x), 3))
    for fold, (_tr, te) in enumerate(folds):
        xt = x[te]
        beta = coefs[fold]
        cols = []
        for ix in FAMILIES:
            total = xt[:, ix] @ beta[ix]
            cols.append(total / len(ix) if normalize else total)
        scores[te] = np.column_stack(cols)
    return scores


def alerts_over_realizations(proba, keys, folds, capacity, n_real):
    out = np.zeros((n_real, proba.shape[-1]), dtype=bool)
    for r in range(n_real):
        for _tr, te in folds:
            out[r, te], _ = alert_mask(proba[r, te], keys[te], capacity)
    return out


def cohort_accounting(raw, ids, module, presentation):
    info = pd.read_csv(raw / "studentInfo.csv")
    reg = pd.read_csv(raw / "studentRegistration.csv")
    keys = ["code_module", "code_presentation", "id_student"]
    base = info.merge(reg, on=keys, how="left")
    eligible = base.loc[base["date_unregistration"].isna() | (base["date_unregistration"] > 27)].copy()
    chosen = data.one_registration(eligible)
    kept = pd.DataFrame({"id_student": ids, "code_module": module, "code_presentation": presentation})
    merged = kept.merge(
        chosen[keys + ["date_registration", "final_result"]],
        on=keys,
        how="left",
        indicator=True,
    )
    multi = int((eligible.groupby("id_student").size() > 1).sum())
    excess = int(len(eligible) - eligible["id_student"].nunique())
    dates = pd.to_numeric(merged["date_registration"], errors="coerce")
    return {
        "raw_registration_records": int(len(base)),
        "student_info_rows": int(len(info)),
        "student_registration_rows": int(len(reg)),
        "excluded_unregistration_on_or_before_day_27": int(len(base) - len(eligible)),
        "excluded_on_day_27": int((base["date_unregistration"] == 27).sum()),
        "excluded_before_day_27": int((base["date_unregistration"] < 27).sum()),
        "eligible_registration_records": int(len(eligible)),
        "excess_registrations_removed": excess,
        "learners_with_more_than_one_eligible_registration": multi,
        "max_eligible_registrations": int(eligible.groupby("id_student").size().max()),
        "retained_by_rule": int(len(chosen)),
        "retained_in_grid": int(len(ids)),
        "unique_grid_learners": int(pd.Series(ids).nunique()),
        "grid_matches_rule": bool((merged["_merge"] == "both").all() and len(chosen) == len(ids)),
        "retained_registered_after_day_27": int((dates > 27).sum()),
        "retained_registration_missing": int(dates.isna().sum()),
        "retained_registration_after_day_0": int((dates > 0).sum()),
        "module_presentation_combinations": int(kept.groupby(["code_module", "code_presentation"]).ngroups),
    }


def main():
    out = config.SUPPLEMENTARY
    out.mkdir(parents=True, exist_ok=True)

    z = np.load(config.GRID_NPZ, allow_pickle=True)
    x = z["x"].astype(float)
    y = z["y"].astype(int)
    ids = z["ids"]
    module = z["module"].astype(str)
    presentation = z["presentation"].astype(str)
    proba_dp = z["proba_dp"]
    coefs = z["coefs"].astype(float)
    intercepts = z["intercepts"].astype(float)
    proba_ref = z["proba_ref"].astype(float)
    coef_ref = z["coef_ref"].astype(float)
    intercept_ref = z["intercept_ref"].astype(float)
    epsilons = [float(v) for v in z["epsilons"]]
    n_eps, n_real, n = proba_dp.shape
    folds = [(tr, te) for tr, te in GroupKFold(n_splits=5).split(x, y, ids)]
    keys = tie_keys(ids)

    recon = []
    overlap = []
    fold_rows = []
    for fold, (tr, te) in enumerate(folds):
        pred = predict_proba(x[te], coef_ref[fold], intercept_ref[fold])
        recon.append(float(np.max(np.abs(pred - proba_ref[te]))))
        overlap.append(int(len(set(ids[tr]).intersection(ids[te]))))
        fold_rows.append(
            {
                "fold": fold,
                "n_test": int(len(te)),
                "n_train": int(len(tr)),
                "adverse_rate": float(y[te].mean()),
                "module_presentations": int(pd.DataFrame({"m": module[te], "p": presentation[te]}).drop_duplicates().shape[0]),
            }
        )
    fold_assign_ok = max(recon) < 1e-6 and max(overlap) == 0

    print("cohort", flush=True)
    cohort = cohort_accounting(config.RAW, ids, module, presentation)
    cohort["fold_prediction_max_abs_gap"] = max(recon)
    cohort["train_test_id_overlaps"] = overlap
    cohort["fold_assignment_matches_stored_reference"] = fold_assign_ok
    (out / "cohort_accounting.json").write_text(json.dumps({"cohort": cohort, "folds": fold_rows}, indent=2))

    row_l2 = np.linalg.norm(x, axis=1)
    augmented = np.sqrt(row_l2**2 + 1.0)
    feature_ranges = {
        "n_features": int(x.shape[1]),
        "scale": SCALE,
        "min": x.min(axis=0).tolist(),
        "max": x.max(axis=0).tolist(),
        "max_row_l2": float(row_l2.max()),
        "max_augmented_l2": float(augmented.max()),
        "rows_exceeding_data_norm_1": int((row_l2 > 1 + 1e-8).sum()),
        "rows_exceeding_augmented_sqrt2": int((augmented > math.sqrt(2) + 1e-8).sum()),
        "feature_names": data.FEATURE_NAMES,
    }
    (out / "feature_ranges.json").write_text(json.dumps(feature_ranges, indent=2))

    print("labels", flush=True)
    scores_ref = signed_family(x, folds, coef_ref, normalize=False)
    direction_ref, evidence_ref, reason_ref = labels_from_scores(scores_ref)
    ref_alert = np.zeros(n, dtype=bool)
    for _tr, te in folds:
        ref_alert[te], _ = alert_mask(proba_ref[te], keys[te], 0.15)
    direction_dp = np.empty((n_eps, n_real, n), dtype=np.int8)
    for ei in range(n_eps):
        direction_dp[ei] = directions_from_coefs(x, folds, coefs[ei])
        print("directions", epsilons[ei], flush=True)
    alert_dp = np.empty((n_eps, n_real, n), dtype=bool)
    for ei in range(n_eps):
        alert_dp[ei] = alerts_over_realizations(proba_dp[ei], keys, folds, 0.15, n_real)
        print("alerts", epsilons[ei], flush=True)

    ref_counts = {NAMES[i]: int((direction_ref[ref_alert] == i).sum()) for i in range(4)}
    reasons = {
        "nonpositive": int(((reason_ref == "nonpositive") & ref_alert).sum()),
        "tie": int(((reason_ref == "tie") & ref_alert).sum()),
        "substantive": int(((reason_ref == "substantive") & ref_alert).sum()),
    }

    due = x[:, 5] * SCALE
    missing = x[:, 7] * SCALE
    no_due = due <= 1e-8
    no_score = missing >= 0.5
    due_but_no_score = (~no_due) & no_score

    def availability(mask, label):
        return {
            "population": label,
            "n": int(mask.sum()),
            "no_assessment_due": int(no_due[mask].sum()),
            "no_available_early_score": int(no_score[mask].sum()),
            "assessment_due_but_no_early_score": int(due_but_no_score[mask].sum()),
        }

    availability_rows = [
        availability(np.ones(n, dtype=bool), "full_retained_cohort"),
        availability(ref_alert, "reference_review_list"),
    ]
    pd.DataFrame(availability_rows).to_csv(out / "assessment_availability.csv", index=False)

    headline_rows = []
    e2e_rows = []
    transition_rows = []
    mechanism_rows = []
    category_rows = []
    runlevel_rows = []
    for ei, eps in enumerate(epsilons):
        aucs, briers, agreements, jacs, discs, joints = [], [], [], [], [], []
        same = different = dropped = 0.0
        trans = np.zeros((4, 4))
        mech = {"activity_to_activity": 0, "activity_to_human": 0, "human_to_activity": 0, "changes": 0}
        run_shares = []
        for r in range(n_real):
            fold_auc, fold_brier = [], []
            for _tr, te in folds:
                fold_auc.append(roc_auc_score(y[te], proba_dp[ei, r, te]))
                fold_brier.append(brier_score_loss(y[te], proba_dp[ei, r, te]))
            joint = ref_alert & alert_dp[ei, r]
            union = ref_alert | alert_dp[ei, r]
            aucs.append(float(np.mean(fold_auc)))
            briers.append(float(np.mean(fold_brier)))
            agreements.append(float(np.mean(ref_alert == alert_dp[ei, r])))
            jacs.append(float(joint.sum() / union.sum()))
            discs.append(float(np.mean(direction_ref[joint] != direction_dp[ei, r, joint])) if joint.any() else np.nan)
            joints.append(int(joint.sum()))
            dropped += float((ref_alert & ~alert_dp[ei, r]).sum())
            same += float((joint & (direction_ref == direction_dp[ei, r])).sum())
            different += float((joint & (direction_ref != direction_dp[ei, r])).sum())
            a = direction_ref[joint]
            b = direction_dp[ei, r, joint]
            for i in range(4):
                for j in range(4):
                    trans[i, j] += np.sum((a == i) & (b == j))
            changed = a != b
            if changed.any():
                aa = (a[changed] < 3) & (b[changed] < 3)
                ah = (a[changed] < 3) & (b[changed] == 3)
                ha = (a[changed] == 3) & (b[changed] < 3)
                mech["activity_to_activity"] += int(aa.sum())
                mech["activity_to_human"] += int(ah.sum())
                mech["human_to_activity"] += int(ha.sum())
                mech["changes"] += int(changed.sum())
            shares = {}
            for i, name in enumerate(NAMES):
                denom = int((a == i).sum())
                shares[name + "_joint"] = denom
                if denom:
                    shares[name + "_same"] = float(np.mean(b[a == i] == i))
                else:
                    shares[name + "_same"] = np.nan
            run_shares.append(shares)
        total_ref = float(ref_alert.sum())
        headline_rows.append(
            {
                "epsilon": eps,
                "n": n_real,
                "auc_mean": float(np.mean(aucs)),
                "auc_p025": pct(aucs, 2.5),
                "auc_p975": pct(aucs, 97.5),
                "brier_mean": float(np.mean(briers)),
                "brier_p025": pct(briers, 2.5),
                "brier_p975": pct(briers, 97.5),
                "agreement_mean": float(np.mean(agreements)),
                "jaccard_mean": float(np.mean(jacs)),
                "jaccard_p025": pct(jacs, 2.5),
                "jaccard_p975": pct(jacs, 97.5),
                "discordance_mean": float(np.nanmean(discs)),
                "discordance_p025": pct(discs, 2.5),
                "discordance_p975": pct(discs, 97.5),
                "joint_n_mean": float(np.mean(joints)),
                "auc_mean_first_200": float(np.mean(aucs[:200])),
                "discordance_mean_first_200": float(np.nanmean(discs[:200])),
                "auc_p025_first_200": pct(aucs[:200], 2.5),
                "auc_p975_first_200": pct(aucs[:200], 97.5),
                "discordance_p025_first_200": pct(discs[:200], 2.5),
                "discordance_p975_first_200": pct(discs[:200], 97.5),
            }
        )
        e2e_rows.append(
            {
                "epsilon": eps,
                "reference_alerts": int(total_ref),
                "leave_share": dropped / n_real / total_ref,
                "same_share": same / n_real / total_ref,
                "different_share": different / n_real / total_ref,
                "partition_sum": (dropped + same + different) / n_real / total_ref,
                "mean_joint": float(np.mean(joints)),
            }
        )
        for i, src in enumerate(NAMES):
            row_total = trans[i].sum()
            category_rows.append(
                {
                    "epsilon": eps,
                    "reference_category": src,
                    "unique_reference_alerts": ref_counts[src],
                    "pooled_joint_learner_runs": int(row_total),
                    "mean_joint_per_run": float(row_total / n_real),
                    **{f"to_{NAMES[j]}": float(trans[i, j] / row_total) if row_total else None for j in range(4)},
                    **{f"count_to_{NAMES[j]}": int(trans[i, j]) for j in range(4)},
                }
            )
            for j, dst in enumerate(NAMES):
                transition_rows.append(
                    {
                        "epsilon": eps,
                        "from": src,
                        "to": dst,
                        "pooled_count": int(trans[i, j]),
                        "row_share": float(trans[i, j] / row_total) if row_total else None,
                    }
                )
        changes = mech["changes"]
        mechanism_rows.append(
            {
                "epsilon": eps,
                "changed_learner_runs": changes,
                "activity_to_activity": mech["activity_to_activity"] / changes if changes else None,
                "activity_to_human": mech["activity_to_human"] / changes if changes else None,
                "human_to_activity": mech["human_to_activity"] / changes if changes else None,
            }
        )
        frame = pd.DataFrame(run_shares)
        for name in NAMES:
            valid = frame[name + "_same"].dropna()
            runlevel_rows.append(
                {
                    "epsilon": eps,
                    "reference_category": name,
                    "runs_with_joint_members": int(valid.size),
                    "runs_with_zero_joint": int(n_real - valid.size),
                    "mean_of_run_retention_rates": float(valid.mean()) if len(valid) else None,
                }
            )
        print("metrics", eps, headline_rows[-1]["auc_mean"], headline_rows[-1]["jaccard_mean"], flush=True)

    ref_metrics = {
        "auc": float(np.mean([roc_auc_score(y[te], proba_ref[te]) for _tr, te in folds])),
        "brier": float(np.mean([brier_score_loss(y[te], proba_ref[te]) for _tr, te in folds])),
        "reference_alerts": int(ref_alert.sum()),
        "direction_counts": ref_counts,
        "human_reasons": reasons,
        "direction_proportions": {k: v / ref_alert.sum() for k, v in ref_counts.items()},
    }
    pd.DataFrame(headline_rows).to_csv(out / "headline.csv", index=False)
    pd.DataFrame(e2e_rows).to_csv(out / "end_to_end.csv", index=False)
    pd.DataFrame(transition_rows).to_csv(out / "transitions.csv", index=False)
    pd.DataFrame(category_rows).to_csv(out / "category_transitions.csv", index=False)
    pd.DataFrame(mechanism_rows).to_csv(out / "change_decomposition.csv", index=False)
    pd.DataFrame(runlevel_rows).to_csv(out / "category_runlevel_retention.csv", index=False)
    (out / "reference_metrics.json").write_text(json.dumps(ref_metrics, indent=2))

    print("sensitivity rules", flush=True)
    capacity_rows = []
    for capacity in np.round(np.arange(0.05, 0.31, 0.05), 2):
        ref = np.zeros(n, dtype=bool)
        list_sizes = []
        for _tr, te in folds:
            mask, k = alert_mask(proba_ref[te], keys[te], float(capacity))
            ref[te] = mask
            list_sizes.append(k)
        for ei, eps in enumerate(epsilons):
            if eps not in (2.0, 8.0):
                continue
            jacs, discs, leaves = [], [], []
            for r in range(200):
                alt = np.zeros(n, dtype=bool)
                for _tr, te in folds:
                    alt[te], _ = alert_mask(proba_dp[ei, r, te], keys[te], float(capacity))
                joint = ref & alt
                union = ref | alt
                jacs.append(joint.sum() / union.sum())
                discs.append(np.mean(direction_ref[joint] != direction_dp[ei, r, joint]) if joint.any() else np.nan)
                leaves.append((ref & ~alt).sum() / ref.sum())
            capacity_rows.append(
                {
                    "capacity": float(capacity),
                    "epsilon": eps,
                    "reference_list_size": int(ref.sum()),
                    "fold_list_sizes": list_sizes,
                    "runs": 200,
                    "jaccard": float(np.mean(jacs)),
                    "discordance": float(np.nanmean(discs)),
                    "leave_share": float(np.mean(leaves)),
                }
            )
    pd.DataFrame(capacity_rows).to_csv(out / "capacity.csv", index=False)

    def threshold_mask(p):
        return p >= 0.50

    thr_ref = threshold_mask(proba_ref)
    thr_rows = []
    for ei, eps in enumerate(epsilons):
        jacs, discs, joints = [], [], []
        for r in range(n_real):
            alt = threshold_mask(proba_dp[ei, r])
            joint = thr_ref & alt
            union = thr_ref | alt
            jacs.append(joint.sum() / max(union.sum(), 1))
            joints.append(int(joint.sum()))
            discs.append(np.mean(direction_ref[joint] != direction_dp[ei, r, joint]) if joint.any() else np.nan)
        thr_rows.append(
            {
                "epsilon": eps,
                "reference_alerts": int(thr_ref.sum()),
                "mean_jaccard": float(np.mean(jacs)),
                "mean_discordance": float(np.nanmean(discs)),
                "mean_joint_n": float(np.mean(joints)),
                "runs": n_real,
            }
        )
    pd.DataFrame(thr_rows).to_csv(out / "threshold_050.csv", index=False)

    ref_pool, pooled_k = alert_mask(proba_ref, keys, 0.15)
    pooled_rows = []
    for ei, eps in enumerate(epsilons):
        jacs, discs = [], []
        for r in range(n_real):
            alt, _ = alert_mask(proba_dp[ei, r], keys, 0.15)
            joint = ref_pool & alt
            union = ref_pool | alt
            jacs.append(joint.sum() / union.sum())
            discs.append(np.mean(direction_ref[joint] != direction_dp[ei, r, joint]) if joint.any() else np.nan)
        pooled_rows.append(
            {
                "epsilon": eps,
                "reference_alerts": int(ref_pool.sum()),
                "k": int(pooled_k),
                "jaccard": float(np.mean(jacs)),
                "discordance": float(np.mean(discs)),
            }
        )
    pd.DataFrame(pooled_rows).to_csv(out / "pooled_15.csv", index=False)

    scores_norm = np.maximum(signed_family(x, folds, coef_ref, normalize=True), 0.0)
    dir_norm, _, _ = labels_from_scores(scores_norm)
    norm_counts = {NAMES[i]: int((dir_norm[ref_alert] == i).sum()) for i in range(4)}
    norm_rows = []
    for ei, eps in enumerate(epsilons):
        if eps not in (2.0, 8.0):
            continue
        dir_p = directions_from_coefs_normalized(x, folds, coefs[ei])
        discs = []
        for r in range(n_real):
            joint = ref_alert & alert_dp[ei, r]
            discs.append(np.mean(dir_norm[joint] != dir_p[r, joint]) if joint.any() else np.nan)
        norm_rows.append({"epsilon": eps, "reference_counts": norm_counts, "discordance": float(np.nanmean(discs)), "runs": n_real})
    (out / "normalized_evidence.json").write_text(json.dumps({"counts": norm_counts, "rows": norm_rows}, indent=2))

    substantive = ref_alert & (reason_ref == "substantive")
    evidence_pos = np.maximum(scores_ref, 0.0)
    order_e = np.argsort(-evidence_pos, axis=1)
    gap = evidence_pos[np.arange(n), order_e[:, 0]] - evidence_pos[np.arange(n), order_e[:, 1]]
    members = np.flatnonzero(substantive)
    gaps = gap[members]
    edges = np.quantile(gaps, [0, 0.2, 0.4, 0.6, 0.8, 1])
    edges = edges.copy()
    edges[0] -= 1e-15
    edges[-1] += 1e-15
    bins = np.digitize(gaps, edges[1:-1], right=True)
    gap_rows = []
    for ei, eps in enumerate(epsilons):
        if eps not in (2.0, 8.0):
            continue
        stay = alert_dp[ei][:, members]
        changed = direction_dp[ei][:, members] != direction_ref[members]
        denom = stay.sum(0)
        rate = np.divide((changed & stay).sum(0), denom, out=np.zeros(len(members)), where=denom > 0)
        for b in range(5):
            sel = bins == b
            gap_rows.append(
                {
                    "epsilon": eps,
                    "quintile": b + 1,
                    "n_learners": int(sel.sum()),
                    "gap_min": float(gaps[sel].min()),
                    "gap_max": float(gaps[sel].max()),
                    "mean_conditional_discordance": float(rate[sel].mean()),
                    "learners_with_zero_retention": int((denom[sel] == 0).sum()),
                }
            )
    pd.DataFrame(gap_rows).to_csv(out / "evidence_gap.csv", index=False)

    selection_margin = np.zeros(n)
    for _tr, te in folds:
        _mask, k = alert_mask(proba_ref[te], keys[te], 0.15)
        order = np.argsort(-proba_ref[te])
        cutoff = proba_ref[te][order[k - 1]]
        selection_margin[te] = proba_ref[te] - cutoff
    abs_margin = np.abs(selection_margin)
    sel_rows = []
    for ei, eps in enumerate(epsilons):
        if eps not in (2.0, 8.0):
            continue
        leave = 1.0 - alert_dp[ei][:, ref_alert].mean(axis=0)
        enter = alert_dp[ei][:, ~ref_alert].mean(axis=0)
        for population, mask, rate in (
            ("reference_alert", ref_alert, leave),
            ("reference_nonalert", ~ref_alert, enter),
        ):
            values = abs_margin[mask]
            edges_s = np.quantile(values, [0, 0.2, 0.4, 0.6, 0.8, 1])
            edges_s = edges_s.copy()
            edges_s[0] -= 1e-12
            edges_s[-1] += 1e-12
            sbins = np.digitize(values, edges_s[1:-1], right=True)
            for b in range(5):
                sel = sbins == b
                sel_rows.append(
                    {
                        "epsilon": eps,
                        "population": population,
                        "quintile": b + 1,
                        "n": int(sel.sum()),
                        "mean_turnover": float(rate[sel].mean()) if sel.any() else None,
                    }
                )
    pd.DataFrame(sel_rows).to_csv(out / "selection_margin.csv", index=False)

    logit_ref = np.log(np.clip(proba_ref, 1e-6, 1 - 1e-6) / (1 - np.clip(proba_ref, 1e-6, 1 - 1e-6)))
    ref_cal = LogisticRegression(C=1e12, solver="lbfgs").fit(logit_ref.reshape(-1, 1), y)
    cal_rows = [{"epsilon": "reference", "slope": float(ref_cal.coef_.ravel()[0]), "intercept": float(ref_cal.intercept_.ravel()[0]), "runs": 1}]
    for ei, eps in enumerate(epsilons):
        slopes = []
        for r in range(200):
            p = np.clip(proba_dp[ei, r], 1e-6, 1 - 1e-6)
            logit = np.log(p / (1 - p)).reshape(-1, 1)
            model = LogisticRegression(C=1e12, solver="lbfgs", max_iter=200).fit(logit, y)
            slopes.append(float(model.coef_.ravel()[0]))
        cal_rows.append({"epsilon": eps, "slope": float(np.mean(slopes)), "runs": 200})
        print("calibration", eps, flush=True)
    pd.DataFrame(cal_rows).to_csv(out / "calibration.csv", index=False)

    context_rows = []
    ei = epsilons.index(2.0)
    for name in sorted(set(module)):
        mask = module == name
        joints = [(ref_alert & alert_dp[ei, r] & mask).sum() for r in range(n_real)]
        if float(np.median(joints)) < 100:
            continue
        discs = []
        for r in range(n_real):
            joint = ref_alert & alert_dp[ei, r] & mask
            if joint.sum() >= 30:
                discs.append(float(np.mean(direction_ref[joint] != direction_dp[ei, r, joint])))
        context_rows.append(
            {
                "module": name,
                "n": int(mask.sum()),
                "median_joint": float(np.median(joints)),
                "mean_discordance": float(np.mean(discs)) if discs else None,
                "runs_reported": int(len(discs)),
            }
        )
    pd.DataFrame(context_rows).to_csv(out / "module_sensitivity.csv", index=False)

    diag = pd.read_csv(config.PRIMARY / "fit_diagnostics.csv")
    diag_summary = {
        "rows": int(len(diag)),
        "success_true": int(diag["success"].sum()) if diag["success"].dtype != object else int((diag["success"].astype(str) == "True").sum()),
        "finite_predictions": int(diag["proba_finite"].sum()) if "proba_finite" in diag else None,
        "max_grad_norm": float(diag["grad_norm"].max()),
        "warning_rows": int((diag["n_warnings"] > 0).sum()) if "n_warnings" in diag else None,
    }
    (out / "fit_summary.json").write_text(json.dumps(diag_summary, indent=2))

    privacy_rows = []
    for fold, (tr, _te) in enumerate(folds):
        n_train = int(len(tr))
        for eps in epsilons:
            cal = privacy_calibration(eps, n_train, 1.0, 1.0)
            beta = cal["noise_beta"]
            privacy_rows.append(
                {
                    "fold": fold,
                    "n_train": n_train,
                    "epsilon": eps,
                    "branch": 2.0 * math.log(1.5),
                    "above_branch": bool(cal["delta"] == 0.0),
                    "epsilon_prime": cal["epsilon_prime"],
                    "delta": cal["delta"],
                    "lambda": cal["lambda"],
                    "radius": cal["radius"],
                    "c_alg": cal["c_alg"],
                    "noise_beta": beta,
                    "expected_noise_norm": 15.0 / beta,
                }
            )
    pd.DataFrame(privacy_rows).to_csv(out / "privacy_parameters.csv", index=False)

    print("matched", flush=True)
    matched_rows = []
    for eps in (0.5, 1.0, 2.0):
        proba = np.zeros(n)
        direction = np.empty(n, dtype=np.int8)
        coef_m = np.zeros((5, x.shape[1]))
        for fold, (tr, te) in enumerate(folds):
            fit = fit_cms_matched(x[tr], y[tr], epsilon=eps, C=1.0, data_norm=1.0)
            proba[te] = predict_proba(x[te], fit["coef"], fit["intercept"])
            coef_m[fold] = fit["coef"]
            direction[te], _, _ = labels_from_scores(signed_scores(x[te], fit["coef"]))
        alert = np.zeros(n, dtype=bool)
        for _tr, te in folds:
            alert[te], _ = alert_mask(proba[te], keys[te], 0.15)
        joint = ref_alert & alert
        union = ref_alert | alert
        matched_rows.append(
            {
                "epsilon": eps,
                "auc": float(np.mean([roc_auc_score(y[te], proba[te]) for _tr, te in folds])),
                "jaccard_vs_reference": float(joint.sum() / union.sum()),
                "discordance_vs_reference": float(np.mean(direction_ref[joint] != direction[joint])),
                "delta": privacy_calibration(eps, int(len(folds[0][0])), 1.0, 1.0)["delta"],
            }
        )
        if eps == 2.0:
            discs = []
            for r in range(n_real):
                both = alert & alert_dp[ei, r]
                discs.append(np.mean(direction[both] != direction_dp[ei, r, both]) if both.any() else np.nan)
            matched_rows[-1]["private_vs_matched_discordance"] = float(np.mean(discs))
    pd.DataFrame(matched_rows).to_csv(out / "matched.csv", index=False)

    print("SUPPLEMENTARY_DONE", out, flush=True)


def directions_from_coefs_normalized(x, folds, coefs):
    n_real = coefs.shape[0]
    out = np.empty((n_real, len(x)), dtype=np.int8)
    for fold, (_tr, te) in enumerate(folds):
        beta = coefs[:, fold]
        xt = x[te]
        blocks = [(xt[:, ix] @ beta[:, ix].T) / len(ix) for ix in FAMILIES]
        scores = np.stack(blocks, axis=-1)
        evidence = np.maximum(scores, 0.0)
        top = evidence.max(axis=2)
        close = np.abs(evidence - top[..., None]) <= 1e-12
        n_positive = ((evidence > 1e-12) & close).sum(axis=2)
        labels = np.full(top.shape, 3, dtype=np.int8)
        ok = (top > 1e-12) & (n_positive == 1)
        labels[ok] = evidence.argmax(axis=2)[ok].astype(np.int8)
        out[:, te] = labels.T
    return out


if __name__ == "__main__":
    main()
