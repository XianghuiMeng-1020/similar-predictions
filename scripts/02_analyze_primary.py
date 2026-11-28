"""Downstream analyses of the fitted privacy grid (no refitting).

Writes headline metrics, selection and interpretation margins, transitions,
mechanism decompositions, capacity sweep, calibration and module heterogeneity.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from educator_review_dp import config  # noqa: E402
from educator_review_dp.review import (  # noqa: E402
    ATOL,
    FAMILY_INDEX,
    NAMES,
    alert_mask,
    labels_from_scores,
    signed_scores,
    summary,
    tie_keys,
)

OUT = config.PRIMARY


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(config.GRID_NPZ, allow_pickle=True)
    x = z["x"]
    y = z["y"]
    ids = z["ids"]
    module = z["module"].astype(str)
    presentation = z["presentation"].astype(str)
    proba_dp = z["proba_dp"]  # eps, realization, learner
    coefs = z["coefs"]
    intercepts = z["intercepts"]
    proba_ref = z["proba_ref"]
    coef_ref = z["coef_ref"]
    epsilons = [float(v) for v in z["epsilons"]]
    n_eps, n_real, n = proba_dp.shape
    folds = [(tr, te) for tr, te in GroupKFold(n_splits=5).split(x, y, ids)]
    keys = tie_keys(ids)
    fold_id = np.empty(n, dtype=int)
    for fold, (_tr, te) in enumerate(folds):
        fold_id[te] = fold

    direction_ref = np.empty(n, dtype=np.int8)
    scores_ref = np.zeros((n, 3))
    reason_ref = np.empty(n, dtype=object)
    for fold, (_tr, te) in enumerate(folds):
        scores = signed_scores(x[te], coef_ref[fold])
        labels, _evidence, reason = labels_from_scores(scores)
        direction_ref[te] = labels
        scores_ref[te] = scores
        reason_ref[te] = reason

    ref_alert = np.zeros(n, dtype=bool)
    selection_margin = np.zeros(n)
    rank_distance = np.zeros(n)
    for _tr, te in folds:
        mask, k = alert_mask(proba_ref[te], keys[te], 0.15)
        ref_alert[te] = mask
        order = np.argsort(-proba_ref[te])
        cutoff = proba_ref[te][order[k - 1]]
        selection_margin[te] = proba_ref[te] - cutoff
        ranks = np.empty(len(te))
        ranks[order] = np.arange(1, len(te) + 1)
        rank_distance[te] = ranks - k

    evidence_ref = np.maximum(scores_ref, 0.0)
    order_e = np.argsort(-evidence_ref, axis=1)
    top_gap = evidence_ref[np.arange(n), order_e[:, 0]] - evidence_ref[np.arange(n), order_e[:, 1]]
    substantive = reason_ref == "substantive"

    # Precompute private directions and alerts for primary capacity. Memory: labels int8 (5,500,n) ~ 62MB
    direction_dp = np.empty((n_eps, n_real, n), dtype=np.int8)
    alert_dp = np.empty((n_eps, n_real, n), dtype=bool)
    for ei in range(n_eps):
        for r in range(n_real):
            labels = np.empty(n, dtype=np.int8)
            alert = np.zeros(n, dtype=bool)
            for fold, (_tr, te) in enumerate(folds):
                labels[te], _, _ = labels_from_scores(signed_scores(x[te], coefs[ei, r, fold]))
                alert[te], _ = alert_mask(proba_dp[ei, r, te], keys[te], 0.15)
            direction_dp[ei, r] = labels
            alert_dp[ei, r] = alert
        print("prepared", epsilons[ei], flush=True)

    def metrics_for(ei, realizations):
        rows = []
        for r in realizations:
            fold_auc, fold_brier = [], []
            for _tr, te in folds:
                fold_auc.append(roc_auc_score(y[te], proba_dp[ei, r, te]))
                fold_brier.append(brier_score_loss(y[te], proba_dp[ei, r, te]))
            joint = ref_alert & alert_dp[ei, r]
            union = ref_alert | alert_dp[ei, r]
            rows.append(
                {
                    "auc": float(np.mean(fold_auc)),
                    "brier": float(np.mean(fold_brier)),
                    "agreement": float(np.mean(ref_alert == alert_dp[ei, r])),
                    "jaccard": float(joint.sum() / union.sum()),
                    "joint_n": int(joint.sum()),
                    "discordance": float(np.mean(direction_ref[joint] != direction_dp[ei, r, joint])) if joint.any() else np.nan,
                }
            )
        return rows

    headline = {}
    convergence = []
    for ei, eps in enumerate(epsilons):
        headline[str(eps)] = {name: summary([row[name] for row in metrics_for(ei, range(n_real))]) for name in ["auc", "brier", "agreement", "jaccard", "joint_n", "discordance"]}
        for size in (50, 100, 200, 500):
            part = metrics_for(ei, range(size))
            convergence.append({"epsilon": eps, "n": size, **{f"{name}_{stat}": summary([row[name] for row in part])[stat] for name in ["auc", "jaccard", "discordance"] for stat in ["mean", "p025", "p50", "p975"]}})
        print("headline", eps, headline[str(eps)]["auc"]["mean"], headline[str(eps)]["jaccard"]["mean"], headline[str(eps)]["discordance"]["mean"], flush=True)

    ref_auc = float(np.mean([roc_auc_score(y[te], proba_ref[te]) for _tr, te in folds]))
    ref_brier = float(np.mean([brier_score_loss(y[te], proba_ref[te]) for _tr, te in folds]))

    # Selection margin: turnover by absolute distance quintile, within reference-alerted and not.
    selection_rows = []
    abs_margin = np.abs(selection_margin)
    for ei, eps in enumerate(epsilons):
        leave = 1.0 - alert_dp[ei][:, ref_alert].mean(axis=0)
        enter = alert_dp[ei][:, ~ref_alert].mean(axis=0)
        for population, mask, rate in (
            ("reference_alert", ref_alert, leave),
            ("reference_nonalert", ~ref_alert, enter),
        ):
            values = abs_margin[mask]
            edges = np.quantile(values, [0, 0.2, 0.4, 0.6, 0.8, 1])
            edges[0] -= 1e-12
            edges[-1] += 1e-12
            bins = np.digitize(values, edges[1:-1], right=True)
            for b in range(5):
                sel = bins == b
                selection_rows.append(
                    {
                        "epsilon": eps,
                        "population": population,
                        "quintile": b + 1,
                        "n": int(sel.sum()),
                        "margin_min": float(values[sel].min()) if sel.any() else None,
                        "margin_max": float(values[sel].max()) if sel.any() else None,
                        "mean_turnover": float(rate[sel].mean()) if sel.any() else None,
                    }
                )

    # Interpretation margin quintiles on reference substantive alerts.
    base = ref_alert & substantive
    gaps = top_gap[base]
    edges = np.quantile(gaps, [0, 0.2, 0.4, 0.6, 0.8, 1])
    edges[0] -= 1e-15
    edges[-1] += 1e-15
    gap_bin = np.full(n, -1)
    gap_bin[base] = np.digitize(gaps, edges[1:-1], right=True)
    interpretation_rows = []
    ratio_rows = []
    for ei, eps in enumerate(epsilons):
        # per learner, among realizations where still jointly alerted
        for b in range(5):
            members = np.flatnonzero(gap_bin == b)
            rates = []
            for i in members:
                stay = alert_dp[ei, :, i]
                if stay.sum() == 0:
                    continue
                rates.append(float(np.mean(direction_dp[ei, stay, i] != direction_ref[i])))
            interpretation_rows.append(
                {
                    "epsilon": eps,
                    "quintile": b + 1,
                    "n_learners": int(len(members)),
                    "gap_min": float(top_gap[members].min()),
                    "gap_max": float(top_gap[members].max()),
                    "mean_conditional_discordance": float(np.mean(rates)) if rates else None,
                }
            )
        # perturbation-to-margin: change in the reference top-two evidence gap
        top_idx = order_e[:, 0]
        second_idx = order_e[:, 1]
        change = np.zeros((n_real, n))
        for r in range(n_real):
            scores = np.zeros((n, 3))
            for fold, (_tr, te) in enumerate(folds):
                scores[te] = np.maximum(signed_scores(x[te], coefs[ei, r, fold]), 0)
            gap_private = scores[np.arange(n), top_idx] - scores[np.arange(n), second_idx]
            change[r] = gap_private - top_gap
        med = np.median(np.abs(change), axis=0)
        ratio = np.full(n, np.nan)
        ratio[base] = top_gap[base] / np.maximum(med[base], 1e-12)
        finite = ratio[base]
        redges = np.quantile(finite, [0, 0.2, 0.4, 0.6, 0.8, 1])
        redges[0] -= 1e-12
        redges[-1] += 1e-12
        rbin = np.digitize(finite, redges[1:-1], right=True)
        members = np.flatnonzero(base)
        for b in range(5):
            chosen = members[rbin == b]
            rates = []
            for i in chosen:
                stay = alert_dp[ei, :, i]
                if stay.any():
                    rates.append(float(np.mean(direction_dp[ei, stay, i] != direction_ref[i])))
            ratio_rows.append(
                {
                    "epsilon": eps,
                    "quintile": b + 1,
                    "n": int(len(chosen)),
                    "ratio_min": float(ratio[chosen].min()),
                    "ratio_max": float(ratio[chosen].max()),
                    "mean_conditional_discordance": float(np.mean(rates)) if rates else None,
                }
            )
        print("margins", eps, flush=True)

    # Cross-layer and end-to-end and transitions and continuous evidence and mechanisms.
    layer_rows = []
    e2e_rows = []
    transition_rows = []
    continuous_rows = []
    mechanism_rows = []
    coef_rows = []
    for ei, eps in enumerate(epsilons):
        rows = metrics_for(ei, range(n_real))
        frame = pd.DataFrame(rows)
        for left, right in (("auc", "jaccard"), ("brier", "jaccard"), ("auc", "discordance"), ("jaccard", "discordance")):
            rho, _ = spearmanr(frame[left], frame[right])
            layer_rows.append({"epsilon": eps, "pair": f"{left}_vs_{right}", "spearman": float(rho)})
        same = different = dropped = entered = 0.0
        trans = np.zeros((4, 4))
        l1 = []
        mech = {"rank_swap": 0.0, "to_human": 0.0, "from_human": 0.0, "other": 0.0, "n": 0.0}
        coef_dist = []
        for r in range(n_real):
            still = ref_alert & alert_dp[ei, r]
            dropped += float((ref_alert & ~alert_dp[ei, r]).sum())
            same += float((still & (direction_ref == direction_dp[ei, r])).sum())
            different += float((still & (direction_ref != direction_dp[ei, r])).sum())
            entered += float((~ref_alert & alert_dp[ei, r]).sum())
            joint = np.flatnonzero(still)
            for a, b in zip(direction_ref[joint], direction_dp[ei, r, joint]):
                trans[a, b] += 1
            if joint.size:
                # continuous positive-evidence L1, normalized by reference L1
                s_ref = evidence_ref[joint]
                s_dp = np.zeros((joint.size, 3))
                # recompute only joint is expensive; use direction labels only for mechanism
                changed = direction_ref[joint] != direction_dp[ei, r, joint]
                for i, flag in zip(joint, changed):
                    if not flag:
                        continue
                    a = int(direction_ref[i])
                    b = int(direction_dp[ei, r, i])
                    if a < 3 and b < 3:
                        mech["rank_swap"] += 1
                    elif b == 3:
                        mech["to_human"] += 1
                    elif a == 3:
                        mech["from_human"] += 1
                    else:
                        mech["other"] += 1
                    mech["n"] += 1
            for fold, (_tr, te) in enumerate(folds):
                coef_dist.append(float(np.linalg.norm(coefs[ei, r, fold] - coef_ref[fold])))
                both = still[te]
                if both.any():
                    s_dp = np.maximum(signed_scores(x[te][both], coefs[ei, r, fold]), 0)
                    s0 = evidence_ref[te][both]
                    denom = np.maximum(np.abs(s0).sum(axis=1), 1e-8)
                    l1.append(float(np.mean(np.abs(s_dp - s0).sum(axis=1) / denom)))
        total_ref = float(ref_alert.sum())
        e2e_rows.append(
            {
                "epsilon": eps,
                "dropped_share": dropped / n_real / total_ref,
                "same_direction_share": same / n_real / total_ref,
                "different_direction_share": different / n_real / total_ref,
                "mean_new_entrants": entered / n_real,
            }
        )
        trans = trans / n_real
        row_sum = trans.sum(axis=1, keepdims=True)
        share = np.divide(trans, row_sum, out=np.zeros_like(trans), where=row_sum > 0)
        for a in range(4):
            for b in range(4):
                transition_rows.append({"epsilon": eps, "from": NAMES[a], "to": NAMES[b], "mean_count": float(trans[a, b]), "row_share": float(share[a, b])})
        continuous_rows.append({"epsilon": eps, "mean_normalized_l1": float(np.mean(l1))})
        mechanism_rows.append({"epsilon": eps, **{k: (v / mech["n"] if k != "n" and mech["n"] else v) for k, v in mech.items()}})
        coef_rows.append({"epsilon": eps, **summary(coef_dist), "spearman_coef_vs_discordance": float(spearmanr(np.array(coef_dist).reshape(n_real, 5).mean(axis=1), frame.discordance)[0])})
        print("layers", eps, flush=True)

    # Capacity sweep on a fixed subset of 200 realizations to keep runtime bounded, prespecified first 200.
    capacity_rows = []
    for capacity in np.round(np.arange(0.05, 0.31, 0.05), 2):
        ref = np.zeros(n, dtype=bool)
        for _tr, te in folds:
            ref[te], _ = alert_mask(proba_ref[te], keys[te], float(capacity))
        for ei, eps in enumerate(epsilons):
            discs, jacs = [], []
            for r in range(200):
                alt = np.zeros(n, dtype=bool)
                for _tr, te in folds:
                    alt[te], _ = alert_mask(proba_dp[ei, r, te], keys[te], float(capacity))
                joint = ref & alt
                union = ref | alt
                jacs.append(joint.sum() / union.sum())
                discs.append(np.mean(direction_ref[joint] != direction_dp[ei, r, joint]) if joint.any() else np.nan)
            capacity_rows.append({"capacity": float(capacity), "epsilon": eps, "jaccard": float(np.mean(jacs)), "discordance": float(np.nanmean(discs))})
        print("capacity", capacity, flush=True)

    # Calibration slope per realization, first 200.
    calibration_rows = []
    logit_ref = np.log(np.clip(proba_ref, 1e-6, 1 - 1e-6) / (1 - np.clip(proba_ref, 1e-6, 1 - 1e-6)))
    ref_cal = LogisticRegression(C=1e12, solver="lbfgs").fit(logit_ref.reshape(-1, 1), y)
    calibration_rows.append({"epsilon": "reference", "slope": float(ref_cal.coef_.ravel()[0]), "intercept": float(ref_cal.intercept_.ravel()[0])})
    for ei, eps in enumerate(epsilons):
        slopes, intercepts_c = [], []
        for r in range(200):
            p = np.clip(proba_dp[ei, r], 1e-6, 1 - 1e-6)
            logit = np.log(p / (1 - p)).reshape(-1, 1)
            model = LogisticRegression(C=1e12, solver="lbfgs", max_iter=200).fit(logit, y)
            slopes.append(float(model.coef_.ravel()[0]))
            intercepts_c.append(float(model.intercept_.ravel()[0]))
        calibration_rows.append({"epsilon": eps, "slope_mean": float(np.mean(slopes)), "intercept_mean": float(np.mean(intercepts_c))})

    # Context: module with median joint N at least 100 at epsilon 2.
    context_rows = []
    ei = epsilons.index(2.0)
    for name in sorted(set(module)):
        mask = module == name
        joints = [int((ref_alert & alert_dp[ei, r] & mask).sum()) for r in range(n_real)]
        if float(np.median(joints)) < 100:
            continue
        discs = []
        for r in range(n_real):
            joint = ref_alert & alert_dp[ei, r] & mask
            if joint.sum() >= 30:
                discs.append(float(np.mean(direction_ref[joint] != direction_dp[ei, r, joint])))
        context_rows.append({"module": name, "n": int(mask.sum()), "median_joint": float(np.median(joints)), "mean_discordance": float(np.mean(discs)) if discs else None})

    # Reference direction distribution
    ref_counts = {NAMES[i]: int((direction_ref[ref_alert] == i).sum()) for i in range(4)}

    payload = {
        "n": int(n),
        "adverse_n": int(y.sum()),
        "prevalence": float(y.mean()),
        "reference_auc": ref_auc,
        "reference_brier": ref_brier,
        "reference_alert_n": int(ref_alert.sum()),
        "reference_direction_counts": ref_counts,
        "reference_human_reasons": {
            "nonpositive": int(((reason_ref == "nonpositive") & ref_alert).sum()),
            "tie": int(((reason_ref == "tie") & ref_alert).sum()),
        },
        "headline": headline,
        "convergence": convergence,
        "n_realizations": int(n_real),
    }
    (OUT / "results_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(selection_rows).to_csv(OUT / "selection_margin.csv", index=False)
    pd.DataFrame(interpretation_rows).to_csv(OUT / "interpretation_margin.csv", index=False)
    pd.DataFrame(ratio_rows).to_csv(OUT / "perturbation_ratio.csv", index=False)
    pd.DataFrame(layer_rows).to_csv(OUT / "cross_layer.csv", index=False)
    pd.DataFrame(e2e_rows).to_csv(OUT / "end_to_end.csv", index=False)
    pd.DataFrame(transition_rows).to_csv(OUT / "transitions.csv", index=False)
    pd.DataFrame(continuous_rows).to_csv(OUT / "continuous_evidence.csv", index=False)
    pd.DataFrame(mechanism_rows).to_csv(OUT / "discordance_mechanism.csv", index=False)
    pd.DataFrame(coef_rows).to_csv(OUT / "coefficient_distance.csv", index=False)
    pd.DataFrame(capacity_rows).to_csv(OUT / "capacity_sweep.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(context_rows).to_csv(OUT / "module_heterogeneity.csv", index=False)
    print("ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
