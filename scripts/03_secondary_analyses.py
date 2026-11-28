"""Secondary analyses of the fitted grid: pooled out-of-fold queue, family-normalized
evidence, fold balance, cohort flow, and the privacy-parameter calibration table.

No model is refitted."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from educator_review_dp import config, data  # noqa: E402
from educator_review_dp.review import alert_mask, labels_from_scores, tie_keys  # noqa: E402

FROZEN = config.PRIMARY
OUT = config.SECONDARY
RAW = config.RAW
FAM = [np.array([0, 1, 2]), np.array([3, 4, 5, 6, 7]), np.array(range(8, 14))]
NAMES = ["engagement", "assessment", "pacing", "human"]


def labels_norm(x_te, beta):
    contribution = x_te * beta
    scores = np.column_stack([contribution[:, ix].mean(axis=1) for ix in FAM])
    return labels_from_scores(scores)


def family_evidence(xt, beta, normalize):
    parts = []
    for ix in FAM:
        block = xt[:, ix] @ beta[:, ix].T
        parts.append(block / len(ix) if normalize else block)
    return np.maximum(np.stack(parts, axis=-1), 0.0)


def labels_from_evidence(evidence):
    top = evidence.max(axis=-1)
    npos = ((evidence > 1e-12) & (np.abs(evidence - top[..., None]) <= 1e-12)).sum(axis=-1)
    out = np.full(top.shape, 3, dtype=np.int8)
    ok = (top > 1e-12) & (npos == 1)
    out[ok] = evidence.argmax(axis=-1)[ok].astype(np.int8)
    return out


def batch_labels(x, folds, coefs, normalize):
    direction = np.empty((coefs.shape[0], len(x)), dtype=np.int8)
    for fold, (_tr, te) in enumerate(folds):
        evidence = family_evidence(x[te], coefs[:, fold], normalize)
        direction[:, te] = labels_from_evidence(evidence).T
    return direction


def one_labels(x, folds, coef, normalize):
    direction = np.empty(len(x), dtype=np.int8)
    scores = np.zeros((len(x), 3))
    for fold, (_tr, te) in enumerate(folds):
        evidence = family_evidence(x[te], coef[fold][None, :], normalize)[:, 0, :]
        # signed, not rectified, for the gap among positive parts: evidence is already rectified
        scores[te] = evidence
        direction[te] = labels_from_evidence(evidence)
    return direction, scores


def global_alert(proba, keys):
    return alert_mask(proba, keys, 0.15)[0]


def pair_stats(left, right, dleft, dright):
    joint = left & right
    union = left | right
    return {
        "alert_n_left": int(left.sum()),
        "alert_n_right": int(right.sum()),
        "jaccard": float(joint.sum() / union.sum()),
        "agreement": float(np.mean(left == right)),
        "leave": int((left & ~right).sum()),
        "leave_share": float((left & ~right).sum() / left.sum()),
        "enter": int((~left & right).sum()),
        "joint_n": int(joint.sum()),
        "same_share": float((joint & (dleft == dright)).sum() / left.sum()),
        "different_share": float((joint & (dleft != dright)).sum() / left.sum()),
        "discordance": float(np.mean(dleft[joint] != dright[joint])),
    }


def quintiles(values, rates):
    edges = np.quantile(values, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    edges[0] -= 1e-12
    edges[-1] += 1e-12
    bins = np.digitize(values, edges[1:-1], right=True)
    rows = []
    for b in range(5):
        sel = bins == b
        rows.append(
            {
                "quintile": b + 1,
                "n": int(sel.sum()),
                "min": float(values[sel].min()),
                "max": float(values[sel].max()),
                "mean_rate": float(rates[sel].mean()),
            }
        )
    return rows


def transition(dref, dpriv, joint):
    rows = []
    a = dref[joint]
    b = dpriv[joint]
    for i, src in enumerate(NAMES):
        mask = a == i
        total = int(mask.sum())
        for j, dst in enumerate(NAMES):
            count = int((mask & (b == j)).sum())
            rows.append({"from": src, "to": dst, "mean_count": count, "source_n": total, "row_share": (count / total) if total else None})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((FROZEN / "results_summary.json").read_text())
    z = np.load(config.GRID_NPZ, allow_pickle=True)
    x = np.array(z["x"])
    y = np.array(z["y"])
    ids = np.array(z["ids"])
    module = np.array(z["module"]).astype(str)
    presentation = np.array(z["presentation"]).astype(str)
    proba_ref = np.array(z["proba_ref"])
    coef_ref = np.array(z["coef_ref"])
    proba_dp = np.array(z["proba_dp"], dtype=np.float64)
    coefs = np.array(z["coefs"], dtype=np.float64)
    epsilons = [float(v) for v in z["epsilons"]]
    folds = list(GroupKFold(n_splits=5).split(x, y, ids))
    raw_keys = tie_keys(ids)
    keys = np.argsort(np.argsort(raw_keys))

    # Reference queue (per-fold capacity) and evidence-family direction.
    ref_alert = np.zeros(len(y), dtype=bool)
    for _tr, te in folds:
        ref_alert[te] = global_alert(proba_ref[te], keys[te])
    dir_ref, _ = one_labels(x, folds, coef_ref, normalize=False)

    # Pooled out-of-fold queue.
    pooled_rows = []
    margin_rows = []
    ref_pool = global_alert(proba_ref, keys)
    order = np.argsort(-proba_ref)
    k = int(np.ceil(0.15 * len(y)))
    cutoff = proba_ref[order[k - 1]]
    margin = proba_ref - cutoff
    dir_pool_ref = dir_ref  # direction does not depend on the queue
    for ei, eps in enumerate(epsilons):
        dir_p = batch_labels(x, folds, coefs[ei], normalize=False)
        stats = []
        leave_rate = np.zeros(ref_pool.sum())
        enter_rate = np.zeros((~ref_pool).sum())
        # accumulate per learner
        leave_hits = np.zeros(len(y))
        enter_hits = np.zeros(len(y))
        for r in range(dir_p.shape[0]):
            alt = global_alert(proba_dp[ei, r], keys)
            stats.append(pair_stats(ref_pool, alt, dir_pool_ref, dir_p[r]))
            leave_hits += ref_pool & ~alt
            enter_hits += ~ref_pool & alt
        frame = pd.DataFrame(stats)
        pooled_rows.append({"epsilon": eps, "queue": "pooled_oof", **{c: float(frame[c].mean()) if c != "alert_n_left" else int(frame[c].iloc[0]) for c in frame.columns}})
        leave = leave_hits[ref_pool] / dir_p.shape[0]
        enter = enter_hits[~ref_pool] / dir_p.shape[0]
        for population, values, rates in (
            ("reference_alert", np.abs(margin[ref_pool]), leave),
            ("reference_nonalert", np.abs(margin[~ref_pool]), enter),
        ):
            for row in quintiles(values, rates):
                row.update({"epsilon": eps, "population": population})
                margin_rows.append(row)
        print("pooled", eps, pooled_rows[-1]["jaccard"], pooled_rows[-1]["discordance"], flush=True)

    # Fold-specific headline numbers from the primary analysis.
    compare_rows = []
    e2e = pd.read_csv(FROZEN / "end_to_end.csv")
    for row in pooled_rows:
        eps = row["epsilon"]
        stored = summary["headline"][str(eps)]
        base = e2e.loc[e2e.epsilon == eps].iloc[0]
        compare_rows.append(
            {
                "epsilon": eps,
                "fold_jaccard": stored["jaccard"]["mean"],
                "pooled_jaccard": row["jaccard"],
                "fold_agreement": stored["agreement"]["mean"],
                "pooled_agreement": row["agreement"],
                "fold_discordance": stored["discordance"]["mean"],
                "pooled_discordance": row["discordance"],
                "fold_leave_share": float(base.dropped_share),
                "pooled_leave_share": row["leave_share"],
                "fold_same_share": float(base.same_direction_share),
                "pooled_same_share": row["same_share"],
                "fold_different_share": float(base.different_direction_share),
                "pooled_different_share": row["different_share"],
            }
        )

    # Family-normalized evidence on the primary fold-specific queue.
    dir_norm_ref, scores_norm = one_labels(x, folds, coef_ref, normalize=True)
    top = scores_norm.max(axis=1)
    npos = ((scores_norm > 1e-12) & (np.abs(scores_norm - top[:, None]) <= 1e-12)).sum(axis=1)
    substantive = ref_alert & (top > 1e-12) & (npos == 1)
    order_e = np.argsort(-scores_norm, axis=1)
    gap = scores_norm[np.arange(len(y)), order_e[:, 0]] - scores_norm[np.arange(len(y)), order_e[:, 1]]
    norm_ref = {
        "counts": {NAMES[i]: int((dir_norm_ref[ref_alert] == i).sum()) for i in range(4)},
        "shares": {NAMES[i]: float((dir_norm_ref[ref_alert] == i).mean()) for i in range(4)},
        "substantive_n": int(substantive.sum()),
        "gap_p50": float(np.median(gap[substantive])),
        "gap_p90": float(np.quantile(gap[substantive], 0.9)),
    }
    norm_rows = []
    norm_q = []
    norm_trans = []
    # also pooled secondary for eps 2 and 8
    norm_pooled = []
    for ei, eps in enumerate(epsilons):
        if eps not in (2.0, 8.0, 1.0):
            continue
        dir_p = batch_labels(x, folds, coefs[ei], normalize=True)
        # primary fold alerts
        alert_p = np.zeros((dir_p.shape[0], len(y)), dtype=bool)
        for r in range(dir_p.shape[0]):
            for _tr, te in folds:
                alert_p[r, te] = global_alert(proba_dp[ei, r, te], keys[te])
        stats = [pair_stats(ref_alert, alert_p[r], dir_norm_ref, dir_p[r]) for r in range(dir_p.shape[0])]
        frame = pd.DataFrame(stats)
        norm_rows.append({"epsilon": eps, "queue": "fold_specific", "discordance": float(frame.discordance.mean()), "same_share": float(frame.same_share.mean()), "different_share": float(frame.different_share.mean()), "leave_share": float(frame.leave_share.mean()), "jaccard": float(frame.jaccard.mean())})
        members = np.flatnonzero(substantive)
        gaps = gap[members]
        edges = np.quantile(gaps, [0, 0.2, 0.4, 0.6, 0.8, 1])
        edges[0] -= 1e-15
        edges[-1] += 1e-15
        bins = np.digitize(gaps, edges[1:-1], right=True)
        stay = alert_p[:, members]
        changed = dir_p[:, members] != dir_norm_ref[members]
        denom = stay.sum(0)
        rate = np.divide((changed & stay).sum(0), denom, out=np.zeros(len(members)), where=denom > 0)
        for b in range(5):
            sel = bins == b
            norm_q.append({"epsilon": eps, "quintile": b + 1, "n": int(sel.sum()), "gap_min": float(gaps[sel].min()), "gap_max": float(gaps[sel].max()), "mean_conditional_discordance": float(rate[sel].mean())})
        # mean transition: average counts across realizations on the joint set
        acc = np.zeros((4, 4))
        substantive_swap = []
        human_involved = []
        for r in range(dir_p.shape[0]):
            joint = ref_alert & alert_p[r]
            a = dir_norm_ref[joint]
            b = dir_p[r, joint]
            for i in range(4):
                for j in range(4):
                    acc[i, j] += np.sum((a == i) & (b == j))
            ch = a != b
            if ch.any():
                both = (a[ch] < 3) & (b[ch] < 3)
                substantive_swap.append(float(both.mean()))
                human_involved.append(float(((a[ch] == 3) | (b[ch] == 3)).mean()))
        acc /= dir_p.shape[0]
        for i, src in enumerate(NAMES):
            total = acc[i].sum()
            for j, dst in enumerate(NAMES):
                norm_trans.append({"epsilon": eps, "from": src, "to": dst, "mean_count": float(acc[i, j]), "row_share": float(acc[i, j] / total) if total else None})
        norm_rows[-1]["substantive_swap_share_of_changes"] = float(np.mean(substantive_swap))
        norm_rows[-1]["human_involved_share_of_changes"] = float(np.mean(human_involved))
        if eps in (2.0, 8.0):
            stats_p = []
            for r in range(dir_p.shape[0]):
                alt = global_alert(proba_dp[ei, r], keys)
                stats_p.append(pair_stats(ref_pool, alt, dir_norm_ref, dir_p[r]))
            fp = pd.DataFrame(stats_p)
            norm_pooled.append({"epsilon": eps, "queue": "pooled_oof", "discordance": float(fp.discordance.mean()), "same_share": float(fp.same_share.mean()), "different_share": float(fp.different_share.mean()), "leave_share": float(fp.leave_share.mean()), "jaccard": float(fp.jaccard.mean())})
        print("norm", eps, norm_rows[-1]["discordance"], flush=True)

    # Fold balance.
    fold_rows = []
    cohort_prev = float(y.mean())
    for fold, (_tr, te) in enumerate(folds):
        row = {
            "fold": fold,
            "n": int(len(te)),
            "adverse_n": int(y[te].sum()),
            "adverse_rate": float(y[te].mean()),
            "prevalence_gap": float(y[te].mean() - cohort_prev),
        }
        for name in sorted(set(module)):
            row[f"module_{name}"] = int((module[te] == name).sum())
        for name in sorted(set(presentation)):
            row[f"presentation_{name}"] = int((presentation[te] == name).sum())
        fold_rows.append(row)
    # module x presentation max share in one fold
    cell_rows = []
    for mod in sorted(set(module)):
        for pres in sorted(set(presentation)):
            mask = (module == mod) & (presentation == pres)
            if mask.sum() < 30:
                continue
            counts = [int(mask[te].sum()) for _tr, te in folds]
            cell_rows.append({"module": mod, "presentation": pres, "n": int(mask.sum()), "max_fold_share": max(counts) / mask.sum(), "fold_counts": counts})

    # Cohort flow.
    info = pd.read_csv(RAW / "studentInfo.csv")
    reg = pd.read_csv(RAW / "studentRegistration.csv")
    keys_cols = ["code_module", "code_presentation", "id_student"]
    base = info.merge(reg, on=keys_cols, how="left")
    early = base["date_unregistration"].notna() & (base["date_unregistration"] <= 27)
    eligible = base.loc[~early]
    multi = eligible.groupby("id_student").size()
    flow = {
        "studentInfo_rows": int(len(info)),
        "registration_rows_after_merge": int(len(base)),
        "early_unregistration_rows": int(early.sum()),
        "early_unregistration_learners": int(base.loc[early, "id_student"].nunique()),
        "early_adverse_rows": int(base.loc[early, "final_result"].isin(["Fail", "Withdrawn"]).sum()),
        "eligible_rows": int(len(eligible)),
        "eligible_learners": int(eligible["id_student"].nunique()),
        "learners_with_multiple_eligible": int((multi > 1).sum()),
        "max_eligible_registrations": int(multi.max()),
        "excess_rows_removed": int(len(eligible) - eligible["id_student"].nunique()),
    }
    frame = data.build_model_frame(RAW)
    flow["final_n"] = int(len(frame))
    flow["final_adverse"] = int(frame["y"].sum())
    flow["final_adverse_rate"] = float(frame["y"].mean())
    flow["observed_max_l2"] = float(frame["row_l2"].max())
    flow["theoretical_l2"] = 1.0
    flow["early_withdrawn_rows"] = int((base.loc[early, "final_result"] == "Withdrawn").sum())
    flow["early_fail_rows"] = int((base.loc[early, "final_result"] == "Fail").sum())
    flow["unregistered_on_day_27"] = int((base["date_unregistration"] == 27).sum())
    flow["unregistered_before_day_27"] = int((base["date_unregistration"] < 27).sum())
    flow["estimand"] = "Learners still registered after day 27; the model does not apply to registrations that ended during the observation window."

    pd.DataFrame(pooled_rows).to_csv(OUT / "pooled_oof_summary.csv", index=False)
    pd.DataFrame(compare_rows).to_csv(OUT / "pooled_vs_fold.csv", index=False)
    pd.DataFrame(margin_rows).to_csv(OUT / "pooled_selection_margin.csv", index=False)
    (OUT / "normalized_reference.json").write_text(json.dumps(norm_ref, indent=2))
    pd.DataFrame(norm_rows).to_csv(OUT / "normalized_direction_summary.csv", index=False)
    pd.DataFrame(norm_q).to_csv(OUT / "normalized_margin.csv", index=False)
    pd.DataFrame(norm_trans).to_csv(OUT / "normalized_transitions.csv", index=False)
    pd.DataFrame(norm_pooled).to_csv(OUT / "normalized_pooled_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "fold_balance.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(OUT / "fold_module_presentation.csv", index=False)
    (OUT / "cohort_flow.json").write_text(json.dumps(flow, indent=2))

    # Privacy-parameter calibration over the regularization grid.
    radius = math.sqrt(2)
    c_alg = 0.25 * radius ** 2
    diag = pd.read_csv(FROZEN / "fit_diagnostics.csv")
    cal_rows = []
    for C in (0.25, 0.5, 1.0, 2.0, 4.0):
        rho = c_alg * C
        threshold = 2.0 * math.log(1.0 + rho)
        for eps in (0.5, 1.0, 2.0, 4.0, 8.0):
            eprime = eps - threshold
            if eprime > 0:
                branch = "no_slack"
                delta_n = 0.0
            else:
                branch = "slack"
                eprime = eps / 2.0
                delta_n = c_alg / math.expm1(eps / 4.0) - 1.0 / C
            beta = eprime / (2.0 * radius)
            row = {
                "C": C,
                "epsilon": eps,
                "branch": branch,
                "rho": rho,
                "threshold": threshold,
                "epsilon_prime": eprime,
                "delta_times_n": delta_n,
                "noise_beta": beta,
                "theoretical_mean_norm": 15.0 / beta,
                "empirical_mean_norm": None,
                "empirical_median_norm": None,
                "empirical_p025": None,
                "empirical_p975": None,
            }
            if C == 1.0:
                part = diag.loc[np.isclose(diag.epsilon, eps), "noise_norm"]
                row["empirical_mean_norm"] = float(part.mean())
                row["empirical_median_norm"] = float(part.median())
                row["empirical_p025"] = float(part.quantile(0.025))
                row["empirical_p975"] = float(part.quantile(0.975))
            cal_rows.append(row)
    pd.DataFrame(cal_rows).to_csv(OUT / "privacy_calibration.csv", index=False)
    print("SECONDARY_DONE", flush=True)


if __name__ == "__main__":
    main()
