"""Three-way comparison: ordinary reference, matched deterministic reference, private fits."""

from __future__ import annotations

import json
import warnings
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from educator_review_dp import config  # noqa: E402
from educator_review_dp.objective_perturbation import objective_gap_is_only_linear_term  # noqa: E402
from educator_review_dp.review import NAMES, alert_mask, tie_keys  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

FROZEN = config.PRIMARY
OUT = config.MATCHED
FAM = [np.array([0, 1, 2]), np.array([3, 4, 5, 6, 7]), np.array(range(8, 14))]


def family_matrix(xt, beta):
    """xt (n, d), beta (r, d) -> nonnegative family evidence (n, r, 3)."""
    parts = [np.maximum(xt[:, ix] @ beta[:, ix].T, 0.0) for ix in FAM]
    return np.stack(parts, axis=-1)


def labels_from_evidence(evidence):
    """evidence (..., 3) -> labels (...)."""
    top = evidence.max(axis=-1)
    npos = ((evidence > 1e-12) & (np.abs(evidence - top[..., None]) <= 1e-12)).sum(axis=-1)
    out = np.full(top.shape, 3, dtype=np.int8)
    ok = (top > 1e-12) & (npos == 1)
    out[ok] = evidence.argmax(axis=-1)[ok].astype(np.int8)
    return out


def one_directions(x, folds, coef):
    direction = np.empty(len(x), dtype=np.int8)
    scores = np.zeros((len(x), 3))
    for fold, (_tr, te) in enumerate(folds):
        raw = family_matrix(x[te], coef[fold][None, :])[:, 0, :]
        scores[te] = raw
        direction[te] = labels_from_evidence(raw)
    return direction, scores


def batch_directions(x, folds, coefs):
    direction = np.empty((coefs.shape[0], len(x)), dtype=np.int8)
    for fold, (_tr, te) in enumerate(folds):
        evidence = family_matrix(x[te], coefs[:, fold])
        direction[:, te] = labels_from_evidence(evidence).T
    return direction


def batch_alerts(proba, folds, keys):
    alert = np.zeros(proba.shape, dtype=bool)
    for _tr, te in folds:
        local = keys[te]
        block = proba[:, te]
        for r in range(proba.shape[0]):
            alert[r, te], _ = alert_mask(block[r], local, 0.15)
    return alert


def summarize_pair(left, right, dir_left, dir_right):
    joint = left & right
    union = left | right
    dropped = left & ~right
    return {
        "jaccard": float(joint.sum() / union.sum()),
        "joint_n": int(joint.sum()),
        "alert_loss": float(dropped.sum() / left.sum()),
        "discordance": float(np.mean(dir_left[joint] != dir_right[joint])) if joint.any() else None,
        "same_share": float((joint & (dir_left == dir_right)).sum() / left.sum()),
        "different_share": float((joint & (dir_left != dir_right)).sum() / left.sum()),
        "new_entrants": int((~left & right).sum()),
    }


def quintiles(values, rates):
    edges = np.quantile(values, [0, 0.2, 0.4, 0.6, 0.8, 1])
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
                "mean_rate": float(np.mean(rates[sel])),
            }
        )
    return rows


def conditional_rates(alert_p, dir_p, dir_ref, members):
    stay = alert_p[:, members]
    changed = dir_p[:, members] != dir_ref[members]
    denom = stay.sum(axis=0)
    numer = (changed & stay).sum(axis=0)
    ok = denom > 0
    return numer[ok] / denom[ok], ok


def main():
    z = np.load(config.GRID_NPZ)
    proba_dp = np.array(z["proba_dp"], dtype=np.float64)
    coefs_dp = np.array(z["coefs"], dtype=np.float64)
    proba_ref = np.array(z["proba_ref"])
    coef_ref = np.array(z["coef_ref"])
    intercept_ref = np.array(z["intercept_ref"])
    m = np.load(config.MATCHED_NPZ)
    x, y, ids = z["x"], z["y"], z["ids"]
    x = np.array(x)
    y = np.array(y)
    ids = np.array(ids)
    folds = list(GroupKFold(n_splits=5).split(x, y, ids))
    raw_keys = tie_keys(ids)
    keys = np.argsort(np.argsort(raw_keys))
    epsilons = [float(v) for v in z["epsilons"]]

    tr, _te = folds[0]
    rng = np.random.default_rng(0)
    noise = rng.normal(size=x.shape[1] + 1)
    theta = rng.normal(size=x.shape[1] + 1)
    identity_gaps = {str(eps): objective_gap_is_only_linear_term(x[tr], y[tr], eps, 1.0, 1.0, noise, theta) for eps in epsilons}
    print("identity", max(identity_gaps.values()), flush=True)

    dir_std, _scores_std = one_directions(x, folds, coef_ref)
    alert_std = np.zeros(len(y), dtype=bool)
    for _tr, te in folds:
        alert_std[te], _ = alert_mask(proba_ref[te], keys[te], 0.15)
    std_auc = float(np.mean([roc_auc_score(y[te], proba_ref[te]) for _tr, te in folds]))
    std_brier = float(np.mean([brier_score_loss(y[te], proba_ref[te]) for _tr, te in folds]))

    std_rows, priv_rows, sel_rows, int_rows, ratio_rows = [], [], [], [], []
    for ei, eps in enumerate(epsilons):
        dir_cms, scores_cms = one_directions(x, folds, m["coef"][ei])
        alert_cms = np.zeros(len(y), dtype=bool)
        margin = np.zeros(len(y))
        for _tr, te in folds:
            alert_cms[te], k = alert_mask(m["proba"][ei, te], keys[te], 0.15)
            order = np.argsort(-m["proba"][ei, te])
            cutoff = m["proba"][ei, te][order[k - 1]]
            margin[te] = m["proba"][ei, te] - cutoff
        cms_auc = float(np.mean([roc_auc_score(y[te], m["proba"][ei, te]) for _tr, te in folds]))
        cms_brier = float(np.mean([brier_score_loss(y[te], m["proba"][ei, te]) for _tr, te in folds]))
        pair = summarize_pair(alert_std, alert_cms, dir_std, dir_cms)
        pair.update(
            {
                "epsilon": eps,
                "std_auc": std_auc,
                "cms_auc": cms_auc,
                "std_brier": std_brier,
                "cms_brier": cms_brier,
                "max_abs_probability_difference": float(np.max(np.abs(proba_ref - m["proba"][ei]))),
                "mean_abs_probability_difference": float(np.mean(np.abs(proba_ref - m["proba"][ei]))),
                "coef_l2_mean": float(np.mean([np.linalg.norm(m["coef"][ei, f] - coef_ref[f]) for f in range(5)])),
                "theta_l2_mean": float(
                    np.mean(
                        [
                            np.linalg.norm(np.r_[m["coef"][ei, f], m["intercept"][ei, f]] - np.r_[coef_ref[f], intercept_ref[f]])
                            for f in range(5)
                        ]
                    )
                ),
            }
        )
        std_rows.append(pair)
        if eps == 1.0:
            joint_std = alert_std & alert_cms
            a, b = dir_std[joint_std], dir_cms[joint_std]
            pd.DataFrame(
                [{"from": src, "to": dst, "n": int(((a == i) & (b == j)).sum())} for i, src in enumerate(NAMES) for j, dst in enumerate(NAMES)]
            ).to_csv(OUT / "matched_direction_transitions.csv", index=False)
            (OUT / "matched_direction_transition_summary.json").write_text(
                json.dumps(
                    {
                        "joint_n": int(joint_std.sum()),
                        "n_direction_changes": int((a != b).sum()),
                        "human_to_pacing": int(((a == 3) & (b == 2)).sum()),
                    },
                    indent=2,
                )
            )
        print("std", eps, pair["jaccard"], pair["discordance"], flush=True)

        dir_p = batch_directions(x, folds, coefs_dp[ei])
        alert_p = batch_alerts(proba_dp[ei], folds, keys)
        aucs = np.empty(dir_p.shape[0])
        briers = np.empty(dir_p.shape[0])
        discs = np.empty(dir_p.shape[0])
        jacs = np.empty(dir_p.shape[0])
        losses = np.empty(dir_p.shape[0])
        sames = np.empty(dir_p.shape[0])
        diffs = np.empty(dir_p.shape[0])
        news = np.empty(dir_p.shape[0])
        joints = np.empty(dir_p.shape[0])
        for r in range(dir_p.shape[0]):
            aucs[r] = np.mean([roc_auc_score(y[te], proba_dp[ei, r, te]) for _tr, te in folds])
            briers[r] = np.mean([brier_score_loss(y[te], proba_dp[ei, r, te]) for _tr, te in folds])
            stats = summarize_pair(alert_cms, alert_p[r], dir_cms, dir_p[r])
            discs[r] = stats["discordance"]
            jacs[r] = stats["jaccard"]
            losses[r] = stats["alert_loss"]
            sames[r] = stats["same_share"]
            diffs[r] = stats["different_share"]
            news[r] = stats["new_entrants"]
            joints[r] = stats["joint_n"]
        priv_rows.append(
            {
                "epsilon": eps,
                "cms_auc": cms_auc,
                "cms_brier": cms_brier,
                "auc_diff_mean": float(aucs.mean() - cms_auc),
                "brier_diff_mean": float(briers.mean() - cms_brier),
                "jaccard_mean": float(jacs.mean()),
                "alert_loss_mean": float(losses.mean()),
                "discordance_mean": float(discs.mean()),
                "discordance_p025": float(np.quantile(discs, 0.025)),
                "discordance_p975": float(np.quantile(discs, 0.975)),
                "joint_n_mean": float(joints.mean()),
                "same_share_mean": float(sames.mean()),
                "different_share_mean": float(diffs.mean()),
                "new_entrants_mean": float(news.mean()),
            }
        )

        leave = 1.0 - alert_p[:, alert_cms].mean(axis=0)
        for row in quintiles(np.abs(margin[alert_cms]), leave):
            row["epsilon"] = eps
            sel_rows.append(row)

        evidence = scores_cms
        order_e = np.argsort(-evidence, axis=1)
        idx = np.arange(len(y))
        top_gap = evidence[idx, order_e[:, 0]] - evidence[idx, order_e[:, 1]]
        top_value = evidence.max(axis=1)
        npos = ((evidence > 1e-12) & (np.abs(evidence - top_value[:, None]) <= 1e-12)).sum(axis=1)
        substantive = alert_cms & (top_value > 1e-12) & (npos == 1)
        members = np.flatnonzero(substantive)
        gaps = top_gap[members]
        edges = np.quantile(gaps, [0, 0.2, 0.4, 0.6, 0.8, 1])
        edges[0] -= 1e-15
        edges[-1] += 1e-15
        bins = np.digitize(gaps, edges[1:-1], right=True)
        stay = alert_p[:, members]
        changed = dir_p[:, members] != dir_cms[members]
        denom = stay.sum(0)
        rate = np.divide((changed & stay).sum(0), denom, out=np.zeros(len(members)), where=denom > 0)
        for b in range(5):
            sel = bins == b
            int_rows.append(
                {
                    "epsilon": eps,
                    "quintile": b + 1,
                    "n": int(sel.sum()),
                    "gap_min": float(gaps[sel].min()),
                    "gap_max": float(gaps[sel].max()),
                    "mean_conditional_discordance": float(rate[sel].mean()),
                }
            )

        # Median absolute change in the CMS top-two evidence gap.
        top_idx = order_e[:, 0]
        second_idx = order_e[:, 1]
        change = np.zeros((dir_p.shape[0], len(y)))
        for fold, (_tr, te) in enumerate(folds):
            evidence_p = family_matrix(x[te], coefs_dp[ei, :, fold])
            rows = np.arange(len(te))[:, None]
            reals = np.arange(evidence_p.shape[1])[None, :]
            gap_p = evidence_p[rows, reals, top_idx[te, None]] - evidence_p[rows, reals, second_idx[te, None]]
            change[:, te] = gap_p.T - top_gap[te]
        med = np.median(np.abs(change), axis=0)
        ratio = top_gap[members] / np.maximum(med[members], 1e-12)
        redges = np.quantile(ratio, [0, 0.2, 0.4, 0.6, 0.8, 1])
        redges[0] -= 1e-12
        redges[-1] += 1e-12
        rbin = np.digitize(ratio, redges[1:-1], right=True)
        for b in range(5):
            sel = rbin == b
            if not np.any(sel):
                continue
            ratio_rows.append(
                {
                    "epsilon": eps,
                    "quintile": b + 1,
                    "n": int(sel.sum()),
                    "ratio_min": float(ratio[sel].min()),
                    "ratio_max": float(ratio[sel].max()),
                    "mean_conditional_discordance": float(rate[sel].mean()),
                }
            )
        print("private", eps, priv_rows[-1]["discordance_mean"], priv_rows[-1]["jaccard_mean"], flush=True)

    noise = pd.read_csv(FROZEN / "fit_diagnostics.csv")
    noise_summary = noise.groupby("epsilon").agg(
        epsilon_prime=("epsilon_prime", "first"),
        delta=("delta", "first"),
        noise_norm_mean=("noise_norm", "mean"),
    )
    def _clean(obj):
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return obj

    pd.DataFrame(std_rows).to_csv(OUT / "std_vs_cms.csv", index=False)
    pd.DataFrame(priv_rows).to_csv(OUT / "cms_vs_private.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "cms_selection_margin.csv", index=False)
    pd.DataFrame(int_rows).to_csv(OUT / "cms_interpretation_margin.csv", index=False)
    pd.DataFrame(ratio_rows).to_csv(OUT / "cms_perturbation_ratio.csv", index=False)
    noise_summary.to_csv(OUT / "private_noise_scale.csv")
    payload = {"objective_identity_max_abs_gap": identity_gaps, "std_vs_cms": std_rows, "cms_vs_private": priv_rows}
    (OUT / "matched_comparison.json").write_text(json.dumps(_clean(payload), indent=2))
    print("MATCHED_DONE", flush=True)


if __name__ == "__main__":
    main()
