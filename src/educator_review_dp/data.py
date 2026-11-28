"""OULAD cohort construction and the 14-feature early-warning matrix (days 0-27)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260925
DUE_CAP = 2
N_FEATURES = 14
SCALE = float(np.sqrt(N_FEATURES))
FEATURE_NAMES = [
    "active_days_prop",
    "zero_week_prop",
    "no_click",
    "participation_rate",
    "late_rate",
    "due_prop",
    "score_prop",
    "score_missing",
    "prop_clicks_w0",
    "prop_clicks_w1",
    "prop_clicks_w2",
    "prop_clicks_w3",
    "last_vs_first",
    "max_gap_prop",
]
FAMILIES = {
    "E_ENGAGE": [0, 1, 2],
    "E_ASSESS": [3, 4, 5, 6, 7],
    "E_PACE": [8, 9, 10, 11, 12, 13],
}


def selection_hash(student, module, presentation, seed=SEED) -> str:
    raw = f"{seed}|{int(student)}|{module}|{presentation}".encode()
    return hashlib.sha256(raw).hexdigest()


def one_registration(eligible: pd.DataFrame) -> pd.DataFrame:
    frame = eligible.copy()
    frame["selection_hash"] = [
        selection_hash(i, m, p)
        for i, m, p in zip(frame["id_student"], frame["code_module"], frame["code_presentation"])
    ]
    frame = frame.sort_values(["id_student", "selection_hash", "code_module", "code_presentation"])
    return frame.groupby("id_student", as_index=False).head(1).reset_index(drop=True)


def build_model_frame(raw_dir: Path) -> pd.DataFrame:
    info = pd.read_csv(raw_dir / "studentInfo.csv")
    reg = pd.read_csv(raw_dir / "studentRegistration.csv")
    assessments = pd.read_csv(raw_dir / "assessments.csv")
    sa = pd.read_csv(raw_dir / "studentAssessment.csv")
    keys = ["code_module", "code_presentation", "id_student"]
    base = info.merge(reg, on=keys, how="left")
    eligible = base.loc[base["date_unregistration"].isna() | (base["date_unregistration"] > 27)].copy()
    chosen = one_registration(eligible)
    due = assessments.loc[
        assessments["assessment_type"].isin(["TMA", "CMA"]) & assessments["date"].notna() & (assessments["date"] <= 27),
        ["code_module", "code_presentation", "id_assessment", "date"],
    ]
    public_cap = int(due.groupby(["code_module", "code_presentation"]).size().max()) if len(due) else 1
    if public_cap != DUE_CAP:
        raise RuntimeError(f"public due cap {public_cap} != frozen DUE_CAP {DUE_CAP}")
    sv = pd.read_csv(
        raw_dir / "studentVle.csv",
        usecols=["code_module", "code_presentation", "id_student", "date", "sum_click"],
    )
    sv = sv.loc[(sv["date"] >= 0) & (sv["date"] <= 27)]
    sv = sv.merge(chosen[keys], on=keys, how="inner")
    active = sv.groupby(keys)["date"].nunique().rename("active_days")
    by_week = sv.assign(week=sv["date"] // 7).groupby(keys + ["week"])["sum_click"].sum().unstack(fill_value=0)
    for w in range(4):
        if w not in by_week.columns:
            by_week[w] = 0
    by_week = by_week[list(range(4))]
    gaps = sv.groupby(keys)["date"].apply(lambda s: _max_gap(sorted(set(s.tolist())))).rename("max_gap")
    sa = sa.loc[sa["date_submitted"] <= 27]
    due_n = due.groupby(["code_module", "code_presentation"]).size().rename("n_due")
    submitted = sa.merge(due, on="id_assessment", how="inner")
    submitted = submitted.merge(chosen[keys], on=keys, how="inner")
    n_sub = submitted.groupby(keys).size().rename("n_sub")
    n_late = submitted.loc[submitted["date_submitted"] > submitted["date"]].groupby(keys).size().rename("n_late")
    score = submitted.groupby(keys)["score"].mean().rename("mean_score")
    frame = chosen.merge(active, on=keys, how="left").merge(by_week.reset_index(), on=keys, how="left")
    frame = frame.merge(gaps, on=keys, how="left").merge(due_n, on=["code_module", "code_presentation"], how="left")
    frame = frame.merge(n_sub, on=keys, how="left").merge(n_late, on=keys, how="left").merge(score, on=keys, how="left")
    for col in list(range(4)) + ["active_days", "n_sub", "n_late", "n_due"]:
        if col in frame.columns:
            frame[col] = frame[col].fillna(0)
    frame["n_due"] = frame["n_due"].fillna(0)
    week = frame[list(range(4))].to_numpy(dtype=float)
    total = week.sum(axis=1)
    props = np.zeros_like(week)
    nz = total > 0
    props[nz] = week[nz] / total[nz, None]
    denom = week[:, 0] + week[:, 3]
    last_vs = np.full(len(frame), 0.5)
    ok = denom > 0
    last_vs[ok] = week[ok, 3] / denom[ok]
    n_due = frame["n_due"].to_numpy(dtype=float)
    n_sub = frame["n_sub"].to_numpy(dtype=float)
    n_late = frame["n_late"].to_numpy(dtype=float)
    part = np.ones(len(frame))
    late = np.zeros(len(frame))
    has_due = n_due > 0
    part[has_due] = n_sub[has_due] / n_due[has_due]
    late[has_due] = n_late[has_due] / n_due[has_due]
    score_missing = frame["mean_score"].isna().to_numpy()
    score_prop = frame["mean_score"].fillna(0).clip(0, 100).to_numpy() / 100.0
    active_days = frame["active_days"].to_numpy(dtype=float)
    raw = np.column_stack(
        [
            np.clip(active_days / 28.0, 0, 1),
            np.clip((week == 0).sum(axis=1) / 4.0, 0, 1),
            (total == 0).astype(float),
            np.clip(part, 0, 1),
            np.clip(late, 0, 1),
            np.clip(n_due / DUE_CAP, 0, 1),
            np.clip(score_prop, 0, 1),
            score_missing.astype(float),
            props[:, 0],
            props[:, 1],
            props[:, 2],
            props[:, 3],
            np.clip(last_vs, 0, 1),
            np.clip(frame["max_gap"].fillna(28).to_numpy(dtype=float) / 28.0, 0, 1),
        ]
    )
    x = raw / SCALE
    out = chosen[keys + ["final_result"]].copy()
    out["y"] = out["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    for i, name in enumerate(FEATURE_NAMES):
        out[name] = x[:, i]
    out["row_l2"] = np.linalg.norm(x, axis=1)
    return out


def _max_gap(days):
    if len(days) == 0:
        return 28
    gaps = [days[0] - 0] + [b - a for a, b in zip(days, days[1:])] + [27 - days[-1]]
    return max(gaps)
