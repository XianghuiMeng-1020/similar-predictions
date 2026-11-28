"""Alert-queue and evidence-family definitions shared by all analyses."""

from __future__ import annotations

import hashlib
import math

import numpy as np

FAMILY_INDEX = [[0, 1, 2], [3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13]]
NAMES = ["engagement", "assessment", "pacing", "human"]
# Fixed salt of the deterministic tie-break order; changing it changes tie resolution.
SALT = "p5_cross_dataset_alert_tie_2026"
ATOL = 1e-12


def summary(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)),
        "p025": float(np.percentile(a, 2.5)),
        "p50": float(np.percentile(a, 50)),
        "p975": float(np.percentile(a, 97.5)),
        "min": float(a.min()),
        "max": float(a.max()),
        "n": int(a.size),
    }


def tie_keys(ids):
    return np.array([hashlib.sha256(f"{SALT}|{i}".encode()).hexdigest() for i in ids])


def alert_mask(proba, keys, capacity):
    k = math.ceil(capacity * len(proba))
    order = np.lexsort((keys, -np.asarray(proba, dtype=float)))
    selected = np.zeros(len(proba), dtype=bool)
    selected[order[:k]] = True
    return selected, k


def signed_scores(x, beta):
    contribution = x * beta
    return np.column_stack([contribution[:, idx].sum(axis=1) for idx in FAMILY_INDEX])


def labels_from_scores(scores):
    evidence = np.maximum(scores, 0.0)
    top = evidence.max(axis=1)
    close = np.abs(evidence - top[:, None]) <= ATOL
    n_positive = ((evidence > ATOL) & close).sum(axis=1)
    out = np.full(len(scores), 3, dtype=np.int8)
    ok = (top > ATOL) & (n_positive == 1)
    out[ok] = evidence.argmax(axis=1)[ok].astype(np.int8)
    reason = np.full(len(scores), "substantive", dtype=object)
    reason[top <= ATOL] = "nonpositive"
    reason[(top > ATOL) & (n_positive != 1)] = "tie"
    return out, evidence, reason
    return out, evidence, reason
