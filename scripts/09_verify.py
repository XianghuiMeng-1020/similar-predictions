"""Compare regenerated result tables with the reference tables in ``expected/``.

Every file under ``expected/`` must exist in the results directory with identical
structure. Numeric cells must agree within ``--rtol``/``--atol``. On the reference
platform (see README) the maximum absolute difference is exactly zero; looser
defaults only absorb floating-point differences between BLAS builds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from educator_review_dp import config  # noqa: E402


def compare_json(a, b, path, tol, worst):
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return [f"{path}: key mismatch"]
        out = []
        for key in a:
            out += compare_json(a[key], b[key], f"{path}/{key}", tol, worst)
        return out
    if isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return [f"{path}: length mismatch"]
        out = []
        for i, (u, v) in enumerate(zip(a, b)):
            out += compare_json(u, v, f"{path}[{i}]", tol, worst)
        return out
    if isinstance(a, bool) or a is None or isinstance(a, str):
        return [] if a == b else [f"{path}: {a!r} != {b!r}"]
    if b is None or isinstance(b, (str, bool)):
        return [f"{path}: {a!r} != {b!r}"]
    diff = abs(float(a) - float(b))
    worst[0] = max(worst[0], diff)
    return [] if diff <= tol[1] + tol[0] * abs(float(a)) else [f"{path}: {a} != {b}"]


def compare_csv(want, got, tol, worst):
    if list(want.columns) != list(got.columns) or len(want) != len(got):
        return ["column or row-count mismatch"]
    problems = []
    for col in want.columns:
        a, b = want[col], got[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy(float), b.to_numpy(float)
            both_nan = np.isnan(av) & np.isnan(bv)
            diff = np.where(both_nan, 0.0, np.abs(av - bv))
            if np.isnan(diff).any():
                problems.append(f"{col}: NaN pattern differs")
                continue
            worst[0] = max(worst[0], float(diff.max()) if len(diff) else 0.0)
            if not np.all(both_nan | (diff <= tol[1] + tol[0] * np.abs(av))):
                problems.append(f"{col}: max diff {diff.max():.3e}")
        elif not a.astype(str).equals(b.astype(str)):
            problems.append(f"{col}: values differ")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", type=Path, default=config.ROOT / "expected")
    parser.add_argument("--results", type=Path, default=config.RESULTS)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--atol", type=float, default=1e-9)
    args = parser.parse_args()
    tol = (args.rtol, args.atol)

    failures = 0
    checked = 0
    overall = 0.0
    for want_path in sorted(p for p in args.expected.rglob("*") if p.is_file()):
        rel = want_path.relative_to(args.expected)
        got_path = args.results / rel
        worst = [0.0]
        if not got_path.exists():
            problems = ["missing"]
        elif want_path.suffix == ".csv":
            problems = compare_csv(pd.read_csv(want_path), pd.read_csv(got_path), tol, worst)
        elif want_path.suffix == ".json":
            problems = compare_json(json.loads(want_path.read_text()), json.loads(got_path.read_text()), "", tol, worst)
        else:
            continue
        checked += 1
        overall = max(overall, worst[0])
        status = "ok  " if not problems else "FAIL"
        print(f"{status} {rel}  max|diff|={worst[0]:.2e}" + ("" if not problems else "  " + "; ".join(problems[:3])))
        failures += bool(problems)
    print(f"\nchecked {checked} files, {failures} failed, overall max|diff| = {overall:.3e}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
