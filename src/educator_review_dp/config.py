"""Locations and fixed constants shared by every pipeline stage.

Paths can be redirected with environment variables:

* ``OULAD_DIR``   directory holding the unpacked OULAD CSV files
* ``RESULTS_DIR`` directory receiving aggregate result tables
* ``ARTIFACT_DIR`` directory receiving large intermediate arrays
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

RAW = Path(os.environ.get("OULAD_DIR", ROOT / "data" / "raw" / "oulad"))
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
ARTIFACTS = Path(os.environ.get("ARTIFACT_DIR", ROOT / "artifacts"))

PRIMARY = RESULTS / "primary"
SECONDARY = RESULTS / "secondary"
MATCHED = RESULTS / "matched"
SUPPLEMENTARY = RESULTS / "supplementary"
SENSITIVITY = RESULTS / "sensitivity"

GRID_NPZ = ARTIFACTS / "primary_grid.npz"
MATCHED_NPZ = ARTIFACTS / "matched_reference.npz"

# Study design.
EPSILONS = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
N_REALIZATIONS = 500
MASTER_SEED = 20260925
REGULARIZATION_SEED = 20260926
REGISTRATION_SEED = 20260927
ALERT_CAPACITY = 0.15
