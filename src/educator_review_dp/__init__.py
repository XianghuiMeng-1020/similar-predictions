"""Objective-perturbation early-warning analytics on OULAD."""

import warnings

# Spurious BLAS floating-point flags raised inside matmul by some builds. Every fit is
# separately checked for convergence and finite predictions.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")
