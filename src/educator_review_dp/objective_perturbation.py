"""Objective-perturbation logistic regression from Chaudhuri, Monteleoni and Sarwate (JMLR 2011), Algorithm 2.

The implementation is in the original coefficient coordinates theta = (beta, intercept).
Every training row is augmented by an intercept column of 1. If each unaugmented row
has Euclidean norm at most ``data_norm``, the augmented row has norm at most

    R = sqrt(data_norm**2 + 1).

The logistic loss is ell(z) = log(1 + exp(-z)), so |ell'(z)| <= 1 and |ell''(z)| <= 1/4.
Theorem 2 bounds the rank-2 Jacobian perturbation by |ell''| * ||x||^2. With ||x|| <= R
the algorithm constant is therefore c = (1/4) * R**2, not (1/4) * R. The gradient shift
between neighboring records is at most 2R, so the noise density is proportional to
exp(-epsilon_prime * ||b|| / (2R)).

The regularizer (Lambda/2) * ||theta||^2 is applied to every coordinate, including the
intercept. Strong convexity in the intercept coordinate is required by Theorem 2.
Lambda = 1 / (n * C) makes the penalty  ||theta||^2 / (2 * C * n), the same weight
penalty as scikit-learn's C, extended to the intercept.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize


def privacy_calibration(epsilon: float, n: int, C: float, data_norm: float) -> dict:
    if epsilon <= 0 or n < 1 or C <= 0 or data_norm < 0:
        raise ValueError("epsilon, n, C, and data_norm must be positive (data_norm nonnegative)")
    radius = math.sqrt(data_norm**2 + 1.0)
    c_alg = 0.25 * radius**2
    lam = 1.0 / (n * C)
    ratio = c_alg / (n * lam)
    epsilon_prime = epsilon - math.log(1.0 + 2.0 * ratio + ratio**2)
    if epsilon_prime > 0:
        delta = 0.0
    else:
        delta = c_alg / (n * (math.expm1(epsilon / 4.0))) - lam
        epsilon_prime = epsilon / 2.0
        if delta < 0:
            raise RuntimeError("privacy slack is negative; calibration failed")
    return {
        "radius": radius,
        "c_alg": c_alg,
        "lambda": lam,
        "epsilon_prime": epsilon_prime,
        "delta": delta,
        "noise_beta": epsilon_prime / (2.0 * radius),
    }


def sample_objective_noise(dimension: int, noise_beta: float, rng: np.random.Generator) -> np.ndarray:
    direction = rng.normal(size=dimension)
    norm = np.linalg.norm(direction)
    if norm == 0:
        direction = np.zeros(dimension)
        direction[0] = 1.0
        norm = 1.0
    # Density proportional to exp(-noise_beta * ||b||): ||b|| ~ Gamma(dimension, scale=1/noise_beta).
    magnitude = float(rng.gamma(dimension, 1.0 / noise_beta))
    return direction / norm * magnitude


def _objective(theta, x, y_signed, lam_total, noise, n):
    raw = x @ theta[:-1] + theta[-1]
    # log(1 + exp(-y raw)) in a stable form
    z = -y_signed * raw
    loss = np.mean(np.logaddexp(0.0, z))
    penalty = 0.5 * lam_total * float(theta @ theta)
    return loss + penalty + float(noise @ theta) / n


def _gradient(theta, x, y_signed, lam_total, noise, n):
    raw = x @ theta[:-1] + theta[-1]
    # d/d(raw) log(1+exp(-y raw)) = -y * sigmoid(-y raw)
    deriv = -y_signed / (1.0 + np.exp(y_signed * raw))
    grad = np.empty_like(theta)
    grad[:-1] = (x.T @ deriv) / n
    grad[-1] = float(deriv.mean())
    grad += lam_total * theta + noise / n
    return grad


def fit_cms_matched(x, y, epsilon: float, C: float, data_norm: float, max_iter: int = 200):
    """Deterministic CMS objective: the private objective with the perturbation set to zero.

    Optimizer, tolerances, penalty, intercept treatment, and epsilon-dependent Delta
    match ``fit_cms_logistic``. The only change is ``noise = 0``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    n, d = x.shape
    cal = privacy_calibration(epsilon, n, C, data_norm)
    y_signed = np.where(y == 1, 1.0, -1.0)
    noise = np.zeros(d + 1)
    lam_total = cal["lambda"] + cal["delta"]
    theta0 = np.zeros(d + 1)

    def fun(theta):
        return _objective(theta, x, y_signed, lam_total, noise, n)

    def jac(theta):
        return _gradient(theta, x, y_signed, lam_total, noise, n)

    result = optimize.minimize(fun, theta0, method="L-BFGS-B", jac=jac, options={"maxiter": max_iter, "ftol": 1e-12})
    theta = np.asarray(result.x, dtype=float)
    grad_norm = float(np.linalg.norm(jac(theta))) if np.isfinite(theta).all() else math.inf
    return {
        "coef": theta[:-1].copy(),
        "intercept": float(theta[-1]),
        "success": bool(result.success) and bool(np.isfinite(theta).all()),
        "n_iter": int(result.nit),
        "message": str(result.message),
        "calibration": cal,
        "noise_norm": 0.0,
        "grad_norm": grad_norm,
        "objective": float(fun(theta)),
        "n_train": int(n),
        "lam_total": float(lam_total),
    }


def objective_gap_is_only_linear_term(x, y, epsilon: float, C: float, data_norm: float, noise: np.ndarray, theta: np.ndarray) -> float:
    """Return the maximum absolute deviation from ``J(theta; noise) - J(theta; 0) = noise·theta / n``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    n = x.shape[0]
    cal = privacy_calibration(epsilon, n, C, data_norm)
    y_signed = np.where(y == 1, 1.0, -1.0)
    lam_total = cal["lambda"] + cal["delta"]
    zero = np.zeros_like(noise)
    gap = _objective(theta, x, y_signed, lam_total, noise, n) - _objective(theta, x, y_signed, lam_total, zero, n)
    expected = float(noise @ theta) / n
    return abs(gap - expected)


def fit_cms_logistic(x, y, epsilon: float, C: float, data_norm: float, rng: np.random.Generator, max_iter: int = 200):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    n, d = x.shape
    observed = float(np.linalg.norm(x, axis=1).max())
    if observed > data_norm + 1e-8:
        raise ValueError(f"row norm {observed} exceeds declared data_norm {data_norm}")
    cal = privacy_calibration(epsilon, n, C, data_norm)
    y_signed = np.where(y == 1, 1.0, -1.0)
    noise = sample_objective_noise(d + 1, cal["noise_beta"], rng)
    lam_total = cal["lambda"] + cal["delta"]
    theta0 = np.zeros(d + 1)

    def fun(theta):
        return _objective(theta, x, y_signed, lam_total, noise, n)

    def jac(theta):
        return _gradient(theta, x, y_signed, lam_total, noise, n)

    result = optimize.minimize(fun, theta0, method="L-BFGS-B", jac=jac, options={"maxiter": max_iter, "ftol": 1e-12})
    theta = np.asarray(result.x, dtype=float)
    grad_norm = float(np.linalg.norm(jac(theta))) if np.isfinite(theta).all() else math.inf
    return {
        "coef": theta[:-1].copy(),
        "intercept": float(theta[-1]),
        "success": bool(result.success) and bool(np.isfinite(theta).all()),
        "n_iter": int(result.nit),
        "message": str(result.message),
        "calibration": cal,
        "noise_norm": float(np.linalg.norm(noise)),
        "grad_norm": grad_norm,
    }


def predict_proba(x, coef, intercept) -> np.ndarray:
    raw = np.asarray(x, dtype=float) @ coef + intercept
    return 1.0 / (1.0 + np.exp(-raw))
