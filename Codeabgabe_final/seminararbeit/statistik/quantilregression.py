"""Reusable numerical core; index-specific study designs are deliberately separate."""
from __future__ import annotations
import math
import warnings
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeWarning, linprog
def cutoffs(load, weights=None):
    values = np.asarray(load, float)
    if weights is not None:
        weights = np.asarray(weights)
        if np.any(weights < 0) or np.any(weights != np.floor(weights)):
            raise ValueError("Quantile cutoffs require nonnegative integer counts")
        values = np.repeat(values, weights.astype(int))
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Empty or non-finite load cutoff sample")
    return np.quantile(values, [0.1, 0.9], method="linear")


def group_codes(load, cuts):
    values = np.asarray(load)
    return np.where(values < cuts[0], 0, np.where(values > cuts[1], 2, 1))


def check_loss(residual, quantile, weights):
    return float(np.dot(weights, np.where(residual >= 0, quantile*residual,
                                          (quantile-1)*residual)))


@dataclass
class Fit:
    beta: np.ndarray
    info: dict


# Use the same solver for point estimates and weighted bootstrap fits (Sections 4.1, 4.3, and 4.4).
def fit_qr(matrix, outcome, quantile, weights=None, primal=False, nuisance_columns=()):
    """Minimise check loss by the dual LP; optionally validate via primal LP.

    Dual: min -y'a subject to X'a=0, w*(tau-1)<=a<=w*tau.
    beta is the negative equality marginal. The independent primal formulation
    uses sparse residual constraints and the interior-point/crossover solver.
    Centring and scaling are reversed before coefficients are returned.
    """
    matrix, outcome = np.asarray(matrix, float), np.asarray(outcome, float)
    weights = np.ones(len(outcome)) if weights is None else np.asarray(weights, float)
    if not 0 < quantile < 1 or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Invalid quantile/weights")
    active = weights > 0
    X, y, w = matrix[active], outcome[active], weights[active]
    if not np.isfinite(X).all() or not np.isfinite(y).all() or len(y) <= X.shape[1]:
        raise ValueError("Non-finite or insufficient observations")
    nuisance = list(nuisance_columns)
    omitted = [column for column in nuisance if np.ptp(X[:, column]) == 0]
    retained = [column for column in range(X.shape[1]) if column not in omitted]
    X = X[:, retained]
    centre = np.average(X, weights=w, axis=0)
    centre[0] = 0
    scale = np.sqrt(np.average((X-centre)**2, weights=w, axis=0))
    scale[0] = 1
    if np.any(scale <= 1e-12):
        raise ValueError("Constant non-nuisance regressor")
    Z = (X-centre)/scale
    rank = int(np.linalg.matrix_rank(Z))
    if rank != Z.shape[1]:
        raise ValueError(f"Rank-deficient fundamental/lag design: {rank}/{Z.shape[1]}")
    ycentre = float(np.average(y, weights=w))
    yscale = max(float(np.sqrt(np.average((y-ycentre)**2, weights=w))), 1)
    v = (y-ycentre)/yscale
    options = {"threads": 1, "dual_feasibility_tolerance": 1e-8,
               "primal_feasibility_tolerance": 1e-8}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=OptimizeWarning)
        if primal:
            n, p = Z.shape
            constraints = sparse.hstack([sparse.csc_matrix(Z), sparse.eye(n), -sparse.eye(n)], format="csc")
            cost = np.r_[np.zeros(p), quantile*w, (1-quantile)*w]
            result = linprog(cost, A_eq=constraints, b_eq=v,
                             bounds=[(None, None)]*p + [(0, None)]*(2*n),
                             method="highs-ipm", options=options)
            scaled_beta = result.x[:p] if result.success else None
        else:
            result = linprog(-v, A_eq=Z.T, b_eq=np.zeros(Z.shape[1]),
                             bounds=np.column_stack([(quantile-1)*w, quantile*w]),
                             method="highs-ds", options=options)
            scaled_beta = -result.eqlin.marginals if result.success else None
    if not result.success:
        raise RuntimeError(f"LP failed: {result.status}: {result.message}")
    coefficients = scaled_beta*yscale/scale
    coefficients[0] += ycentre-centre@coefficients
    beta = np.zeros(matrix.shape[1])
    beta[retained] = coefficients
    loss = check_loss(outcome[active]-matrix[active]@beta, quantile, w)
    lp_loss = float(result.fun*yscale*(1 if primal else -1))
    gap = abs(loss-lp_loss)
    if gap > 1e-6*max(1, loss):
        raise RuntimeError(f"LP/check-loss mismatch {gap}")
    info = dict(algorithm="primal_highs_ipm" if primal else "dual_highs_ds",
                iterations=int(result.nit), check_loss=loss, lp_loss=lp_loss,
                relative_objective_gap=gap/max(1, loss), rank=rank,
                active_rows=int(active.sum()), weight_sum=float(w.sum()),
                omitted_nuisance=omitted)
    return Fit(beta, info)


def block_weights(calendar_length, block_length, rng):
    if not 1 <= block_length <= calendar_length:
        raise ValueError("Invalid moving block length")
    starts = rng.integers(0, calendar_length-block_length+1,
                         size=math.ceil(calendar_length/block_length))
    selected = (starts[:, None]+np.arange(block_length)).ravel()[:calendar_length]
    return np.bincount(selected, minlength=calendar_length)
