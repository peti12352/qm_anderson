"""Variable-projection finite-size scaling fits.

For fixed (x_c, nu, y), the scaling-function polynomial and correction
amplitudes enter linearly.  Solving those coefficients by weighted least
squares leaves only two or three nonlinear parameters.  This is faster and
less sensitive to optimizer starts than optimizing every polynomial
coefficient simultaneously.

The public result is compatible with src.fss.FSSResult.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import least_squares

from src.fss import FSSResult


@dataclass
class VPFitDetails:
    chi2: float
    n_data: int
    n_params: int
    xc_interval: tuple[float, float] | None = None
    nu_interval: tuple[float, float] | None = None
    y_interval: tuple[float, float] | None = None
    bootstrap_xc: np.ndarray | None = None
    bootstrap_nu: np.ndarray | None = None
    bootstrap_y: np.ndarray | None = None


def _design_matrix(M: np.ndarray, x: np.ndarray, x_c: float, nu: float,
                   poly_order: int, y: float, n_corrections: int) -> np.ndarray:
    u = M ** (1.0 / nu) * (x - x_c) / x_c
    columns = [u ** k for k in range(poly_order + 1)]
    if y > 0:
        columns.append(M ** (-y))
        if n_corrections >= 2:
            columns.append(M ** (-2 * y))
    return np.column_stack(columns)


def _linear_solution(design: np.ndarray, lam: np.ndarray, err: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray, float]:
    weighted_design = design / err[:, None]
    weighted_lam = lam / err
    coeffs, _, _, _ = np.linalg.lstsq(weighted_design, weighted_lam, rcond=None)
    residual = (design @ coeffs - lam) / err
    return coeffs, residual, float(residual @ residual)


def _fit_nonlinear(M: np.ndarray, x: np.ndarray, lam: np.ndarray, err: np.ndarray,
                   x_c_guess: float, nu_guess: float, poly_order: int,
                   y_irrel: float, fit_y_irrel: bool, n_corrections: int,
                   x_bounds: tuple[float, float], start: np.ndarray | None = None,
                   max_nfev: int = 1000) -> tuple[np.ndarray, np.ndarray, float, bool]:
    n_poly = poly_order + 1
    fit_y = y_irrel > 0 and fit_y_irrel
    nonlinear_start = np.array(
        [x_c_guess, nu_guess] + ([y_irrel] if fit_y else []), dtype=np.float64
    ) if start is None else np.asarray(start, dtype=np.float64).copy()
    lower = np.array([x_bounds[0], 0.5] + ([0.2] if fit_y else []))
    upper = np.array([x_bounds[1], 3.0] + ([6.0] if fit_y else []))
    nonlinear_start = np.clip(nonlinear_start, lower + 1e-10, upper - 1e-10)

    def evaluate(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        x_c, nu = theta[:2]
        y = theta[2] if fit_y else y_irrel
        design = _design_matrix(M, x, x_c, nu, poly_order, y, n_corrections)
        return _linear_solution(design, lam, err)

    def residual(theta: np.ndarray) -> np.ndarray:
        return evaluate(theta)[1]

    result = least_squares(
        residual, nonlinear_start, bounds=(lower, upper), method="trf",
        x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-10,
        max_nfev=max_nfev,
    )
    coeffs, res, chi2 = evaluate(result.x)
    return result.x, coeffs, chi2, bool(result.success)


def fit_fss_vp(
    M_list: list[int] | np.ndarray,
    x_list: list[float] | np.ndarray,
    lam_list: list[float] | np.ndarray,
    err_list: list[float] | np.ndarray,
    x_c_guess: float,
    nu_guess: float = 1.57,
    poly_order: int = 3,
    n_boot: int = 500,
    x_range: tuple[float, float] | None = None,
    y_irrel: float = 0.0,
    fit_y_irrel: bool = False,
    n_corrections: int = 1,
    lambda_samples: list[np.ndarray] | np.ndarray | None = None,
    seed: int = 0,
    multi_start: bool = True,
    paired_bootstrap: bool = False,
) -> tuple[FSSResult, VPFitDetails]:
    """Fit Lambda_M(x)=F(M^(1/nu)(x-x_c)/x_c)+sum b_k M^(-k y).

    Parameters mirror :func:`src.fss.fit_fss`.  ``lambda_samples`` optionally
    supplies the individual per-realization Lambda_M values as a list of
    arrays (one per data point) or a rectangular ``(n_data, n_real)`` array.
    When supplied, the bootstrap resamples realizations rather than adding
    Gaussian noise to the means.  ``paired_bootstrap=True`` uses one common
    realization-index resample for every data point and therefore requires
    equal realization counts; use it only for genuine common-random-number
    bundles.
    """
    M = np.asarray(M_list, dtype=np.float64)
    x = np.asarray(x_list, dtype=np.float64)
    lam = np.asarray(lam_list, dtype=np.float64)
    err = np.asarray(err_list, dtype=np.float64)
    if not (len(M) == len(x) == len(lam) == len(err)):
        raise ValueError("M, x, Lambda, and error arrays must have equal length")
    if x_range is not None:
        keep = (x >= x_range[0]) & (x <= x_range[1])
        M, x, lam, err = M[keep], x[keep], lam[keep], err[keep]
        if lambda_samples is not None:
            if isinstance(lambda_samples, np.ndarray):
                lambda_samples = lambda_samples[keep]
            else:
                lambda_samples = [s for s, k in zip(lambda_samples, keep) if k]
    if np.any(err <= 0) or not np.all(np.isfinite(err)):
        raise ValueError("All statistical errors must be finite and positive")
    if np.any(M <= 0) or np.any(x <= 0):
        raise ValueError("M and x must be positive")

    n_poly = poly_order + 1
    n_corr = n_corrections if y_irrel > 0 else 0
    fit_y = y_irrel > 0 and fit_y_irrel
    n_linear = n_poly + n_corr
    n_nonlinear = 2 + int(fit_y)
    n_params = n_linear + n_nonlinear
    if len(x) <= n_params + 1:
        raise ValueError(f"Only {len(x)} data points for {n_params} parameters")

    if x_range is None:
        span = max(0.2 * abs(x_c_guess), 0.05)
        x_bounds = (max(1e-8, x_c_guess - span), x_c_guess + span)
    else:
        x_bounds = (float(x_range[0]), float(x_range[1]))
    if not (x_bounds[0] < x_c_guess < x_bounds[1]):
        x_c_guess = float(np.clip(x_c_guess, x_bounds[0] + 1e-8, x_bounds[1] - 1e-8))

    starts: list[np.ndarray] = []
    if multi_start:
        span = x_bounds[1] - x_bounds[0]
        y_starts = (y_irrel, 1.0, 2.5, 4.5) if fit_y else (y_irrel,)
        for xc in (x_c_guess, x_bounds[0] + 0.35 * span, x_bounds[0] + 0.65 * span):
            for nu in (nu_guess, 1.3, 2.0):
                for y0 in y_starts:
                    starts.append(np.array([xc, nu] + ([y0] if fit_y else [])))
    else:
        starts.append(np.array([x_c_guess, nu_guess] + ([y_irrel] if fit_y else [])))

    best = None
    for start in starts:
        candidate = _fit_nonlinear(
            M, x, lam, err, x_c_guess, nu_guess, poly_order, y_irrel,
            fit_y_irrel, n_corrections, x_bounds, start=start,
        )
        if best is None or candidate[2] < best[2]:
            best = candidate
    assert best is not None
    theta, coeffs, chi2, converged = best
    x_c, nu = float(theta[0]), float(theta[1])
    y = float(theta[2]) if fit_y else float(y_irrel)
    b = float(coeffs[n_poly]) if n_corr >= 1 else 0.0
    b2 = float(coeffs[n_poly + 1]) if n_corr >= 2 else 0.0
    dof = len(x) - n_params
    chi2_dof = chi2 / dof
    if chi2_dof > 5:
        warnings.warn(f"VP FSS chi2/dof={chi2_dof:.3f}; model/window may be inadequate")

    rng = np.random.default_rng(seed)
    boot_xc, boot_nu, boot_y = [], [], []
    boot_b, boot_b2 = [], []
    if n_boot > 0:
        for _ in range(n_boot):
            if lambda_samples is None:
                lam_boot = lam + rng.standard_normal(len(lam)) * err
            else:
                if isinstance(lambda_samples, np.ndarray):
                    if lambda_samples.ndim != 2 or lambda_samples.shape[0] != len(lam):
                        raise ValueError("lambda_samples array must have shape (n_data, n_real)")
                    if paired_bootstrap:
                        idx = rng.integers(0, lambda_samples.shape[1],
                                           size=lambda_samples.shape[1])
                        lam_boot = np.mean(lambda_samples[:, idx], axis=1)
                    else:
                        idx = rng.integers(0, lambda_samples.shape[1],
                                           size=lambda_samples.shape)
                        lam_boot = np.mean(
                            np.take_along_axis(lambda_samples, idx, axis=1), axis=1
                        )
                else:
                    if len(lambda_samples) != len(lam):
                        raise ValueError("lambda_samples list must have one array per data point")
                    counts = {len(samples) for samples in lambda_samples}
                    if paired_bootstrap and len(counts) != 1:
                        raise ValueError(
                            "paired_bootstrap requires equal realization counts"
                        )
                    if paired_bootstrap:
                        n_real = counts.pop()
                        idx = rng.integers(0, n_real, size=n_real)
                        lam_boot = np.array([
                            np.mean(samples[idx]) for samples in lambda_samples
                        ])
                    else:
                        lam_boot = np.array([
                            np.mean(samples[rng.integers(0, len(samples), size=len(samples))])
                            for samples in lambda_samples
                        ])
            boot = _fit_nonlinear(
                M, x, lam_boot, err, x_c, nu, poly_order, y_irrel,
                fit_y_irrel, n_corrections, x_bounds, start=theta, max_nfev=300,
            )
            boot_xc.append(float(boot[0][0]))
            boot_nu.append(float(boot[0][1]))
            boot_b.append(float(boot[1][n_poly]) if n_corr >= 1 else 0.0)
            boot_b2.append(float(boot[1][n_poly + 1]) if n_corr >= 2 else 0.0)
            if fit_y:
                boot_y.append(float(boot[0][2]))

    boot_xc_arr = np.asarray(boot_xc)
    boot_nu_arr = np.asarray(boot_nu)
    boot_y_arr = np.asarray(boot_y)
    boot_b_arr = np.asarray(boot_b)
    boot_b2_arr = np.asarray(boot_b2)
    result = FSSResult(
        x_c=x_c, nu=nu,
        x_c_err=float(np.std(boot_xc_arr, ddof=1)) if n_boot > 1 else 0.0,
        nu_err=float(np.std(boot_nu_arr, ddof=1)) if n_boot > 1 else 0.0,
        chi2_dof=float(chi2_dof), dof=int(dof), poly_order=poly_order,
        converged=converged, b=b,
        b_err=float(np.std(boot_b_arr, ddof=1)) if n_boot > 1 else 0.0,
        b2=b2, b2_err=float(np.std(boot_b2_arr, ddof=1)) if n_boot > 1 else 0.0,
        y_irrel=y,
        coeffs=coeffs[:n_poly],
    )
    details = VPFitDetails(
        chi2=float(chi2), n_data=len(x), n_params=n_params,
        xc_interval=tuple(np.percentile(boot_xc_arr, [16, 84])) if n_boot > 1 else None,
        nu_interval=tuple(np.percentile(boot_nu_arr, [16, 84])) if n_boot > 1 else None,
        y_interval=tuple(np.percentile(boot_y_arr, [16, 84])) if n_boot > 1 and fit_y else None,
        bootstrap_xc=boot_xc_arr if n_boot > 0 else None,
        bootstrap_nu=boot_nu_arr if n_boot > 0 else None,
        bootstrap_y=boot_y_arr if n_boot > 0 and fit_y else None,
    )
    return result, details
