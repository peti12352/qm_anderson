"""Tests for the variable-projection FSS fitter."""
from __future__ import annotations

import numpy as np

from src.fss import fit_fss
from src.fss_vp import fit_fss_vp


def _synthetic(seed: int = 4, noise: float = 0.002, free_y: bool = False):
    rng = np.random.default_rng(seed)
    x_c, nu, y = 0.506, 1.60, 2.2
    coeffs = np.array([0.55, 0.12, -0.015, 0.002])
    if free_y:
        sizes = (4, 6, 8, 10, 12, 16, 20)
        noise = 0.0005
        n_real = 1000
        correction = 0.30
    else:
        sizes = (6, 8, 10, 12, 16)
        n_real = 400
        correction = 0.08
    M_rows, x_rows, lam_rows, err_rows, sample_rows = [], [], [], [], []
    for M in sizes:
        for x in np.linspace(0.47, 0.54, 15):
            u = M ** (1 / nu) * (x - x_c) / x_c
            mean = sum(c * u ** k for k, c in enumerate(coeffs)) + correction * M ** (-y)
            samples = rng.normal(mean, noise, n_real)
            M_rows.append(M)
            x_rows.append(x)
            lam_rows.append(np.mean(samples))
            err_rows.append(np.std(samples, ddof=1) / np.sqrt(len(samples)))
            sample_rows.append(samples)
    return (np.array(M_rows), np.array(x_rows), np.array(lam_rows),
            np.array(err_rows), sample_rows)


def test_vp_recovers_fixed_y_parameters():
    M, x, lam, err, _ = _synthetic(free_y=False)
    result, details = fit_fss_vp(
        M, x, lam, err, x_c_guess=0.50, nu_guess=1.57,
        poly_order=3, y_irrel=2.2, n_corrections=1,
        x_range=(0.47, 0.54), n_boot=0,
    )
    assert abs(result.x_c - 0.506) < 0.001
    assert abs(result.nu - 1.60) < 0.02
    assert abs(result.b - 0.08) < 0.01
    assert details.n_data == len(x)


def test_vp_recovers_free_y_parameter():
    M, x, lam, err, _ = _synthetic(seed=8, free_y=True)
    result, details = fit_fss_vp(
        M, x, lam, err, x_c_guess=0.50, nu_guess=1.57,
        poly_order=3, y_irrel=1.5, fit_y_irrel=True, n_corrections=1,
        x_range=(0.47, 0.54), n_boot=0,
    )
    assert abs(result.x_c - 0.506) < 0.002
    assert abs(result.nu - 1.60) < 0.05
    assert abs(result.y_irrel - 2.2) < 0.25
    assert details.y_interval is None


def test_vp_raw_bootstrap_and_legacy_agreement():
    M, x, lam, err, samples = _synthetic(seed=11, free_y=False)
    vp, details = fit_fss_vp(
        M, x, lam, err, x_c_guess=0.50, nu_guess=1.57,
        poly_order=3, y_irrel=2.2, n_corrections=1,
        x_range=(0.47, 0.54), n_boot=20, lambda_samples=samples,
    )
    legacy = fit_fss(
        M.tolist(), x.tolist(), lam.tolist(), err.tolist(),
        x_c_guess=0.50, nu_guess=1.57, poly_order=3,
        y_irrel=2.2, n_corrections=1, x_range=(0.47, 0.54), n_boot=0,
    )
    assert abs(vp.x_c - legacy.x_c) < 1e-5
    assert abs(vp.nu - legacy.nu) < 1e-4
    assert vp.x_c_err > 0 and vp.nu_err > 0
    assert details.bootstrap_xc is not None and len(details.bootstrap_xc) == 20


def test_vp_paired_bootstrap_runs():
    M, x, lam, err, samples = _synthetic(seed=12, free_y=False)
    _, details = fit_fss_vp(
        M, x, lam, err, x_c_guess=0.50, nu_guess=1.57,
        poly_order=3, y_irrel=2.2, n_corrections=1,
        x_range=(0.47, 0.54), n_boot=5, lambda_samples=samples,
        paired_bootstrap=True,
    )
    assert details.bootstrap_xc is not None and len(details.bootstrap_xc) == 5


def test_vp_paired_bootstrap_rejects_unequal_counts():
    M, x, lam, err, samples = _synthetic(seed=13, free_y=False)
    samples[-1] = samples[-1][:-1]
    try:
        fit_fss_vp(
            M, x, lam, err, x_c_guess=0.50, nu_guess=1.57,
            poly_order=3, y_irrel=2.2, n_corrections=1,
            x_range=(0.47, 0.54), n_boot=2, lambda_samples=samples,
            paired_bootstrap=True,
        )
    except ValueError as exc:
        assert "equal realization counts" in str(exc)
    else:
        raise AssertionError("unequal paired samples should fail")
