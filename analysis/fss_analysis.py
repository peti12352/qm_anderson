"""Offline, raw-realization FSS summary for the current datasets.

Uses the variable-projection fitter and literature-motivated y=2.8.  Missing
BCC data are reported as missing; no threshold or universality claim is
constructed from absent or two-width data.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
from src.fss_vp import fit_fss_vp
from src.io_utils import load_lambda_samples


def analyse(path: Path, widths: list[int], window: tuple[float, float], guess: float,
            bootstrap: int = 200) -> None:
    data = load_lambda_samples(path, widths)
    keep = np.isin(data["M"], widths) & (data["x"] >= window[0]) & (data["x"] <= window[1])
    raw_samples = data["samples"]
    if isinstance(raw_samples, np.ndarray):
        samples = raw_samples[keep]
        mean = np.mean(samples, axis=1)
        stderr = np.std(samples, axis=1, ddof=1) / np.sqrt(samples.shape[1])
    else:
        samples = [s for s, k in zip(raw_samples, keep) if k]
        mean = np.array([np.mean(s) for s in samples])
        stderr = np.array([np.std(s, ddof=1) / np.sqrt(len(s)) for s in samples])
    result, details = fit_fss_vp(
        data["M"][keep], data["x"][keep], mean, stderr,
        x_c_guess=guess, nu_guess=1.57, poly_order=4, n_boot=bootstrap,
        x_range=window, y_irrel=2.8, n_corrections=1,
        lambda_samples=samples, seed=20261227,
    )
    print(f"\n{path.name}: M={widths}, window={window}, y=2.8")
    print(f"  x_c   = {result.x_c:.8f} +/- {result.x_c_err:.8f} (stat)")
    print(f"  nu    = {result.nu:.6f} +/- {result.nu_err:.6f} (stat)")
    print(f"  b     = {result.b:.6f} +/- {result.b_err:.6f}")
    print(f"  chi2/dof = {result.chi2_dof:.4f}, dof={result.dof}, converged={result.converged}")
    if details.xc_interval is not None:
        print(f"  68% bootstrap intervals: x_c={details.xc_interval}, nu={details.nu_interval}")


def main() -> None:
    benchmark = Path("data/sc_benchmark.h5")
    if benchmark.exists():
        analyse(benchmark, [4, 6, 8, 10], (15.0, 18.5), 16.5)
    dilution = Path("data/sc_dilution_E3p1.h5")
    if dilution.exists():
        analyse(dilution, [8, 10, 12], (0.46, 0.54), 0.50)
        print("\n  NOTE: this is a finite-size pilot fit, not an asymptotic SC threshold.")
    for path in (Path("data/bcc_dilution_E3p1.h5"), Path("data/bcc_dilution_E4p13.h5")):
        if path.exists():
            data = load_lambda_samples(path)
            widths = sorted(set(int(m) for m in data["M"]))
            x = data["x"]
            analyse(path, widths, (float(x.min()), float(x.max())), float(np.median(x)))
        else:
            print(f"\n{path.name}: not present; no BCC result.")
    bcc_anderson = Path("data/bcc_anderson_pilot.h5")
    if bcc_anderson.exists():
        analyse(bcc_anderson, [5, 7, 9], (20.3, 21.5), 20.85)
        print("\n  NOTE: BCC Anderson pilot; compare W_c with 20.85 and nu with 1.6.")
    else:
        print("\ndata/bcc_anderson_pilot.h5: not present; BCC solver benchmark pending.")


if __name__ == "__main__":
    main()
