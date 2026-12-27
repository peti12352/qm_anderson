"""Pairwise-crossing extrapolation for quasi-1D localization data.

For adjacent widths M_i, M_{i+1}, locate the crossing x_i by linear
interpolation.  Fit x_i = x_c + a M_eff^(-omega), with M_eff the harmonic mean
of the two widths.  At least three crossings are required; otherwise only the
raw crossings are reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
from src.io_utils import load_lambda_samples


def find_crossings(data: dict, widths: list[int], window: tuple[float, float]) -> list[dict]:
    rows = []
    for m1, m2 in zip(widths[:-1], widths[1:]):
        mask1 = data["M"] == m1
        mask2 = data["M"] == m2
        x1, s1 = data["x"][mask1], data["samples"][mask1]
        x2, s2 = data["x"][mask2], data["samples"][mask2]
        if not np.array_equal(x1, x2):
            raise ValueError("Widths must share the same control-parameter grid")
        diff = s1.mean(axis=1) - s2.mean(axis=1)
        for i in range(len(x1) - 1):
            if not (window[0] <= x1[i] <= x1[i + 1] <= window[1]):
                continue
            if diff[i] == 0:
                cross = float(x1[i])
                bracket = (float(x1[i]), float(x1[i]))
            elif diff[i] * diff[i + 1] < 0:
                cross = float(x1[i] - diff[i] * (x1[i + 1] - x1[i]) / (diff[i + 1] - diff[i]))
                bracket = (float(x1[i]), float(x1[i + 1]))
            else:
                continue
            rows.append({"M1": m1, "M2": m2, "i": i, "x": cross, "bracket": bracket,
                         "M_eff": float(2 * m1 * m2 / (m1 + m2))})
    return rows


def bootstrap_crossing(row: dict, data: dict, rng: np.random.Generator) -> float:
    m1, m2, i = row["M1"], row["M2"], row["i"]
    s1 = data["samples"][data["M"] == m1]
    s2 = data["samples"][data["M"] == m2]
    n_real = s1.shape[1]
    d = []
    for samples in (s1, s2):
        idx = rng.integers(0, n_real, size=n_real)
        d.append(float(samples[i, idx].mean()))
    idx = rng.integers(0, n_real, size=n_real)
    d_next_1 = float(s1[i + 1, idx].mean())
    idx = rng.integers(0, n_real, size=n_real)
    d_next_2 = float(s2[i + 1, idx].mean())
    diff1, diff2 = d[0] - d[1], d_next_1 - d_next_2
    lo, hi = row["bracket"]
    if lo == hi or diff2 == diff1:
        return row["x"]
    return float(lo - diff1 * (hi - lo) / (diff2 - diff1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--widths", required=True)
    parser.add_argument("--window", nargs=2, type=float, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    widths = [int(m) for m in args.widths.split(",")]
    data = load_lambda_samples(args.data, widths)
    crossings = find_crossings(data, widths, tuple(args.window))
    report = {"data": str(args.data), "widths": widths, "window": args.window,
              "crossings": crossings}
    if len(crossings) >= 3:
        # Local import avoids a circular dependency in the module-level helper.
        from scipy.optimize import least_squares
        m = np.array([c["M_eff"] for c in crossings])
        x0 = np.array([c["x"] for c in crossings])
        span = max(float(np.ptp(x0)), 1e-3)

        def fit_values(xs, start):
            def residual(theta):
                return (theta[0] + theta[1] * m ** (-theta[2]) - xs) / span
            lower = np.array([float(np.min(xs) - span), -100 * span, 0.05])
            upper = np.array([float(np.max(xs) + span), 100 * span, 5.0])
            start = np.clip(np.asarray(start, dtype=float), lower + 1e-12, upper - 1e-12)
            return least_squares(
                residual, start,
                bounds=(lower, upper),
                max_nfev=5000,
            )

        candidates = [fit_values(x0, [float(np.min(x0)), span, w])
                      for w in (0.5, 1.0, 1.5, 2.0)]
        best = min(candidates, key=lambda r: float(np.sum(r.fun ** 2)))
        rng = np.random.default_rng(20261227)
        boot = []
        for _ in range(args.bootstrap):
            xs = np.array([bootstrap_crossing(c, data, rng) for c in crossings])
            fit = fit_values(xs, best.x)
            boot.append(fit.x)
        boot = np.asarray(boot)
        report["extrapolation"] = {
            "x_c": float(best.x[0]), "a": float(best.x[1]), "omega": float(best.x[2]),
            "x_c_err": float(np.std(boot[:, 0], ddof=1)),
            "omega_err": float(np.std(boot[:, 2], ddof=1)),
            "x_c_ci95": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
            "omega_ci95": np.percentile(boot[:, 2], [2.5, 97.5]).tolist(),
            "residual_norm": float(np.linalg.norm(best.fun)),
        }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
