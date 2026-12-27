"""Extrapolate paired bar-length convergence scans to infinite length."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def fit_lengths(rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda r: r["L"])
    L = np.array([r["L"] for r in rows], dtype=float)
    y = np.array([r["lambda_mean"] for r in rows], dtype=float)
    if len(rows) < 3:
        return {"status": "need_at_least_three_lengths"}
    scale = max(float(np.ptp(y)), 1e-6)

    def residual(theta, alpha):
        linf, a = theta
        return (linf + a * L ** (-alpha) - y) / scale

    fixed = least_squares(lambda theta: residual(theta, 1.0),
                          [float(y[-1]), float((y[-1] - y[0]) * L[0])],
                          max_nfev=5000)
    free = least_squares(
        lambda theta: residual(theta[:2], theta[2]),
        [float(fixed.x[0]), float(fixed.x[1]), 1.0],
        bounds=([-np.inf, -np.inf, 0.2], [np.inf, np.inf, 3.0]),
        max_nfev=5000,
    )
    return {
        "status": "ok",
        "lengths": L.astype(int).tolist(),
        "lambda_means": y.tolist(),
        "fixed_alpha_1": {
            "lambda_inf": float(fixed.x[0]), "a": float(fixed.x[1]),
            "residual_norm": float(np.linalg.norm(fixed.fun)),
        },
        "free_alpha": {
            "lambda_inf": float(free.x[0]), "a": float(free.x[1]),
            "alpha": float(free.x[2]),
            "residual_norm": float(np.linalg.norm(free.fun)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = {}
    groups: dict[tuple, list[dict]] = {}
    for path in args.inputs:
        rows = json.loads(path.read_text())
        if not rows:
            continue
        key = tuple(rows[0].get(k) for k in ("lattice", "M", "E", "W", "p"))
        groups.setdefault(key, []).extend(rows)
    for key, rows in groups.items():
        report["_".join(str(x) for x in key)] = fit_lengths(rows)
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
