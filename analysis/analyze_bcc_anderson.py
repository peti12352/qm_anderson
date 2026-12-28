"""Combine BCC Anderson production widths and benchmark against W_c=20.85."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
from src.fss_vp import fit_fss_vp
from src.io_utils import load_lambda_samples


def load_combined(paths: list[Path], window: tuple[float, float]) -> dict:
    rows = []
    for path in paths:
        data = load_lambda_samples(path)
        keep_x = (data["x"] >= window[0]) & (data["x"] <= window[1])
        keep = keep_x
        raw_samples = data["samples"]
        if isinstance(raw_samples, np.ndarray):
            selected_samples = raw_samples[keep]
        else:
            selected_samples = [s for s, k in zip(raw_samples, keep) if k]
        for M, x, sample in zip(data["M"][keep], data["x"][keep], selected_samples):
            rows.append((int(M), float(x), np.asarray(sample), str(path)))
    rows.sort(key=lambda row: (row[0], row[1]))
    return {"M": np.array([r[0] for r in rows]), "x": np.array([r[1] for r in rows]),
            "samples": [r[2] for r in rows], "sources": [r[3] for r in rows]}


def fit(data: dict, order: int, bootstrap: int, window: tuple[float, float], y: float) -> dict:
    samples = data["samples"]
    mean = np.array([s.mean() for s in samples])
    stderr = np.array([s.std(ddof=1) / np.sqrt(len(s)) for s in samples])
    result, details = fit_fss_vp(
        data["M"], data["x"], mean, stderr, x_c_guess=20.85, nu_guess=1.57,
        poly_order=order, n_boot=bootstrap, x_range=window, y_irrel=y,
        n_corrections=1, lambda_samples=samples, seed=20261227,
    )
    return {
        "poly_order": order, "W_c": float(result.x_c), "W_c_err": float(result.x_c_err),
        "nu": float(result.nu), "nu_err": float(result.nu_err),
        "chi2_dof": float(result.chi2_dof), "dof": int(result.dof),
        "W_c_interval_68": details.xc_interval, "nu_interval_68": details.nu_interval,
        "b": float(result.b), "b_err": float(result.b_err),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--window", nargs=2, type=float, default=(20.3, 21.5))
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--y", type=float, default=2.8)
    parser.add_argument("--orders", default="2,3")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    orders = [int(x) for x in args.orders.split(",")]
    window = tuple(args.window)
    report = {"inputs": [str(p) for p in args.inputs], "window": window, "y": args.y,
              "orders": orders, "individual": {}, "combined": {}}
    for path in args.inputs:
        data = load_combined([path], window)
        individual_widths = sorted(set(data["M"].tolist()))
        if len(individual_widths) >= 2:
            individual_fits = {str(order): fit(data, order, args.bootstrap, window, args.y) for order in orders}
        else:
            individual_fits = {"status": "insufficient_widths", "reason": "at least two widths are required for FSS"}
        report["individual"][path.name] = {
            "widths": individual_widths,
            "fits": individual_fits,
        }
    combined = load_combined(args.inputs, window)
    report["combined"] = {
        "widths": sorted(set(combined["M"].tolist())),
        "fits": {str(order): fit(combined, order, args.bootstrap, window, args.y) for order in orders},
    }
    print(json.dumps(report, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else float(x)))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else float(x)))


if __name__ == "__main__":
    main()
