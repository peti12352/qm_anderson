"""Re-analyse archived data with the variable-projection FSS implementation.

This script does not run transfer matrices.  It checks that the new fitter
reproduces the legacy central optimum, quantifies raw-realization bootstrap
errors, and exposes window/order/correction-exponent sensitivity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
from src.fss import fit_fss
from src.fss_vp import fit_fss_vp
from src.io_utils import load_lambda_samples


def subset(data: dict, widths: list[int], window: tuple[float, float]) -> dict:
    keep = np.isin(data["M"], widths) & (data["x"] >= window[0]) & (data["x"] <= window[1])
    samples = data["samples"]
    if isinstance(samples, np.ndarray):
        selected = samples[keep]
        mean = np.mean(selected, axis=1)
        stderr = np.std(selected, axis=1, ddof=1) / np.sqrt(selected.shape[1])
    else:
        selected = [s for s, k in zip(samples, keep) if k]
        mean = np.array([np.mean(s) for s in selected])
        stderr = np.array([np.std(s, ddof=1) / np.sqrt(len(s)) for s in selected])
    return {
        "M": data["M"][keep], "x": data["x"][keep],
        "samples": selected, "mean": mean, "stderr": stderr,
    }


def serialisable_result(result, details) -> dict:
    corr = None
    if details.bootstrap_xc is not None and len(details.bootstrap_xc) > 2:
        corr = float(np.corrcoef(details.bootstrap_xc, details.bootstrap_nu)[0, 1])
    return {
        "x_c": float(result.x_c), "nu": float(result.nu),
        "x_c_err": float(result.x_c_err), "nu_err": float(result.nu_err),
        "xc_interval_68": details.xc_interval, "nu_interval_68": details.nu_interval,
        "y_irrel": float(result.y_irrel), "y_interval_68": details.y_interval,
        "b": float(result.b), "b2": float(result.b2),
        "chi2": float(details.chi2), "chi2_dof": float(result.chi2_dof),
        "dof": int(result.dof), "n_data": int(details.n_data),
        "n_params": int(details.n_params), "corr_xc_nu": corr,
        "converged": bool(result.converged),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/fss_pipeline_validation.json"))
    parser.add_argument("--bootstrap", type=int, default=200)
    args = parser.parse_args()

    specs = {
        "sc_benchmark.h5": {
            "widths": [4, 6, 8, 10], "window": (15.0, 18.5), "guess": 16.5,
            "variants": [
                ("central", dict(y_irrel=1.12, poly_order=4)),
                ("literature_y", dict(y_irrel=2.8, poly_order=4)),
                ("order3", dict(y_irrel=1.12, poly_order=3)),
                ("order5", dict(y_irrel=1.12, poly_order=5)),
                ("no_correction", dict(y_irrel=0.0, poly_order=4)),
            ],
        },
        "sc_dilution_E3p1.h5": {
            "widths": [8, 10, 12], "window": (0.46, 0.54), "guess": 0.50,
            "variants": [
                ("central", dict(y_irrel=1.12, poly_order=4)),
                ("literature_y", dict(y_irrel=2.8, poly_order=4)),
                ("order3", dict(y_irrel=1.12, poly_order=3)),
                ("order5", dict(y_irrel=1.12, poly_order=5)),
                ("no_correction", dict(y_irrel=0.0, poly_order=4)),
            ],
        },
    }
    output = {}
    for filename, spec in specs.items():
        path = args.data_dir / filename
        if not path.exists():
            continue
        print(f"Loading {path}", flush=True)
        data = load_lambda_samples(path)
        base = subset(data, spec["widths"], spec["window"])
        file_rows = {}
        for name, kwargs in spec["variants"]:
            t0 = time.time()
            n_boot = args.bootstrap if name == "central" else 0
            result, details = fit_fss_vp(
                base["M"], base["x"], base["mean"], base["stderr"],
                x_c_guess=spec["guess"], nu_guess=1.57, n_boot=n_boot,
                x_range=spec["window"], lambda_samples=base["samples"],
                seed=20261227, **kwargs,
            )
            row = serialisable_result(result, details)
            row["seconds"] = float(time.time() - t0)
            file_rows[name] = row
            print(filename, name, json.dumps(row), flush=True)

        # Direct legacy-versus-VP comparison at the central model.
        legacy = fit_fss(
            base["M"].tolist(), base["x"].tolist(), base["mean"].tolist(),
            base["stderr"].tolist(), x_c_guess=spec["guess"], nu_guess=1.57,
            poly_order=4, n_boot=0, x_range=spec["window"],
            y_irrel=1.12, fit_y_irrel=False, n_corrections=1,
        )
        file_rows["legacy_central"] = {
            "x_c": float(legacy.x_c), "nu": float(legacy.nu),
            "chi2_dof": float(legacy.chi2_dof), "b": float(legacy.b),
        }
        output[filename] = file_rows

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
