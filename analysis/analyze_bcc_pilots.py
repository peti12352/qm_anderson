#!/usr/bin/env python3
"""Offline analysis of BCC dilution pilot HDF5 files.

The default inputs are the two pilot files written by
``runs/llm_chaos_scan.py``.  The script reads the stored Lambda_M statistics and
raw realizations with :mod:`src.io_utils`, reports pairwise crossings, and runs
fixed-``y=2.8`` variable-projection FSS fits with :mod:`src.fss_vp`.

No transfer-matrix or GPU job is run.  Results are printed as text; use
``--output`` to also write a JSON report.

Examples
--------
    python analysis/analyze_bcc_pilots.py
    python analysis/analyze_bcc_pilots.py --bootstrap 500
    python analysis/analyze_bcc_pilots.py \
        --input data/bcc_dilution_E3p1_pilot.h5 \
        --input data/bcc_dilution_E4p13_pilot.h5 \
        --output results/bcc_pilot_analysis.json

The BCC p_q values from a small-width pilot are diagnostics, not asymptotic
threshold measurements.  In particular, two widths provide insufficient
leverage for an asymptotic scaling analysis, so p_q and nu can trade off
against the correction amplitude.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fss_vp import fit_fss_vp  # noqa: E402

try:
    from src.io_utils import load_lambda, load_lambda_samples  # noqa: E402
except ModuleNotFoundError as exc:
    if exc.name != "jax":
        raise
    # src.io_utils has an unused top-level JAX import.  Its HDF5 readers are
    # h5py-only, so permit offline analysis in a minimal environment without
    # JAX while still using the project's I/O implementation.
    import types

    jax_stub = types.ModuleType("jax")
    jax_stub.__path__ = []
    jax_stub.numpy = types.ModuleType("jax.numpy")
    sys.modules["jax"] = jax_stub
    sys.modules["jax.numpy"] = jax_stub.numpy
    from src.io_utils import load_lambda, load_lambda_samples  # noqa: E402


DEFAULT_INPUTS = (
    "bcc_dilution_E3p1_pilot.h5",
    "bcc_dilution_E4p13_pilot.h5",
)
CLASSICAL_BCC_PC = 0.2459617
CLASSICAL_3D_PERCOLATION_NU = 0.876


def jsonable(value):
    """Convert NumPy/HDF5 values to strict, finite JSON-compatible objects."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def without_private(value):
    """Remove internal arrays from a report before serialization."""
    if isinstance(value, dict):
        return {
            key: without_private(item)
            for key, item in value.items()
            if not key.startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [without_private(item) for item in value]
    return value


def _energy(metadata: dict) -> float | None:
    value = metadata.get("E")
    if value is None:
        return None
    try:
        energy = float(value)
    except (TypeError, ValueError):
        return None
    return energy if math.isfinite(energy) else None


def _energy_label(data: dict) -> str:
    energy = data.get("energy")
    return f"E={energy:g}" if energy is not None else data["name"]


def load_pilot(path: Path, widths: list[int] | None = None,
               window: tuple[float, float] | None = None) -> dict:
    """Load one scan, validating the raw samples needed by the bootstrap."""
    if not path.is_file():
        raise FileNotFoundError(path)

    stored = load_lambda(path)
    raw = load_lambda_samples(path)
    metadata = jsonable(raw["metadata"])
    lattice = str(metadata.get("lattice", "unknown")).lower()
    run_type = str(metadata.get("run_type", "unknown")).lower()

    all_widths = sorted({int(m) for m in stored["M_list"]})
    all_x = np.asarray(stored["x_values"], dtype=float)
    if all_x.ndim != 1 or len(all_x) == 0 or not np.all(np.isfinite(all_x)):
        raise ValueError(f"{path}: x_values must be a nonempty finite 1-D grid")
    if len(np.unique(all_x)) != len(all_x):
        raise ValueError(f"{path}: duplicate x_values in metadata")
    all_x = np.sort(all_x)

    selected_widths = all_widths if widths is None else sorted(set(widths))
    missing_widths = sorted(set(selected_widths) - set(all_widths))
    if missing_widths:
        raise ValueError(f"{path}: requested widths absent from file: {missing_widths}")
    if not selected_widths:
        raise ValueError(f"{path}: no widths selected")

    if window is None:
        selected_x = all_x
        selected_window = (float(all_x[0]), float(all_x[-1]))
    else:
        selected_window = (float(window[0]), float(window[1]))
        selected_x = all_x[
            (all_x >= selected_window[0]) & (all_x <= selected_window[1])
        ]
    if len(selected_x) < 2:
        raise ValueError(f"{path}: selected window contains fewer than two p values")

    raw_samples = raw["samples"]
    sample_map: dict[tuple[int, float], np.ndarray] = {}
    for index, (m_value, x_value) in enumerate(zip(raw["M"], raw["x"])):
        sample = np.asarray(raw_samples[index], dtype=float)
        if sample.ndim != 1 or len(sample) == 0:
            raise ValueError(f"{path}: invalid raw sample shape at M={m_value}, x={x_value}")
        if not np.all(np.isfinite(sample)):
            raise ValueError(f"{path}: nonfinite raw Lambda sample at M={m_value}, x={x_value}")
        sample_map[(int(m_value), float(x_value))] = sample

    rows = []
    for m in all_widths:
        for x_value in all_x:
            x = float(x_value)
            try:
                mean, stderr = stored["lambda"][m][x]
                sample = sample_map[(m, x)]
            except KeyError as exc:
                raise ValueError(f"{path}: incomplete data at M={m}, p={x:g}") from exc
            mean = float(mean)
            stderr = float(stderr)
            if not math.isfinite(mean) or not math.isfinite(stderr) or stderr <= 0:
                raise ValueError(
                    f"{path}: Lambda mean/stderr must be finite with stderr > 0 "
                    f"at M={m}, p={x:g}"
                )
            rows.append({
                "M": m,
                "p": x,
                "lambda_mean": mean,
                "lambda_stderr": stderr,
                "n_real": int(len(sample)),
            })

    selected_x_set = set(selected_x.tolist())
    selected_rows = [
        row for row in rows
        if row["M"] in selected_widths and row["p"] in selected_x_set
    ]
    return {
        "name": path.name,
        "path": str(path),
        "metadata": metadata,
        "lattice": lattice,
        "run_type": run_type,
        "energy": _energy(metadata),
        "M_list": all_widths,
        "selected_M": selected_widths,
        "p_grid": all_x.tolist(),
        "window": list(selected_window),
        "analysis_p_grid": selected_x.tolist(),
        "rows": rows,
        "analysis_rows": selected_rows,
        "_sample_map": sample_map,
    }


def find_crossings(data: dict) -> list[dict]:
    """Find every interpolated crossing of stored means in the selected range."""
    widths = data["selected_M"]
    x = np.asarray(data["analysis_p_grid"], dtype=float)
    row_map = {(row["M"], row["p"]): row for row in data["analysis_rows"]}
    series = {
        m: np.asarray([row_map[(m, float(p))]["lambda_mean"] for p in x])
        for m in widths
    }

    crossings = []
    for m1, m2 in itertools.combinations(widths, 2):
        difference = series[m1] - series[m2]
        pair_crossings = []
        for index in range(len(x) - 1):
            d1 = float(difference[index])
            d2 = float(difference[index + 1])
            if d1 == 0.0:
                pair_crossings.append({
                    "x": float(x[index]),
                    "bracket": [float(x[index]), float(x[index])],
                    "kind": "grid_equality",
                    "slope": None,
                })
            if d1 * d2 < 0.0:
                crossing = float(x[index] - d1 * (x[index + 1] - x[index]) / (d2 - d1))
                pair_crossings.append({
                    "x": crossing,
                    "bracket": [float(x[index]), float(x[index + 1])],
                    "kind": "sign_change",
                    "slope": float((d2 - d1) / (x[index + 1] - x[index])),
                })
        if difference[-1] == 0.0:
            pair_crossings.append({
                "x": float(x[-1]),
                "bracket": [float(x[-1]), float(x[-1])],
                "kind": "grid_equality",
                "slope": None,
            })

        # A zero at a shared grid node is emitted only once by the loop above.
        unique = []
        seen = set()
        for crossing in pair_crossings:
            key = (crossing["x"], tuple(crossing["bracket"]), crossing["kind"])
            if key not in seen:
                seen.add(key)
                unique.append(crossing)
        adjacent = widths.index(m2) == widths.index(m1) + 1
        for crossing in unique:
            crossings.append({
                "pair": [m1, m2],
                "adjacent_width": adjacent,
                **crossing,
            })
    return crossings


def crossing_summary(crossings: list[dict]) -> dict:
    values = np.asarray([row["x"] for row in crossings], dtype=float)
    if len(values) == 0:
        return {"n": 0, "median": None, "min": None, "max": None, "spread": None}
    return {
        "n": int(len(values)),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "spread": float(values.max() - values.min()),
    }


def _fit_guess(data: dict, crossings: list[dict], explicit: float | None) -> float:
    if explicit is not None:
        return float(explicit)
    values = [row["x"] for row in crossings]
    if values:
        return float(np.median(values))
    low, high = data["window"]
    return float(0.5 * (low + high))


def run_fss(data: dict, crossings: list[dict], order: int, *, y: float,
            bootstrap: int, seed: int, nu_guess: float,
            x_c_guess: float | None) -> dict:
    """Run one fixed-y VP fit, optionally bootstrapping raw realizations."""
    rows = data["analysis_rows"]
    n_widths = len({row["M"] for row in rows})
    n_params = order + 4  # polynomial + one correction + x_c and nu
    base = {
        "poly_order": order,
        "y_irrel": y,
        "fit_y_irrel": False,
        "n_corrections": 1,
        "n_widths": n_widths,
        "n_data": len(rows),
        "n_params": n_params,
        "window": data["window"],
        "status": "skipped",
    }
    if n_widths < 2:
        return {**base, "reason": "at least two widths are required"}
    if len(rows) <= n_params + 1:
        return {
            **base,
            "reason": f"only {len(rows)} data points for {n_params} parameters",
        }

    samples = [data["_sample_map"][(row["M"], row["p"])] for row in rows]
    has_short_samples = any(len(sample) < 2 for sample in samples)
    n_boot = bootstrap if not has_short_samples else 0
    guess = _fit_guess(data, crossings, x_c_guess)
    fit_seed = int(seed + data["_file_index"] * 1009 + order * 17)
    caught = []
    try:
        with warnings.catch_warnings(record=True) as warning_rows:
            warnings.simplefilter("always")
            result, details = fit_fss_vp(
                [row["M"] for row in rows],
                [row["p"] for row in rows],
                [row["lambda_mean"] for row in rows],
                [row["lambda_stderr"] for row in rows],
                x_c_guess=guess,
                nu_guess=nu_guess,
                poly_order=order,
                n_boot=n_boot,
                x_range=tuple(data["window"]),
                y_irrel=y,
                fit_y_irrel=False,
                n_corrections=1,
                lambda_samples=samples if n_boot > 0 else None,
                seed=fit_seed,
                multi_start=True,
            )
        caught = [str(item.message) for item in warning_rows]
    except Exception as exc:  # Keep one failed fit from hiding the other diagnostics.
        return {
            **base,
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
            "bootstrap_requested": bootstrap,
            "bootstrap_used": 0,
        }

    bootstrap_report = {
        "method": "raw_realization" if n_boot > 0 else "none",
        "requested": bootstrap,
        "used": n_boot,
        "seed": fit_seed,
        "x_c_std": float(result.x_c_err) if n_boot > 1 else None,
        "nu_std": float(result.nu_err) if n_boot > 1 else None,
        "x_c_interval_68": None,
        "nu_interval_68": None,
        "x_c_interval_95": None,
        "nu_interval_95": None,
        "corr_x_c_nu": None,
    }
    if n_boot > 1 and details.bootstrap_xc is not None:
        boot_xc = np.asarray(details.bootstrap_xc)
        boot_nu = np.asarray(details.bootstrap_nu)
        bootstrap_report.update({
            "x_c_interval_68": np.percentile(boot_xc, [16, 84]).tolist(),
            "nu_interval_68": np.percentile(boot_nu, [16, 84]).tolist(),
            "x_c_interval_95": np.percentile(boot_xc, [2.5, 97.5]).tolist(),
            "nu_interval_95": np.percentile(boot_nu, [2.5, 97.5]).tolist(),
            "corr_x_c_nu": float(np.corrcoef(boot_xc, boot_nu)[0, 1]),
        })

    low, high = data["window"]
    boundary_tolerance = 1e-6 * max(high - low, 1e-12)
    at_boundary = min(result.x_c - low, high - result.x_c) <= boundary_tolerance
    caveats = [
        "Finite-size pilot diagnostic only; no asymptotic quantum threshold is claimed."
    ]
    if n_widths == 2:
        caveats.append(
            "With only two widths, p_c, nu, and the correction amplitude have "
            "insufficient leverage and can trade off; b and p_q/nu are not "
            "asymptotic determinations."
        )
    if not result.converged:
        caveats.append("The nonlinear optimizer did not converge.")
    if at_boundary:
        caveats.append("The fitted x_c lies on the selected window boundary.")
    if result.chi2_dof > 5:
        caveats.append("chi2/dof > 5 indicates an inadequate model or fit window.")
    if bootstrap > 0 and n_boot == 0:
        caveats.append("Raw-realization bootstrap skipped: some points have fewer than two samples.")

    return {
        **base,
        "status": "ok" if result.converged else "not_converged",
        "x_c_guess": guess,
        "x_c": float(result.x_c),
        "nu": float(result.nu),
        "b": float(result.b),
        "b_err": float(result.b_err) if n_boot > 1 else None,
        "coeffs": jsonable(result.coeffs),
        "chi2": float(details.chi2),
        "dof": int(result.dof),
        "chi2_dof": float(result.chi2_dof),
        "converged": bool(result.converged),
        "at_window_boundary": bool(at_boundary),
        "bootstrap": bootstrap_report,
        "warnings": caught,
        "caveats": caveats,
    }


def percolation_comparison(data: dict, classical_pc: float,
                           nu_perc: float) -> dict:
    """Compare a pilot p_q diagnostic with classical BCC percolation."""
    if data["lattice"] != "bcc":
        return {
            "status": "not_applicable",
            "reason": f"lattice is {data['lattice']!r}, not bcc",
        }

    def length_estimate(p_q: float | None) -> dict:
        if p_q is None:
            return {"p_q_diagnostic": None, "delta_p": None, "xi_perc_over_A": None}
        delta = float(p_q - classical_pc)
        out = {
            "p_q_diagnostic": float(p_q),
            "delta_p": delta,
            "xi_perc_over_A": None,
            "xi_perc_over_A_over_M_min": None,
            "xi_perc_over_A_over_M_max": None,
        }
        if delta > 0:
            scale = delta ** (-nu_perc)
            out.update({
                "xi_perc_over_A": float(scale),
                "xi_perc_over_A_over_M_min": float(scale / min(data["selected_M"])),
                "xi_perc_over_A_over_M_max": float(scale / max(data["selected_M"])),
            })
        return out

    fit_estimates = {}
    for order_key, fit in data["fss"].items():
        if fit["status"] == "ok":
            fit_estimates[order_key] = length_estimate(fit["x_c"])

    successful_orders = sorted(
        (int(key) for key in data["fss"] if data["fss"][key]["status"] == "ok"),
        reverse=True,
    )
    if successful_orders:
        primary_order = successful_orders[0]
        primary = length_estimate(data["fss"][str(primary_order)]["x_c"])
        source = f"vp_order_{primary_order}"
    else:
        adjacent = data["crossing_summary"]["adjacent"]
        all_pairs = data["crossing_summary"]["all"]
        summary = adjacent if adjacent["n"] else all_pairs
        primary = length_estimate(summary["median"])
        source = "adjacent_crossing_median" if adjacent["n"] else "all_crossing_median"
        if summary["n"] == 0:
            source = "unavailable"

    primary.update({
        "source": source,
        "classical_pc": classical_pc,
        "classical_nu_perc": nu_perc,
        "formula": "xi_perc = A * abs(p_q - p_c)^(-nu_perc)",
        "amplitude_note": (
            "xi_perc_over_A uses A=1 and is not an absolute length; the "
            "nonuniversal amplitude A must be known for comparison to M."
        ),
        "caveat": (
            "This p_q is a finite-size pilot diagnostic, not an asymptotic BCC "
            "quantum-percolation threshold."
        ),
    })
    if primary["delta_p"] is not None and primary["delta_p"] <= 0:
        primary["interpretation"] = (
            "The diagnostic is at or below the classical threshold; the "
            "above-threshold percolation-length formula is not applicable."
        )
    elif primary["xi_perc_over_A"] is not None:
        ratio = primary["xi_perc_over_A_over_M_min"]
        if ratio >= 1:
            primary["interpretation"] = (
                f"With A=1, xi_perc is comparable to or larger than the smallest "
                f"width (ratio={ratio:.3g}); percolation-crossover corrections "
                "may be substantial. A nonuniversal A can change this assessment."
            )
        else:
            primary["interpretation"] = (
                f"With A=1, xi_perc is smaller than the smallest width "
                f"(ratio={ratio:.3g}); this does not by itself validate the "
                "asymptotic regime because A is unknown."
            )
    else:
        primary["interpretation"] = "No p_q diagnostic was available."

    return {
        "status": "ok" if primary["p_q_diagnostic"] is not None else "unavailable",
        "primary": primary,
        "by_polynomial_order": fit_estimates,
    }


def compare_energies(first: dict, second: dict) -> dict:
    """Compare two scans, defining differences as higher-E minus lower-E."""
    if first.get("energy") is not None and second.get("energy") is not None:
        low, high = sorted((first, second), key=lambda item: item["energy"])
        direction = "higher_E_minus_lower_E"
    else:
        low, high = first, second
        direction = "second_input_minus_first_input"

    low_label = _energy_label(low)
    high_label = _energy_label(high)
    low_rows = {(row["M"], row["p"]): row for row in low["rows"]}
    high_rows = {(row["M"], row["p"]): row for row in high["rows"]}
    common_points = sorted(set(low_rows) & set(high_rows))
    lambda_differences = []
    for m, p in common_points:
        low_row = low_rows[(m, p)]
        high_row = high_rows[(m, p)]
        lambda_differences.append({
            "M": m,
            "p": p,
            "low_mean": low_row["lambda_mean"],
            "high_mean": high_row["lambda_mean"],
            "delta": high_row["lambda_mean"] - low_row["lambda_mean"],
            "quadrature_stderr": math.hypot(
                low_row["lambda_stderr"], high_row["lambda_stderr"]
            ),
        })

    if lambda_differences:
        largest = max(lambda_differences, key=lambda row: abs(row["delta"]))
        lambda_summary = {
            "status": "ok",
            "n_common_points": len(lambda_differences),
            "mean_abs_delta": float(np.mean([abs(row["delta"]) for row in lambda_differences])),
            "max_abs_delta": abs(largest["delta"]),
            "max_abs_delta_point": largest,
            "points": lambda_differences,
            "error_note": (
                "Quadrature stderr assumes independent realizations; equal scan "
                "seeds can induce common-random-number correlations."
            ),
        }
    else:
        lambda_summary = {
            "status": "no_common_points",
            "n_common_points": 0,
            "points": [],
        }

    crossing_comparison = []
    low_crossings: dict[tuple[int, int], list[float]] = {}
    high_crossings: dict[tuple[int, int], list[float]] = {}
    for target, source in ((low_crossings, low), (high_crossings, high)):
        for row in source["crossings"]:
            target.setdefault(tuple(row["pair"]), []).append(row["x"])
    for pair in sorted(set(low_crossings) & set(high_crossings)):
        low_values = np.asarray(low_crossings[pair])
        high_values = np.asarray(high_crossings[pair])
        crossing_comparison.append({
            "pair": list(pair),
            "low_crossings": low_values.tolist(),
            "high_crossings": high_values.tolist(),
            "low_median": float(np.median(low_values)),
            "high_median": float(np.median(high_values)),
            "delta_median": float(np.median(high_values) - np.median(low_values)),
        })

    fss_comparison = []
    for order in sorted(set(low["fss"]) & set(high["fss"])):
        low_fit = low["fss"][order]
        high_fit = high["fss"][order]
        if low_fit["status"] != "ok" or high_fit["status"] != "ok":
            continue
        fss_comparison.append({
            "poly_order": int(order),
            "low_x_c": low_fit["x_c"],
            "high_x_c": high_fit["x_c"],
            "delta_x_c": high_fit["x_c"] - low_fit["x_c"],
            "low_nu": low_fit["nu"],
            "high_nu": high_fit["nu"],
            "delta_nu": high_fit["nu"] - low_fit["nu"],
            "low_chi2_dof": low_fit["chi2_dof"],
            "high_chi2_dof": high_fit["chi2_dof"],
            "delta_chi2_dof": high_fit["chi2_dof"] - low_fit["chi2_dof"],
            "low_x_c_bootstrap_std": low_fit["bootstrap"]["x_c_std"],
            "high_x_c_bootstrap_std": high_fit["bootstrap"]["x_c_std"],
        })

    primary_comparison = None
    low_primary = low.get("percolation_comparison", {}).get("primary", {})
    high_primary = high.get("percolation_comparison", {}).get("primary", {})
    if low_primary.get("p_q_diagnostic") is not None and high_primary.get("p_q_diagnostic") is not None:
        primary_comparison = {
            "low_source": low_primary.get("source"),
            "high_source": high_primary.get("source"),
            "low_p_q_diagnostic": low_primary["p_q_diagnostic"],
            "high_p_q_diagnostic": high_primary["p_q_diagnostic"],
            "delta_p_q_diagnostic": (
                high_primary["p_q_diagnostic"] - low_primary["p_q_diagnostic"]
            ),
            "low_delta_p_from_classical_pc": low_primary.get("delta_p"),
            "high_delta_p_from_classical_pc": high_primary.get("delta_p"),
            "delta_delta_p": (
                high_primary["delta_p"] - low_primary["delta_p"]
                if low_primary.get("delta_p") is not None
                and high_primary.get("delta_p") is not None else None
            ),
        }

    return {
        "status": "ok",
        "direction": direction,
        "low_file": low["name"],
        "high_file": high["name"],
        "low_label": low_label,
        "high_label": high_label,
        "low_energy": low.get("energy"),
        "high_energy": high.get("energy"),
        "low_window": low["window"],
        "high_window": high["window"],
        "same_window": low["window"] == high["window"],
        "low_selected_M": low["selected_M"],
        "high_selected_M": high["selected_M"],
        "same_energy": low.get("energy") is not None and low.get("energy") == high.get("energy"),
        "lambda_comparison": lambda_summary,
        "crossing_comparison": crossing_comparison,
        "fss_comparison": fss_comparison,
        "primary_p_q_comparison": primary_comparison,
        "note": (
            "Energy differences are central-value diagnostics. No asymptotic "
            "threshold or significance claim is made from pilot widths."
        ),
    }


def _format_interval(interval) -> str:
    if interval is None:
        return "n/a"
    try:
        if not all(math.isfinite(float(value)) for value in interval):
            return "n/a"
    except (TypeError, ValueError):
        return "n/a"
    return f"[{interval[0]:.8g}, {interval[1]:.8g}]"


def print_file_report(data: dict) -> None:
    metadata = data["metadata"]
    energy = _energy_label(data)
    print(f"\n=== {data['path']} ===")
    print(
        f"lattice={data['lattice']} run_type={data['run_type']} {energy} "
        f"L={metadata.get('L', 'unknown')} n_real={metadata.get('n_real', 'unknown')}"
    )
    print(f"M values: {data['M_list']}")
    print(
        f"p grid ({len(data['p_grid'])} points, "
        f"[{data['p_grid'][0]:.8g}, {data['p_grid'][-1]:.8g}]): "
        + ", ".join(f"{p:.8g}" for p in data["p_grid"])
    )
    if data["selected_M"] != data["M_list"] or tuple(data["analysis_p_grid"]) != tuple(data["p_grid"]):
        print(f"Analysis selection: M={data['selected_M']}, window={data['window']}")

    print("\nLambda_M = <1/(M gamma_min)> (stored mean +/- stderr):")
    print("  M       p       Lambda          stderr       N_real")
    for row in data["rows"]:
        print(
            f"  {row['M']:3d}  {row['p']:.8g}  {row['lambda_mean']:.10g}  "
            f"+/- {row['lambda_stderr']:.6g}  {row['n_real']}"
        )

    print("\nAll pairwise crossings in the scanned range (linear interpolation of means):")
    if not data["crossings"]:
        print("  none")
    for row in data["crossings"]:
        adjacent = " adjacent" if row["adjacent_width"] else ""
        print(
            f"  M{row['pair'][0]}-M{row['pair'][1]}{adjacent}: "
            f"p={row['x']:.10g} bracket={row['bracket']} ({row['kind']})"
        )
    summary = data["crossing_summary"]["all"]
    print(
        f"  all-pair summary: n={summary['n']}, median={summary['median']}, "
        f"range={summary['min']}..{summary['max']}"
    )

    print("Adjacent-width crossings (neighbors in the available M list):")
    adjacent_rows = [row for row in data["crossings"] if row["adjacent_width"]]
    if not adjacent_rows:
        print("  none")
    for row in adjacent_rows:
        print(f"  M{row['pair'][0]}-M{row['pair'][1]}: p={row['x']:.10g}")
    adjacent_summary = data["crossing_summary"]["adjacent"]
    print(
        f"  adjacent summary: n={adjacent_summary['n']}, "
        f"median={adjacent_summary['median']}, range={adjacent_summary['min']}..{adjacent_summary['max']}"
    )

    print("\nVariable-projection FSS (fixed y, one M^-y correction):")
    for order_key, fit in data["fss"].items():
        if fit["status"] != "ok":
            print(f"  polynomial order {order_key}: {fit['status']}: {fit['reason']}")
            continue
        bootstrap = fit["bootstrap"]
        if bootstrap["used"] > 1:
            uncertainty = (
                f"x_c={fit['x_c']:.10g} +/- {bootstrap['x_c_std']:.6g} (stat), "
                f"nu={fit['nu']:.8g} +/- {bootstrap['nu_std']:.6g} (stat)"
            )
        else:
            uncertainty = f"x_c={fit['x_c']:.10g}, nu={fit['nu']:.8g} (no bootstrap error)"
        print(
            f"  polynomial order {order_key}: {uncertainty}; b={fit['b']:.8g}; "
            f"chi2/dof={fit['chi2_dof']:.6g}; dof={fit['dof']}; "
            f"n_data={fit['n_data']}; converged={fit['converged']}"
        )
        print(
            f"    raw-realization bootstrap: n={bootstrap['used']}, "
            f"x_c 68%={_format_interval(bootstrap['x_c_interval_68'])}, "
            f"nu 68%={_format_interval(bootstrap['nu_interval_68'])}"
        )
        for caveat in fit["caveats"]:
            print(f"    caveat: {caveat}")

    percolation = data["percolation_comparison"]
    print("\nClassical BCC percolation comparison:")
    if percolation["status"] != "ok":
        print(f"  {percolation['status']}: {percolation['reason']}")
    else:
        primary = percolation["primary"]
        print(
            f"  classical p_c={primary['classical_pc']:.7f}, "
            f"nu_perc={primary['classical_nu_perc']:.3f}"
        )
        print(
            f"  pilot p_q diagnostic ({primary['source']}): "
            f"{primary['p_q_diagnostic']:.10g}"
        )
        print(f"  p_q - p_c = {primary['delta_p']:.10g}")
        if primary["xi_perc_over_A"] is not None:
            print(
                f"  xi_perc/A = |p_q-p_c|^-nu_perc = {primary['xi_perc_over_A']:.8g}; "
                f"xi_perc/(A M_min)={primary['xi_perc_over_A_over_M_min']:.8g}"
            )
        print(f"  {primary['interpretation']}")
        print(f"  {primary['amplitude_note']}")
        print(f"  {primary['caveat']}")


def print_energy_comparison(comparison: dict) -> None:
    print("\n=== Energy comparison ===")
    if comparison["status"] != "ok":
        print(f"  {comparison['status']}: {comparison['reason']}")
        return
    print(
        f"  {comparison.get('high_label', comparison['high_file'])} "
        f"minus {comparison.get('low_label', comparison['low_file'])} "
        f"({comparison['direction']})"
    )
    if not comparison["same_window"]:
        print(
            f"  window warning: low-E window={comparison['low_window']}, "
            f"high-E window={comparison['high_window']}; FSS differences are not like-for-like."
        )
    lambda_summary = comparison["lambda_comparison"]
    if lambda_summary["status"] == "ok":
        point = lambda_summary["max_abs_delta_point"]
        print(
            f"  Lambda on {lambda_summary['n_common_points']} common (M,p) points: "
            f"mean|delta|={lambda_summary['mean_abs_delta']:.8g}, "
            f"max|delta|={lambda_summary['max_abs_delta']:.8g} "
            f"at M={point['M']}, p={point['p']:.8g}"
        )
        print(f"  {lambda_summary['error_note']}")
    else:
        print("  Lambda comparison: no common (M,p) points")
    if comparison["crossing_comparison"]:
        print("  Crossing-median differences:")
        for row in comparison["crossing_comparison"]:
            print(
                f"    M{row['pair'][0]}-M{row['pair'][1]}: "
                f"delta={row['delta_median']:.10g}"
            )
    if comparison["fss_comparison"]:
        print("  VP central-fit differences:")
        for row in comparison["fss_comparison"]:
            print(
                f"    order {row['poly_order']}: delta x_c={row['delta_x_c']:.10g}, "
                f"delta nu={row['delta_nu']:.8g}, "
                f"delta chi2/dof={row['delta_chi2_dof']:.8g}"
            )
    primary = comparison["primary_p_q_comparison"]
    if primary is not None:
        print(
            f"  pilot p_q diagnostic difference: {primary['delta_p_q_diagnostic']:.10g}; "
            f"difference in (p_q-p_classical): {primary['delta_delta_p']:.10g}"
        )
    print(f"  {comparison['note']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, action="append", default=None,
        help="HDF5 input; repeat for multiple files (default: the two BCC pilots)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--widths", type=int, nargs="+", default=None,
                        help="widths to include in crossing/FSS analysis")
    parser.add_argument("--window", type=float, nargs=2, default=None,
                        metavar=("P_MIN", "P_MAX"), help="inclusive analysis window")
    parser.add_argument("--poly-orders", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--y-irrel", type=float, default=2.8,
                        help="fixed irrelevant exponent (default: 2.8)")
    parser.add_argument("--nu-guess", type=float, default=1.57)
    parser.add_argument("--xc-guess", type=float, default=None,
                        help="optional initial p_q guess; otherwise use crossing median")
    parser.add_argument("--bootstrap", type=int, default=200,
                        help="raw-realization bootstrap draws per VP fit (default: 200)")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--classical-pc", type=float, default=CLASSICAL_BCC_PC)
    parser.add_argument("--nu-perc", type=float, default=CLASSICAL_3D_PERCOLATION_NU)
    parser.add_argument("--output", type=Path, default=None,
                        help="optional JSON output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    if any(order < 1 for order in args.poly_orders):
        parser.error("--poly-orders must be positive")
    if len(set(args.poly_orders)) != len(args.poly_orders):
        parser.error("--poly-orders must not contain duplicates")
    if args.y_irrel <= 0 or not math.isfinite(args.y_irrel):
        parser.error("--y-irrel must be finite and positive")
    if not 0 < args.classical_pc < 1:
        parser.error("--classical-pc must lie in (0,1)")
    if args.nu_perc <= 0 or not math.isfinite(args.nu_perc):
        parser.error("--nu-perc must be finite and positive")
    if args.window is not None:
        if not all(math.isfinite(value) for value in args.window) or args.window[0] >= args.window[1]:
            parser.error("--window must contain two finite values with P_MIN < P_MAX")
        window = (float(args.window[0]), float(args.window[1]))
    else:
        window = None

    inputs = args.input if args.input else [args.data_dir / name for name in DEFAULT_INPUTS]
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "inputs": [str(path) for path in inputs],
            "widths": args.widths,
            "window": window,
            "poly_orders": args.poly_orders,
            "y_irrel": args.y_irrel,
            "nu_guess": args.nu_guess,
            "xc_guess": args.xc_guess,
            "bootstrap": args.bootstrap,
            "seed": args.seed,
            "classical_bcc_pc": args.classical_pc,
            "classical_3d_percolation_nu": args.nu_perc,
        },
        "missing": [],
        "errors": [],
        "files": [],
        "energy_comparison": {
            "status": "requires_two_files",
            "reason": "at least two successfully loaded inputs are required",
        },
        "notes": [
            "Crossings are linear interpolations of stored Lambda_M means over the selected range.",
            "VP fits use fixed y=2.8 and one additive M^-y correction by default.",
            "Bootstrap errors, when enabled, resample raw realizations rather than adding Gaussian noise.",
            "Small-width p_q values are finite-size diagnostics, not asymptotic threshold measurements.",
        ],
    }

    analyses = []
    for file_index, path in enumerate(inputs):
        if not path.is_file():
            report["missing"].append(str(path))
            print(f"Missing input: {path}")
            continue
        try:
            data = load_pilot(path, widths=args.widths, window=window)
            data["_file_index"] = file_index
            data["crossings"] = find_crossings(data)
            data["crossing_summary"] = {
                "all": crossing_summary(data["crossings"]),
                "adjacent": crossing_summary(
                    [row for row in data["crossings"] if row["adjacent_width"]]
                ),
            }
            data["fss"] = {
                str(order): run_fss(
                    data, data["crossings"], order,
                    y=args.y_irrel, bootstrap=args.bootstrap, seed=args.seed,
                    nu_guess=args.nu_guess, x_c_guess=args.xc_guess,
                )
                for order in args.poly_orders
            }
            data["percolation_comparison"] = percolation_comparison(
                data, args.classical_pc, args.nu_perc
            )
            analyses.append(data)
            report["files"].append(data)
            print_file_report(data)
        except Exception as exc:
            message = f"{path}: {type(exc).__name__}: {exc}"
            report["errors"].append(message)
            print(f"Error: {message}", file=sys.stderr)

    if len(analyses) >= 2:
        comparison_inputs = sorted(
            analyses,
            key=lambda item: (
                item.get("energy") is None,
                item.get("energy") if item.get("energy") is not None else 0.0,
                item["name"],
            ),
        )
        comparison = compare_energies(comparison_inputs[0], comparison_inputs[1])
        report["energy_comparison"] = comparison
        print_energy_comparison(comparison)

    if not analyses:
        print("\nNo pilot HDF5 files were available; no BCC result is reported.")
        print(
            "Readiness: the offline analysis script is installed and awaits "
            "data/bcc_dilution_E3p1_pilot.h5 and data/bcc_dilution_E4p13_pilot.h5."
        )
        report["status"] = "error" if report["errors"] else "no_data"
    else:
        report["status"] = "ok" if not report["errors"] else "partial"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(jsonable(without_private(report)), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote {args.output}")

    if report["errors"]:
        return 1
    if not analyses and args.input:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
