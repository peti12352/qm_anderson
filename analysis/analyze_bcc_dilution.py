#!/usr/bin/env python3
"""Combine BCC dilution production HDF5 files across widths.

The BCC production plan splits widths across servers: M=9,11,13 are written
by one scan and M=15 by another.  This script merges raw per-realization
Lambda_M samples from explicit ``--input`` files, refuses ambiguous duplicate
(M, p) points, reports pairwise crossings (with optional raw-realization
crossing bootstrap), and runs fixed-y variable-projection FSS fits with
raw-realization bootstrap.  Inputs using ``key_mode="matched"`` with a common
seed and equal realization counts are resampled as paired bundles; legacy or
unequal-count inputs retain independent per-point resampling.

No transfer-matrix or GPU job is run here.  Results are finite-size constraints
for the listed widths and windows, not by themselves an asymptotic threshold.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
from src.fss_vp import fit_fss_vp
from src.io_utils import load_lambda, load_lambda_samples

DEFAULT_CLASSICAL_BCC_PC = 0.2459615


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return value


def _metadata_subset(metadata: dict) -> dict:
    keys = (
        "lattice", "run_type", "E", "W", "t", "L", "n_real", "seed",
        "batch_size", "qr_method", "qr_interval", "absent_energy",
        "burn_in", "positive_modes", "code_commit", "config_hash", "host",
        "started_utc", "finished_utc",
    )
    return jsonable({key: metadata[key] for key in keys if key in metadata})


def _finite_energy(metadata: dict, path: Path) -> float:
    if "E" not in metadata:
        raise ValueError(f"{path}: metadata has no E")
    try:
        energy = float(metadata["E"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid E in metadata") from exc
    if not math.isfinite(energy):
        raise ValueError(f"{path}: nonfinite E in metadata")
    return energy


def load_inputs(
    paths: list[Path],
    widths: list[int] | None,
) -> tuple[dict, list[dict], dict]:
    """Load and merge point samples, rejecting silent duplicate conflicts."""
    stored_points: dict[tuple[int, float], dict] = {}
    inventory: list[dict] = []
    energies: list[float] = []

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        stored = load_lambda(path)
        raw = load_lambda_samples(path)
        metadata = dict(raw["metadata"])
        lattice = str(metadata.get("lattice", "")).lower()
        if lattice != "bcc":
            raise ValueError(f"{path}: expected lattice='bcc', found {lattice!r}")
        energy = _finite_energy(metadata, path)
        energies.append(energy)

        file_widths = sorted({int(m) for m in stored["M_list"]})
        selected_widths = file_widths if widths is None else [
            m for m in file_widths if m in set(widths)
        ]
        all_x = np.sort(np.asarray(stored["x_values"], dtype=float))
        if all_x.ndim != 1 or len(all_x) == 0 or not np.all(np.isfinite(all_x)):
            raise ValueError(f"{path}: x_values must be a nonempty finite 1-D grid")
        if len(np.unique(all_x)) != len(all_x):
            raise ValueError(f"{path}: duplicate x_values in metadata")
        n_real_by_width: dict[str, int] = {}
        n_points_by_width: dict[str, int] = {}

        sample_rows = {
            (int(m), float(x)): np.asarray(sample, dtype=float)
            for m, x, sample in zip(raw["M"], raw["x"], raw["samples"])
        }
        for M in selected_widths:
            counts = set()
            points = 0
            for x in all_x:
                mean, stderr = stored["lambda"][M][float(x)]
                sample = sample_rows.get((M, float(x)))
                if sample is None or sample.ndim != 1 or len(sample) < 2:
                    raise ValueError(
                        f"{path}: missing or too-short raw samples at M={M}, p={float(x):g}"
                    )
                if not np.all(np.isfinite(sample)):
                    raise ValueError(
                        f"{path}: nonfinite raw samples at M={M}, p={float(x):g}"
                    )
                if not (math.isfinite(mean) and math.isfinite(stderr) and stderr > 0):
                    raise ValueError(
                        f"{path}: invalid Lambda mean/stderr at M={M}, p={float(x):g}"
                    )
                key = (M, float(x))
                if key in stored_points:
                    raise ValueError(
                        f"conflicting duplicate point M={M}, p={float(x):g}: "
                        f"{stored_points[key]['source']} and {path}. "
                        "Pass only one file per (M, p), excluding pilots and diagnostics."
                    )
                stored_points[key] = {
                    "M": M,
                    "p": float(x),
                    "mean": float(mean),
                    "stderr": float(stderr),
                    "samples": sample,
                    "source": str(path),
                    "energy": energy,
                    "L": int(metadata["L"]) if "L" in metadata else None,
                    "n_real": int(len(sample)),
                    "key_mode": str(metadata.get("key_mode", "legacy")),
                    "seed": metadata.get("seed"),
                }
                counts.add(len(sample))
                points += 1
            if counts:
                if len(counts) != 1:
                    raise ValueError(f"{path}: M={M} has ragged realization counts")
                n_real_by_width[str(M)] = counts.pop()
                n_points_by_width[str(M)] = points
        inventory.append(
            {
                "path": str(path),
                "widths_present": file_widths,
                "widths_used": selected_widths,
                "p_grid": all_x.tolist(),
                "points_used": n_points_by_width,
                "n_real_by_width": n_real_by_width,
                "metadata": _metadata_subset(metadata),
            }
        )

    if not stored_points:
        raise ValueError("no matching BCC points were loaded")
    if any(abs(energy - energies[0]) > 1e-8 for energy in energies):
        raise ValueError(
            f"input files have different energies: {sorted(set(energies))}"
        )

    points_by_width: dict[int, dict[float, dict]] = {}
    for (M, x), point in stored_points.items():
        points_by_width.setdefault(M, {})[x] = point

    lengths = sorted(
        {point["L"] for point in stored_points.values() if point["L"] is not None}
    )
    warnings_out: list[str] = []
    if len(lengths) > 1:
        warnings_out.append(f"mixed bar lengths in combined inputs: {lengths}")
    meta_values: dict[str, set[str]] = {}
    for item in inventory:
        meta = item["metadata"]
        for field in ("absent_energy", "qr_interval", "qr_method", "positive_modes"):
            if field in meta:
                meta_values.setdefault(field, set()).add(repr(meta[field]))
    for field, values in meta_values.items():
        if len(values) > 1:
            warnings_out.append(f"mixed {field} in combined inputs: {sorted(values)}")

    info = {
        "energy": energies[0],
        "widths": sorted(points_by_width),
        "lengths": lengths,
        "warnings": warnings_out,
    }
    return points_by_width, inventory, info


def _pair_crossings(
    points_by_width: dict[int, dict[float, dict]],
    m1: int,
    m2: int,
    window: tuple[float, float],
) -> tuple[list[dict], dict]:
    x_common = sorted(
        set(points_by_width[m1]) & set(points_by_width[m2])
    )
    x = [value for value in x_common if window[0] <= value <= window[1]]
    if len(x) < 2:
        return [], {
            "M1": m1,
            "M2": m2,
            "n_shared_points": len(x),
            "n_crossings": 0,
            "status": "insufficient_shared_grid",
        }
    means1 = np.asarray([points_by_width[m1][value]["mean"] for value in x])
    means2 = np.asarray([points_by_width[m2][value]["mean"] for value in x])
    difference = means1 - means2
    tolerance = 1e-12
    rows: list[dict] = []
    for index in range(len(x) - 1):
        left, right = x[index], x[index + 1]
        d1, d2 = float(difference[index]), float(difference[index + 1])
        if d1 == 0.0:
            crossing = left
            bracket = (left, left)
            ia_left = ib_left = left
            ia_right = ib_right = left
            right_index = index
        elif d1 * d2 < 0.0:
            crossing = left - d1 * (right - left) / (d2 - d1)
            bracket = (left, right)
            ia_left, ib_left = left, left
            ia_right, ib_right = right, right
            right_index = index + 1
        else:
            continue
        rows.append(
            {
                "M1": m1,
                "M2": m2,
                "x": float(crossing),
                "bracket": [float(bracket[0]), float(bracket[1])],
                "n_shared_points": len(x),
                "kind": "grid_equality" if d1 == 0.0 else "sign_change",
                "lambda_M1_left": float(means1[index]),
                "lambda_M2_left": float(means2[index]),
                "lambda_M1_right": float(means1[right_index]),
                "lambda_M2_right": float(means2[right_index]),
                "delta_lambda_left": d1,
                "delta_lambda_right": float(difference[right_index]),
                "_left_points": (
                    points_by_width[m1][ia_left],
                    points_by_width[m2][ib_left],
                ),
                "_right_points": (
                    points_by_width[m1][ia_right],
                    points_by_width[m2][ib_right],
                ),
            }
        )
    if (
        len(x)
        and difference[-1] == 0.0
        and not any(
            row["x"] == float(x[-1]) and row["bracket"] == [float(x[-1]), float(x[-1])]
            for row in rows
        )
    ):
        left = x[-1]
        rows.append(
            {
                "M1": m1,
                "M2": m2,
                "x": float(left),
                "bracket": [float(left), float(left)],
                "n_shared_points": len(x),
                "kind": "grid_equality",
                "lambda_M1_left": float(means1[-1]),
                "lambda_M2_left": float(means2[-1]),
                "lambda_M1_right": float(means1[-1]),
                "lambda_M2_right": float(means2[-1]),
                "delta_lambda_left": 0.0,
                "delta_lambda_right": 0.0,
                "_left_points": (
                    points_by_width[m1][left],
                    points_by_width[m2][left],
                ),
                "_right_points": (
                    points_by_width[m1][left],
                    points_by_width[m2][left],
                ),
            }
        )
    status = {
        "M1": m1,
        "M2": m2,
        "n_shared_points": len(x),
        "n_crossings": len(rows),
        "status": "crossing_found" if rows else "no_sign_change_in_window",
    }
    return rows, status


def _bootstrap_crossing(
    row: dict, n_boot: int, rng: np.random.Generator
) -> dict:
    left_m1, left_m2 = row["_left_points"]
    right_m1, right_m2 = row["_right_points"]
    points = (left_m1, left_m2, right_m1, right_m2)
    counts = {len(point["samples"]) for point in points}
    seeds = {point.get("seed") for point in points}
    paired = (
        all(point.get("key_mode", "legacy") == "matched" for point in points)
        and len(counts) == 1
        and len(seeds) == 1
    )
    bootstrap_mode = "paired" if paired else "independent"
    x_left, x_right = row["bracket"]
    if x_left == x_right or n_boot <= 0:
        return {
            "n_requested": n_boot, "n_valid": 0,
            "bootstrap_mode": bootstrap_mode,
            "note": "fixed grid-point crossing",
        }
    values: list[float] = []
    for _ in range(n_boot):
        if paired:
            n_real = next(iter(counts))
            shared_index = rng.integers(0, n_real, size=n_real)
            indices = [shared_index] * 4
        else:
            indices = [
                rng.integers(0, len(point["samples"]), size=len(point["samples"]))
                for point in points
            ]
        d_left = float(
            left_m1["samples"][indices[0]].mean()
            - left_m2["samples"][indices[1]].mean()
        )
        d_right = float(
            right_m1["samples"][indices[2]].mean()
            - right_m2["samples"][indices[3]].mean()
        )
        denominator = d_right - d_left
        if not math.isfinite(denominator) or denominator == 0.0:
            continue
        value = x_left - d_left * (x_right - x_left) / denominator
        if math.isfinite(value):
            values.append(float(value))
    if not values:
        return {
            "n_requested": n_boot, "n_valid": 0,
            "bootstrap_mode": bootstrap_mode,
            "note": "no finite bootstrap crossings",
        }
    array = np.asarray(values)
    return {
        "n_requested": n_boot,
        "n_valid": len(values),
        "bootstrap_mode": bootstrap_mode,
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else None,
        "ci68": np.percentile(array, [16, 84]).tolist(),
        "ci95": np.percentile(array, [2.5, 97.5]).tolist(),
    }


def _crossing_bootstrap_pass(
    points_by_width: dict[int, dict[float, dict]],
    widths: list[int],
    window: tuple[float, float],
    reference: float,
    n_boot: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Find crossings and bootstrap them, keeping private point references out of JSON."""
    crossings: list[dict] = []
    pair_status: list[dict] = []
    rng = np.random.default_rng(seed)
    for m1, m2 in itertools.combinations(widths, 2):
        rows, status = _pair_crossings(points_by_width, m1, m2, window)
        for row in rows:
            left_points = row.pop("_left_points")
            right_points = row.pop("_right_points")
            row["delta_from_reference"] = float(row["x"] - reference)
            if n_boot > 0:
                bootstrap = _bootstrap_crossing(
                    {
                        "bracket": row["bracket"],
                        "_left_points": left_points,
                        "_right_points": right_points,
                    },
                    n_boot,
                    rng,
                )
                row["bootstrap"] = bootstrap
        crossings.extend(rows)
        pair_status.append(status)
    crossings.sort(key=lambda row: (row["M1"], row["M2"], row["x"]))
    return crossings, pair_status


def adjacent_width_drift(crossings: list[dict], widths: list[int]) -> dict:
    selected: list[dict] = []
    for m1, m2 in zip(widths[:-1], widths[1:]):
        candidates = [
            row for row in crossings if row["M1"] == m1 and row["M2"] == m2
        ]
        if not candidates:
            continue
        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            with_slope = [
                row for row in candidates if row["kind"] == "sign_change"
            ]
            pool = with_slope or candidates
            chosen = max(
                pool,
                key=lambda row: abs(
                    (row["delta_lambda_right"] - row["delta_lambda_left"])
                    / max(row["bracket"][1] - row["bracket"][0], 1e-300)
                ),
            )
        selected.append(
            {
                "M1": m1,
                "M2": m2,
                "x": chosen["x"],
                "bracket": chosen["bracket"],
                "n_candidate_crossings": len(candidates),
                "selection_rule": "largest absolute secant slope; reference not used",
                "bootstrap": chosen.get("bootstrap"),
            }
        )
    drifts = []
    for first, second in zip(selected[:-1], selected[1:]):
        drifts.append(
            {
                "from_pair": [first["M1"], first["M2"]],
                "to_pair": [second["M1"], second["M2"]],
                "delta_x": float(second["x"] - first["x"]),
            }
        )
    return {"selected_adjacent_crossings": selected, "drifts": drifts}


def _points_in_window(
    points_by_width: dict[int, dict[float, dict]],
    widths: list[int],
    window: tuple[float, float],
) -> list[dict]:
    rows = []
    for M in widths:
        for x in sorted(points_by_width[M]):
            if window[0] <= x <= window[1]:
                rows.append(points_by_width[M][x])
    return rows


def run_fss_fit(
    points_by_width: dict[int, dict[float, dict]],
    widths: list[int],
    crossings: list[dict],
    order: int,
    *,
    window: tuple[float, float],
    y: float,
    bootstrap: int,
    seed: int,
    nu_guess: float,
    xc_guess: float | None,
) -> dict:
    rows = _points_in_window(points_by_width, widths, window)
    n_params = order + 4
    base = {
        "width_set": widths,
        "poly_order": order,
        "y_irrel": y,
        "n_corrections": 1,
        "n_widths": len(widths),
        "n_data": len(rows),
        "n_params": n_params,
        "window": list(window),
        "status": "skipped",
    }
    if len(widths) < 2:
        return {**base, "reason": "at least two widths are required"}
    if len(rows) <= n_params + 1:
        return {
            **base,
            "reason": f"only {len(rows)} data points for {n_params} parameters",
        }
    pair_set = {tuple(sorted((m1, m2))) for m1, m2 in itertools.combinations(widths, 2)}
    candidate_x = [
        row["x"]
        for row in crossings
        if tuple(sorted((row["M1"], row["M2"]))) in pair_set
    ]
    if xc_guess is not None:
        guess = float(xc_guess)
    elif candidate_x:
        guess = float(np.median(candidate_x))
    else:
        guess = 0.5 * (window[0] + window[1])
    samples = [row["samples"] for row in rows]
    sample_counts = {len(sample) for sample in samples}
    sample_seeds = {row.get("seed") for row in rows}
    paired_bootstrap = (
        all(row.get("key_mode", "legacy") == "matched" for row in rows)
        and len(sample_counts) == 1
        and len(sample_seeds) == 1
    )
    base["bootstrap_mode"] = "paired" if paired_bootstrap else "independent"
    fit_seed = int(seed + order * 17 + sum(widths) * 101)
    caught: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as warning_rows:
            warnings.simplefilter("always")
            result, details = fit_fss_vp(
                [row["M"] for row in rows],
                [row["p"] for row in rows],
                [row["mean"] for row in rows],
                [row["stderr"] for row in rows],
                x_c_guess=guess,
                nu_guess=nu_guess,
                poly_order=order,
                n_boot=bootstrap,
                x_range=window,
                y_irrel=y,
                fit_y_irrel=False,
                n_corrections=1,
                lambda_samples=samples,
                seed=fit_seed,
                multi_start=True,
                paired_bootstrap=paired_bootstrap,
            )
            caught = [str(item.message) for item in warning_rows]
    except Exception as exc:
        return {
            **base,
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
        }
    boot_xc = (
        np.asarray(details.bootstrap_xc)
        if details.bootstrap_xc is not None
        else None
    )
    boot_nu = (
        np.asarray(details.bootstrap_nu)
        if details.bootstrap_nu is not None
        else None
    )
    bootstrap_report = {
        "method": "raw_realization (independent per point)" if bootstrap > 0 else "none",
        "requested": bootstrap,
        "seed": fit_seed,
        "x_c_std": float(np.std(boot_xc, ddof=1)) if boot_xc is not None and len(boot_xc) > 1 else None,
        "nu_std": float(np.std(boot_nu, ddof=1)) if boot_nu is not None and len(boot_nu) > 1 else None,
        "b": float(result.b),
        "b_err": float(result.b_err) if bootstrap > 1 else None,
        "x_c_interval_68": np.percentile(boot_xc, [16, 84]).tolist() if boot_xc is not None and len(boot_xc) > 1 else None,
        "nu_interval_68": np.percentile(boot_nu, [16, 84]).tolist() if boot_nu is not None and len(boot_nu) > 1 else None,
        "x_c_interval_95": np.percentile(boot_xc, [2.5, 97.5]).tolist() if boot_xc is not None and len(boot_xc) > 1 else None,
        "nu_interval_95": np.percentile(boot_nu, [2.5, 97.5]).tolist() if boot_nu is not None and len(boot_nu) > 1 else None,
        "corr_x_c_nu": (
            float(np.corrcoef(boot_xc, boot_nu)[0, 1])
            if boot_xc is not None and boot_nu is not None and len(boot_xc) > 1
            else None
        ),
    }
    low, high = window
    at_boundary = min(result.x_c - low, high - result.x_c) <= 1e-6 * max(high - low, 1e-12)
    caveats = []
    if len(widths) == 2:
        caveats.append(
            "Two-width fit: p_q, nu, and the correction amplitude trade off; "
            "not an asymptotic determination."
        )
    if not result.converged:
        caveats.append("The nonlinear optimizer did not converge.")
    if at_boundary:
        caveats.append("Fitted x_c lies on the selected window boundary.")
    if result.chi2_dof > 5:
        caveats.append("chi2/dof > 5 suggests an inadequate model or fit window.")
    return {
        **base,
        "status": "ok" if result.converged else "not_converged",
        "x_c_guess": guess,
        "x_c": float(result.x_c),
        "nu": float(result.nu),
        "b": float(result.b),
        "b_err": float(result.b_err) if bootstrap > 1 else None,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, action="append", required=True,
        help="BCC dilution HDF5 input; repeat for multiple files/widths",
    )
    parser.add_argument(
        "--widths", type=int, nargs="+", default=None,
        help="widths to include (default: all widths present)",
    )
    parser.add_argument(
        "--window", type=float, nargs=2, action="append", default=None,
        metavar=("P_MIN", "P_MAX"),
        help="inclusive fit/crossing window; repeatable (default: 0.45 0.55)",
    )
    parser.add_argument("--poly-orders", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--y-irrel", type=float, default=2.8)
    parser.add_argument("--nu-guess", type=float, default=1.57)
    parser.add_argument("--xc-guess", type=float, default=None)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--crossing-bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--classical-pc", type=float, default=DEFAULT_CLASSICAL_BCC_PC)
    parser.add_argument(
        "--width-set", action="append", default=None,
        help="explicit comma-separated width set; repeatable; default: cumulative prefixes",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser


def _parse_width_sets(
    explicit: list[str] | None, available: list[int]
) -> list[tuple[int, ...]]:
    if explicit:
        sets = []
        for value in explicit:
            widths = tuple(int(part) for part in value.split(",") if part.strip())
            if len(widths) < 2:
                raise ValueError(f"width set must contain at least two widths: {value!r}")
            missing = sorted(set(widths) - set(available))
            if missing:
                raise ValueError(f"width set {value!r} uses absent widths {missing}")
            sets.append(widths)
        return list(dict.fromkeys(sets))
    sets = []
    if len(available) >= 2:
        sets.append(tuple(available))
    if len(available) >= 3:
        for drop in range(1, len(available) - 1):
            sets.append(tuple(available[:-drop]))
    return list(dict.fromkeys(sets))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bootstrap < 0 or args.crossing_bootstrap < 0:
        parser.error("bootstrap counts must be nonnegative")
    if not math.isfinite(args.y_irrel) or args.y_irrel <= 0:
        parser.error("--y-irrel must be positive")
    windows = (
        [tuple(map(float, item)) for item in args.window]
        if args.window
        else [(0.45, 0.55)]
    )
    for window in windows:
        if len(window) != 2 or not all(math.isfinite(v) for v in window) or window[0] >= window[1]:
            parser.error(f"invalid window {window}")
    orders = list(dict.fromkeys(args.poly_orders))
    if any(order < 0 for order in orders):
        parser.error("polynomial orders must be nonnegative")

    points_by_width, inventory, info = load_inputs(args.input, args.widths)
    full_window = (
        (min(w[0] for w in windows), max(w[1] for w in windows))
        if len(windows) > 1
        else windows[0]
    )
    widths = list(info["widths"])
    if args.widths:
        missing = sorted(set(args.widths) - set(widths))
        if missing:
            raise ValueError(f"requested widths absent from inputs: {missing}")
        widths = sorted(set(args.widths))
    if len(widths) < 2:
        raise ValueError(f"at least two widths are required, found {widths}")

    crossings, pair_status = _crossing_bootstrap_pass(
        points_by_width,
        widths,
        full_window,
        args.classical_pc,
        args.crossing_bootstrap,
        args.seed,
    )
    width_sets = _parse_width_sets(args.width_set, widths)
    fits = []
    for window in windows:
        for width_set in width_sets:
            for order in orders:
                fits.append(
                    run_fss_fit(
                        points_by_width,
                        list(width_set),
                        crossings,
                        order,
                        window=window,
                        y=args.y_irrel,
                        bootstrap=args.bootstrap,
                        seed=args.seed,
                        nu_guess=args.nu_guess,
                        xc_guess=args.xc_guess,
                    )
                )

    report = {
        "title": "BCC dilution combined production analysis",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "energy": info["energy"],
        "inputs": inventory,
        "merge_warnings": info["warnings"],
        "settings": {
            "widths": widths,
            "windows": [list(window) for window in windows],
            "poly_orders": orders,
            "y_irrel": args.y_irrel,
            "n_corrections": 1,
            "fit_y_irrel": False,
            "nu_guess": args.nu_guess,
            "xc_guess": args.xc_guess,
            "bootstrap": args.bootstrap,
            "crossing_bootstrap": args.crossing_bootstrap,
            "seed": args.seed,
            "classical_bcc_pc": args.classical_pc,
        },
        "crossing_window": list(full_window),
        "crossings": crossings,
        "crossing_pair_status": pair_status,
        "adjacent_width_drift": adjacent_width_drift(crossings, widths),
        "fits": fits,
        "caveats": [
            "Merged inputs must come from the same energy; duplicates at the same (M, p) are rejected.",
            "Crossings are linear interpolations of raw-realization mean Lambda_M curves on the common grid.",
            "Raw-realization crossing and FSS bootstrap intervals are conditional on the fixed window and ansatz; they do not include regulator, length, QR, or model systematics.",
            "Fitted p_q values over finite widths/windows are finite-size constraints, not an asymptotic threshold by themselves.",
        ],
    }

    print("BCC dilution combined analysis")
    print(f"Energy: E={info['energy']:g}; widths={widths}")
    for item in inventory:
        meta = item["metadata"]
        print(
            f"  {item['path']}  widths={item['widths_used']} "
            f"L={meta.get('L')} N={meta.get('n_real')} "
            f"qr_interval={meta.get('qr_interval')} "
            f"Vabs={meta.get('absent_energy')} "
            f"positive_modes={meta.get('positive_modes')}"
        )
    for message in info["warnings"]:
        print(f"  WARNING: {message}")

    print("\nPairwise crossings:")
    for row in crossings:
        boot = row.get("bootstrap")
        extra = ""
        if boot and boot.get("ci95"):
            extra = f"  boot95=[{boot['ci95'][0]:.6f}, {boot['ci95'][1]:.6f}]"
        print(
            f"  M{row['M1']}-M{row['M2']}: p={row['x']:.6f} "
            f"bracket=[{row['bracket'][0]:.4f}, {row['bracket'][1]:.4f}]"
            f"{extra}"
        )
    if not crossings:
        print("  none in window")
    drift = adjacent_width_drift(crossings, widths)
    print("\nAdjacent-width crossings:")
    for row in drift["selected_adjacent_crossings"]:
        print(
            f"  M{row['M1']}-M{row['M2']}: p={row['x']:.6f} "
            f"({row['n_candidate_crossings']} candidate(s))"
        )
    for row in drift["drifts"]:
        print(
            f"  drift M{row['from_pair'][0]}-M{row['from_pair'][1]} -> "
            f"M{row['to_pair'][0]}-M{row['to_pair'][1]}: "
            f"delta_p={row['delta_x']:+.6f}"
        )

    print(
        f"\nVariable-projection FSS (fixed y={args.y_irrel}, one M^-y correction):"
    )
    print("  width set       window        order   p_c        boot std    nu      chi2/dof  status")
    for row in fits:
        if row["status"] != "skipped" and "x_c" in row:
            boot = row["bootstrap"]
            std = boot.get("x_c_std")
            std_text = f"{std:.6f}" if std is not None else "   --   "
            print(
                f"  {str(row['width_set']):<15s} "
                f"[{row['window'][0]:.2f},{row['window'][1]:.2f}]  "
                f"{row['poly_order']:>3d}   {row['x_c']:.6f}  {std_text:>10s}  "
                f"{row['nu']:.4f}  {row['chi2_dof']:7.3f}  {row['status']}"
            )
        else:
            print(
                f"  {str(row['width_set']):<15s} "
                f"[{row['window'][0]:.2f},{row['window'][1]:.2f}]  "
                f"{row['poly_order']:>3d}   {row['status']}: {row.get('reason', '')}"
            )
        for message in row.get("caveats", []):
            print(f"      note: {message}")
        for message in row.get("warnings", []):
            print(f"      warning: {message}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(jsonable(report), indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
