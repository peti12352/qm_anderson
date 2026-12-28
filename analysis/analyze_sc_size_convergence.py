#!/usr/bin/env python3
"""Offline size-convergence analysis for SC dilution at E=3.1.

The script combines the archived ``data/sc_dilution_E3p1.h5`` file with any
optional ``sc_dilution_E3p1_M*.h5`` pilot files (for example M14 and M16).  It
uses the raw-realization loader in :mod:`src.io_utils` and the
variable-projection fitter in :mod:`src.fss_vp`; it never imports or runs the
transfer-matrix solver.

Precision analysis is restricted to M >= 8.  In particular, M=4 and M=6 are
excluded because the vacant-site regulator is not converged for those widths.
All fitted values are finite-size constraints.  They are not asymptotic
threshold determinations, especially when the archived L=10000 data are
combined with shorter-pilot or different-length data.

Examples
--------
    python analysis/analyze_sc_size_convergence.py --bootstrap 50
    python analysis/analyze_sc_size_convergence.py \
        --input data/sc_dilution_E3p1_M14_pilot.h5 \
        --input data/sc_dilution_E3p1_M16.h5 \
        --bootstrap 200 --output results/sc_size_convergence.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import re
import sys
import types
import warnings
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _import_io_utils():
    """Import the project's HDF5 helpers without requiring a GPU runtime.

    ``src.io_utils`` imports ``jax.numpy`` but does not use it.  Some offline
    analysis environments intentionally have NumPy/SciPy/h5py without JAX, so
    provide a NumPy-backed module only for that unused import.  In the normal
    project environment the real JAX import is used unchanged.
    """
    try:
        from src import io_utils
        return io_utils, False
    except ModuleNotFoundError as exc:
        if exc.name != "jax":
            raise
        jax_stub = types.ModuleType("jax")
        jax_stub.__path__ = []  # type: ignore[attr-defined]
        jax_stub.numpy = np  # type: ignore[attr-defined]
        sys.modules["jax"] = jax_stub
        sys.modules["jax.numpy"] = np
        from src import io_utils
        return io_utils, True


io_utils, JAX_IMPORT_SHIM_USED = _import_io_utils()

from src.fss_vp import fit_fss_vp  # noqa: E402


DEFAULT_WINDOWS: tuple[tuple[float, float], ...] = (
    (0.46, 0.54),  # broad context around the crossing region
    (0.48, 0.54),  # full interval requested for the size-convergence study
    (0.48, 0.52),  # narrower, lower-side window
    (0.49, 0.53),  # narrower, centrally placed window
    (0.50, 0.54),  # narrower, upper-side window
)
DEFAULT_REFERENCE_P_Q = 0.50628
MIN_PRECISION_WIDTH = 8


@dataclass
class WidthSeries:
    """Raw Lambda_M samples for one width, possibly merged across files."""

    M: int
    x: list[float]
    samples: list[np.ndarray]
    sources: list[str]
    lengths: list[int]
    realization_counts: list[int]

    def sort(self) -> None:
        order = np.argsort(np.asarray(self.x, dtype=float))
        self.x = [self.x[i] for i in order]
        self.samples = [self.samples[i] for i in order]
        self.sources = [self.sources[i] for i in order]
        self.lengths = [self.lengths[i] for i in order]
        self.realization_counts = [self.realization_counts[i] for i in order]


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(val) for val in value]
    return value


def _parse_int_list(text: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return values


def _width_from_filename(path: Path) -> int | None:
    match = re.search(r"_M(\d+)(?:_pilot)?\.h5$", path.name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


_AUTO_INPUT_RE = re.compile(r"^sc_dilution_E3p1_M\d+(?:_pilot)?\.h5$", re.IGNORECASE)


def _discover_inputs(
    data_dir: Path,
    explicit: Iterable[Path],
    excluded: Iterable[Path] = (),
) -> list[Path]:
    main = data_dir / "sc_dilution_E3p1.h5"
    expected_optional = [
        data_dir / "sc_dilution_E3p1_M14_pilot.h5",
        data_dir / "sc_dilution_E3p1_M16.h5",
    ]
    # Auto-discover only the archived file and M*_pilot/M*.h5 pilot files.
    # Production files (e.g. *_production.h5) and diagnostics such as
    # *_fullqr_check.h5 must be passed explicitly so they never silently
    # conflict with a pilot at the same (M,p).
    discovered = sorted(
        (
            path
            for path in data_dir.glob("sc_dilution_E3p1_M*.h5")
            if _AUTO_INPUT_RE.match(path.name)
        ),
        key=lambda path: (_width_from_filename(path) or 10**9, path.name),
    )
    excluded_resolved = {path.resolve() for path in excluded}
    paths: list[Path] = []
    seen: set[Path] = set()
    for path in [main, *expected_optional, *discovered, *explicit]:
        resolved = path.resolve()
        if resolved in excluded_resolved or resolved in seen:
            continue
        seen.add(resolved)
        paths.append(path)
    return paths


def _validate_metadata(path: Path, metadata: dict) -> None:
    lattice_value = metadata.get("lattice", "")
    if isinstance(lattice_value, bytes):
        lattice_value = lattice_value.decode("utf-8", errors="replace")
    lattice = str(lattice_value).lower()
    if lattice and lattice != "sc":
        raise ValueError(f"{path}: expected lattice='sc', found {lattice!r}")
    if "E" in metadata:
        energy = float(metadata["E"])
        if not np.isclose(energy, 3.1, rtol=0.0, atol=1e-8):
            raise ValueError(f"{path}: expected E=3.1, found E={energy}")
    if "L" in metadata and int(metadata["L"]) <= 0:
        raise ValueError(f"{path}: L must be positive")


def _merge_series(
    series: dict[int, WidthSeries],
    path: Path,
    M: int,
    x: float,
    samples: np.ndarray,
    metadata: dict,
    warnings_out: list[str],
) -> None:
    samples = np.asarray(samples, dtype=float)
    if not np.isfinite(x) or not 0.0 <= x <= 1.0:
        raise ValueError(f"{path}: M={M}: dilution probability must be finite and in [0,1], found {x}")
    if samples.ndim != 1 or len(samples) < 2:
        raise ValueError(f"{path}: M={M}, p={x}: expected at least two realizations")
    if not np.all(np.isfinite(samples)) or np.any(samples <= 0):
        raise ValueError(f"{path}: M={M}, p={x}: Lambda_M samples must be finite and positive")

    source = str(path)
    length = int(metadata.get("L", -1))
    if M not in series:
        series[M] = WidthSeries(M, [], [], [], [], [])

    entry = series[M]
    duplicate = None
    for index, old_x in enumerate(entry.x):
        if np.isclose(old_x, x, rtol=0.0, atol=1e-12):
            duplicate = index
            break
    if duplicate is not None:
        if np.array_equal(entry.samples[duplicate], samples):
            return
        warnings_out.append(
            f"M={M}, p={x:.12g} occurs in both {entry.sources[duplicate]} and {source}; "
            "kept the earlier input's samples"
        )
        return

    entry.x.append(float(x))
    entry.samples.append(samples)
    entry.sources.append(source)
    entry.lengths.append(length)
    entry.realization_counts.append(len(samples))


def load_width_series(paths: list[Path], min_width: int) -> tuple[dict[int, WidthSeries], dict, list[str]]:
    """Load selected widths through src.io_utils and merge by (M, p)."""
    series: dict[int, WidthSeries] = {}
    input_rows: list[dict] = []
    merge_warnings: list[str] = []
    excluded_widths: set[int] = set()

    for path in paths:
        if not path.exists():
            if path.name == "sc_dilution_E3p1.h5":
                raise FileNotFoundError(f"required archived input is absent: {path}")
            input_rows.append({"path": str(path), "exists": False, "role": "optional"})
            continue

        # load_lambda is used for metadata and the width inventory; raw gammas
        # are then loaded only for precision widths through load_lambda_samples.
        summary = io_utils.load_lambda(path)
        metadata = dict(summary["metadata"])
        _validate_metadata(path, metadata)
        all_widths = sorted(int(m) for m in summary["M_list"])
        selected_widths = [m for m in all_widths if m >= min_width]
        excluded_widths.update(m for m in all_widths if m < min_width)
        if not selected_widths:
            merge_warnings.append(f"{path}: no widths M>={min_width}; file contributes no precision data")
            input_rows.append(
                {
                    "path": str(path),
                    "exists": True,
                    "role": "archived" if path.name == "sc_dilution_E3p1.h5" else "optional",
                    "widths_present": all_widths,
                    "widths_loaded": [],
                    "metadata": _jsonable(metadata),
                }
            )
            continue

        raw = io_utils.load_lambda_samples(path, selected_widths)
        loaded_before = set(series)
        for M_raw, x_raw, samples in zip(raw["M"], raw["x"], raw["samples"]):
            M = int(M_raw)
            if M < min_width:
                continue
            _merge_series(
                series, path, M, float(x_raw), np.asarray(samples), metadata, merge_warnings
            )
        for entry in series.values():
            entry.sort()

        input_rows.append(
            {
                "path": str(path),
                "exists": True,
                "role": "archived" if path.name == "sc_dilution_E3p1.h5" else "optional",
                "widths_present": all_widths,
                "widths_loaded": selected_widths,
                "new_widths_loaded": sorted(set(series) - loaded_before),
                "metadata": _jsonable(metadata),
            }
        )

    if not series:
        raise RuntimeError(f"No usable precision widths M>={min_width} were found")

    inventory = {
        "inputs": input_rows,
        "widths_loaded": sorted(series),
        "excluded_widths_present": sorted(excluded_widths),
        "exclusion_reason": (
            "M=4 and M=6 are excluded from precision crossings and FSS because the "
            "vacancy regulator is not converged at those widths."
        ),
        "duplicate_policy": (
            "Inputs are considered in archived-then-optional order. Identical duplicate "
            "(M,p) rows are ignored; conflicting duplicates keep the earlier input and "
            "produce a warning. Unique p points for an existing width are merged."
        ),
        "merge_warnings": merge_warnings,
        "jax_import_shim_used": JAX_IMPORT_SHIM_USED,
    }
    return series, inventory, merge_warnings


def _aligned_grid(a: WidthSeries, b: WidthSeries) -> tuple[np.ndarray, list[int], list[int]]:
    """Return common p values and row indices using a tight absolute tolerance."""
    common: list[float] = []
    ia: list[int] = []
    ib: list[int] = []
    for index_a, xa in enumerate(a.x):
        matches = [j for j, xb in enumerate(b.x) if np.isclose(xa, xb, rtol=0.0, atol=1e-12)]
        if matches:
            index_b = matches[0]
            common.append(float(0.5 * (xa + b.x[index_b])))
            ia.append(index_a)
            ib.append(index_b)
    order = np.argsort(np.asarray(common, dtype=float))
    return (
        np.asarray(common, dtype=float)[order],
        [ia[i] for i in order],
        [ib[i] for i in order],
    )


def _bootstrap_crossing(
    a: WidthSeries,
    b: WidthSeries,
    ia_left: int,
    ib_left: int,
    ia_right: int,
    ib_right: int,
    x_left: float,
    x_right: float,
    n_boot: int,
    rng: np.random.Generator,
) -> dict:
    if x_left == x_right or n_boot <= 0:
        return {"n_requested": n_boot, "n_valid": 0, "note": "fixed grid-point crossing"}
    values: list[float] = []
    for _ in range(n_boot):
        idx_a_left = rng.integers(0, len(a.samples[ia_left]), size=len(a.samples[ia_left]))
        idx_b_left = rng.integers(0, len(b.samples[ib_left]), size=len(b.samples[ib_left]))
        idx_a_right = rng.integers(0, len(a.samples[ia_right]), size=len(a.samples[ia_right]))
        idx_b_right = rng.integers(0, len(b.samples[ib_right]), size=len(b.samples[ib_right]))
        d_left = float(a.samples[ia_left][idx_a_left].mean() - b.samples[ib_left][idx_b_left].mean())
        d_right = float(a.samples[ia_right][idx_a_right].mean() - b.samples[ib_right][idx_b_right].mean())
        denominator = d_right - d_left
        if not np.isfinite(denominator) or denominator == 0:
            continue
        value = x_left - d_left * (x_right - x_left) / denominator
        if np.isfinite(value):
            values.append(float(value))
    if not values:
        return {"n_requested": n_boot, "n_valid": 0, "note": "no finite bootstrap crossings"}
    array = np.asarray(values)
    return {
        "n_requested": n_boot,
        "n_valid": len(values),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else None,
        "ci68": np.percentile(array, [16, 84]).tolist(),
        "ci95": np.percentile(array, [2.5, 97.5]).tolist(),
    }


def find_pairwise_crossings(
    series: dict[int, WidthSeries],
    widths: list[int],
    window: tuple[float, float],
    reference: float,
    n_boot: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Find all raw mean-curve crossings for every pair of precision widths."""
    crossings: list[dict] = []
    pair_status: list[dict] = []
    rng = np.random.default_rng(seed)
    tolerance = 1e-12

    for m1, m2 in itertools.combinations(widths, 2):
        a, b = series[m1], series[m2]
        x, ia, ib = _aligned_grid(a, b)
        if len(x) < 2:
            pair_status.append(
                {"M1": m1, "M2": m2, "n_shared_points": len(x), "status": "insufficient_shared_grid"}
            )
            continue
        mean_a = np.asarray([a.samples[i].mean() for i in ia])
        mean_b = np.asarray([b.samples[i].mean() for i in ib])
        difference = mean_a - mean_b
        found_for_pair = 0

        for index in range(len(x) - 1):
            x_left, x_right = float(x[index]), float(x[index + 1])
            if x_left < window[0] - tolerance or x_right > window[1] + tolerance:
                continue
            d_left, d_right = float(difference[index]), float(difference[index + 1])
            if d_left == 0.0:
                crossing = x_left
                bracket = (x_left, x_left)
                ia_left, ib_left = ia[index], ib[index]
                ia_right, ib_right = ia_left, ib_left
                right_index = index
            elif d_left * d_right < 0.0:
                crossing = x_left - d_left * (x_right - x_left) / (d_right - d_left)
                bracket = (x_left, x_right)
                ia_left, ib_left = ia[index], ib[index]
                ia_right, ib_right = ia[index + 1], ib[index + 1]
                right_index = index + 1
            else:
                continue
            found_for_pair += 1
            row = {
                "M1": m1,
                "M2": m2,
                "x": float(crossing),
                "bracket": [float(bracket[0]), float(bracket[1])],
                "delta_from_reference": float(crossing - reference),
                "n_shared_points": len(x),
                "lambda_M1_left": float(mean_a[index]),
                "lambda_M2_left": float(mean_b[index]),
                "lambda_M1_right": float(mean_a[right_index]),
                "lambda_M2_right": float(mean_b[right_index]),
                "delta_lambda_left": d_left,
                "delta_lambda_right": float(difference[right_index]),
                "L_M1": a.lengths[ia_left],
                "L_M2": b.lengths[ib_left],
                "source_M1": a.sources[ia_left],
                "source_M2": b.sources[ib_left],
            }
            if n_boot > 0:
                row["bootstrap"] = _bootstrap_crossing(
                    a,
                    b,
                    ia_left,
                    ib_left,
                    ia_right,
                    ib_right,
                    float(bracket[0]),
                    float(bracket[1]),
                    n_boot,
                    rng,
                )
            crossings.append(row)

        if len(x) and difference[-1] == 0.0 and window[0] - tolerance <= x[-1] <= window[1] + tolerance:
            # Avoid duplicating a zero already recorded as the left endpoint.
            if not any(c["M1"] == m1 and c["M2"] == m2 and c["x"] == float(x[-1]) for c in crossings):
                index = len(x) - 1
                found_for_pair += 1
                row = {
                    "M1": m1,
                    "M2": m2,
                    "x": float(x[index]),
                    "bracket": [float(x[index]), float(x[index])],
                    "delta_from_reference": float(x[index] - reference),
                    "n_shared_points": len(x),
                    "lambda_M1_left": float(mean_a[index]),
                    "lambda_M2_left": float(mean_b[index]),
                    "lambda_M1_right": float(mean_a[index]),
                    "lambda_M2_right": float(mean_b[index]),
                    "delta_lambda_left": 0.0,
                    "delta_lambda_right": 0.0,
                    "L_M1": a.lengths[ia[index]],
                    "L_M2": b.lengths[ib[index]],
                    "source_M1": a.sources[ia[index]],
                    "source_M2": b.sources[ib[index]],
                }
                if n_boot > 0:
                    row["bootstrap"] = _bootstrap_crossing(
                        a,
                        b,
                        ia[index],
                        ib[index],
                        ia[index],
                        ib[index],
                        float(x[index]),
                        float(x[index]),
                        n_boot,
                        rng,
                    )
                crossings.append(row)

        pair_status.append(
            {
                "M1": m1,
                "M2": m2,
                "n_shared_points": len(x),
                "n_crossings": found_for_pair,
                "status": "crossing_found" if found_for_pair else "no_sign_change_in_window",
            }
        )

    crossings.sort(key=lambda row: (row["M1"], row["M2"], row["x"]))
    return crossings, pair_status


def adjacent_width_drift(crossings: list[dict], widths: list[int]) -> dict:
    """Select one crossing per adjacent-width pair and difference neighbours.

    If a pair has multiple sign changes, select the most sharply resolved
    bracket (largest absolute secant slope), not the crossing nearest the
    literature value.  This avoids choosing a branch by desired agreement.
    """
    selected: list[dict] = []
    for m1, m2 in zip(widths[:-1], widths[1:]):
        candidates = [row for row in crossings if row["M1"] == m1 and row["M2"] == m2]
        if not candidates:
            continue

        def resolution(row: dict) -> float:
            width = row["bracket"][1] - row["bracket"][0]
            if width <= 0:
                return 0.0
            return abs(row["delta_lambda_right"] - row["delta_lambda_left"]) / width

        chosen = max(candidates, key=resolution)
        selected.append(
            {
                "M1": m1,
                "M2": m2,
                "x": chosen["x"],
                "bracket": chosen["bracket"],
                "delta_from_reference": chosen["delta_from_reference"],
                "n_candidate_crossings": len(candidates),
                "selection_rule": "largest absolute secant slope; literature value not used for branch selection",
            }
        )

    drifts: list[dict] = []
    for previous, current in zip(selected[:-1], selected[1:]):
        if previous["M2"] != current["M1"]:
            continue
        delta_x = float(current["x"] - previous["x"])
        previous_meff = 2 * previous["M1"] * previous["M2"] / (previous["M1"] + previous["M2"])
        current_meff = 2 * current["M1"] * current["M2"] / (current["M1"] + current["M2"])
        drifts.append(
            {
                "from_pair": [previous["M1"], previous["M2"]],
                "to_pair": [current["M1"], current["M2"]],
                "from_x": previous["x"],
                "to_x": current["x"],
                "delta_x": delta_x,
                "delta_M_eff": float(current_meff - previous_meff),
                "slope_per_M": float(delta_x / (current_meff - previous_meff)),
            }
        )
    return {"selected_adjacent_crossings": selected, "drifts": drifts}


def _width_set_name(widths: tuple[int, ...]) -> str:
    return "M" + "_".join(str(width) for width in widths)


def choose_width_sets(widths: list[int], requested: list[str] | None) -> list[tuple[str, tuple[int, ...]]]:
    available = tuple(widths)
    candidates: list[tuple[str, tuple[int, ...]]] = [("all_available", available)]
    baseline = tuple(width for width in (8, 10, 12) if width in available)
    if len(baseline) == 3 and baseline != available:
        candidates.append(("archived_M8_10_12", baseline))
    if requested:
        candidates = []
        for text in requested:
            selected = tuple(_parse_int_list(text))
            candidates.append((_width_set_name(selected), selected))

    unique: list[tuple[str, tuple[int, ...]]] = []
    seen: set[tuple[int, ...]] = set()
    for name, selected in candidates:
        if selected in seen:
            continue
        seen.add(selected)
        unique.append((name, selected))
    return unique


def _fit_arrays(
    series: dict[int, WidthSeries], widths: tuple[int, ...], window: tuple[float, float]
) -> dict:
    M_rows: list[int] = []
    x_rows: list[float] = []
    mean_rows: list[float] = []
    error_rows: list[float] = []
    sample_rows: list[np.ndarray] = []
    counts: dict[str, int] = {}
    realization_counts: dict[str, list[int]] = {}
    tolerance = 1e-12
    for M in widths:
        if M not in series:
            raise ValueError(f"requested width M={M} is absent from the inputs")
        count = 0
        widths_realizations: set[int] = set()
        for x, samples in zip(series[M].x, series[M].samples):
            if x < window[0] - tolerance or x > window[1] + tolerance:
                continue
            mean = float(np.mean(samples))
            error = float(np.std(samples, ddof=1) / np.sqrt(len(samples)))
            if not np.isfinite(error) or error <= 0:
                raise ValueError(f"M={M}, p={x}: invalid standard error {error}")
            M_rows.append(M)
            x_rows.append(float(x))
            mean_rows.append(mean)
            error_rows.append(error)
            sample_rows.append(samples)
            widths_realizations.add(len(samples))
            count += 1
        counts[str(M)] = count
        realization_counts[str(M)] = sorted(widths_realizations)
    return {
        "M": np.asarray(M_rows, dtype=int),
        "x": np.asarray(x_rows, dtype=float),
        "mean": np.asarray(mean_rows, dtype=float),
        "error": np.asarray(error_rows, dtype=float),
        "samples": sample_rows,
        "counts": counts,
        "realization_counts": realization_counts,
    }


def _bootstrap_summary(values: np.ndarray | None, bounds: tuple[float, float] | None = None) -> dict | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {"n_valid": 0}
    summary = {
        "n_valid": len(array),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else None,
        "ci68": np.percentile(array, [16, 84]).tolist() if len(array) > 1 else None,
        "ci95": np.percentile(array, [2.5, 97.5]).tolist() if len(array) > 1 else None,
    }
    if bounds is not None:
        near_bound = (array <= bounds[0] + 1e-7) | (array >= bounds[1] - 1e-7)
        summary["fraction_near_xc_bound"] = float(np.mean(near_bound))
    return summary


def run_fss_fits(
    series: dict[int, WidthSeries],
    width_sets: list[tuple[str, tuple[int, ...]]],
    windows: list[tuple[float, float]],
    orders: list[int],
    reference: float,
    y_irrel: float,
    n_boot: int,
    seed: int,
    xc_guess: float,
    nu_guess: float,
) -> tuple[list[dict], list[dict]]:
    fits: list[dict] = []
    skipped: list[dict] = []
    fit_index = 0

    for set_name, widths in width_sets:
        missing = [M for M in widths if M not in series]
        if missing:
            skipped.append({"width_set": set_name, "widths": list(widths), "reason": f"missing widths {missing}"})
            continue
        if len(widths) < 3:
            skipped.append(
                {
                    "width_set": set_name,
                    "widths": list(widths),
                    "reason": "at least three precision widths are required for this pilot FSS analysis",
                }
            )
            continue

        for window in windows:
            try:
                arrays = _fit_arrays(series, widths, window)
            except ValueError as exc:
                skipped.append(
                    {"width_set": set_name, "widths": list(widths), "window": list(window), "reason": str(exc)}
                )
                continue
            n_data = len(arrays["x"])
            for order in orders:
                fit_index += 1
                n_params = 2 + (order + 1) + 1  # x_c, nu, polynomial, one M^-y correction
                if n_data <= n_params + 1:
                    skipped.append(
                        {
                            "width_set": set_name,
                            "widths": list(widths),
                            "window": list(window),
                            "poly_order": order,
                            "reason": f"only {n_data} data points for {n_params} fitted parameters",
                        }
                    )
                    continue

                kwargs = dict(
                    M_list=arrays["M"],
                    x_list=arrays["x"],
                    lam_list=arrays["mean"],
                    err_list=arrays["error"],
                    x_c_guess=xc_guess,
                    nu_guess=nu_guess,
                    poly_order=order,
                    x_range=window,
                    y_irrel=y_irrel,
                    fit_y_irrel=False,
                    n_corrections=1,
                    lambda_samples=arrays["samples"],
                    seed=seed + fit_index,
                    multi_start=True,
                )
                bootstrap_error = None
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        result, details = fit_fss_vp(n_boot=n_boot, **kwargs)
                except Exception as exc:
                    if n_boot <= 0:
                        skipped.append(
                            {
                                "width_set": set_name,
                                "widths": list(widths),
                                "window": list(window),
                                "poly_order": order,
                                "reason": f"central VP fit failed: {exc}",
                            }
                        )
                        continue
                    bootstrap_error = f"{type(exc).__name__}: {exc}"
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            result, details = fit_fss_vp(n_boot=0, **kwargs)
                    except Exception as central_exc:
                        skipped.append(
                            {
                                "width_set": set_name,
                                "widths": list(widths),
                                "window": list(window),
                                "poly_order": order,
                                "reason": f"central VP fit failed: {central_exc}",
                            }
                        )
                        continue

                xc_boot = _bootstrap_summary(details.bootstrap_xc, window) if n_boot > 0 else None
                nu_boot = _bootstrap_summary(details.bootstrap_nu) if n_boot > 0 else None
                delta_xc = float(result.x_c - reference)
                xc_std = xc_boot.get("std") if xc_boot else None
                ci95 = xc_boot.get("ci95") if xc_boot else None
                comparison = {
                    "name": "Ujfalusi-Varga PRB 90, 174203 (2014), Table II",
                    "p_q": reference,
                    "delta_x_c": delta_xc,
                    "delta_over_bootstrap_std": (
                        float(delta_xc / xc_std) if xc_std is not None and xc_std > 0 else None
                    ),
                    "bootstrap_ci95": ci95,
                    "bootstrap_ci95_contains_reference": (
                        bool(ci95[0] <= reference <= ci95[1]) if ci95 is not None else None
                    ),
                }
                length_values = sorted(
                    {
                        series[M].lengths[i]
                        for M in widths
                        for i, x in enumerate(series[M].x)
                        if window[0] - 1e-12 <= x <= window[1] + 1e-12
                    }
                )
                fit_warnings = [str(item.message) for item in caught]
                if bootstrap_error:
                    fit_warnings.append(f"raw-realization bootstrap failed; central fit retained: {bootstrap_error}")
                fits.append(
                    {
                        "width_set": set_name,
                        "widths": list(widths),
                        "window": list(window),
                        "poly_order": order,
                        "y_irrel": y_irrel,
                        "y_fitted": False,
                        "n_data": n_data,
                        "n_data_by_width": arrays["counts"],
                        "n_realizations_by_width": arrays["realization_counts"],
                        "n_params": n_params,
                        "dof": int(result.dof),
                        "chi2": float(details.chi2),
                        "chi2_dof": float(result.chi2_dof),
                        "converged": bool(result.converged),
                        "x_c": float(result.x_c),
                        "nu": float(result.nu),
                        "b": float(result.b),
                        "b_err": float(result.b_err),
                        "polynomial_coefficients": np.asarray(result.coeffs).tolist(),
                        "bootstrap": {
                            "n_requested": n_boot,
                            "method": (
                                "independent nonparametric resampling of raw Lambda_M realizations "
                                "at each (M,p); central standard errors kept as weights"
                            ),
                            "x_c": xc_boot,
                            "nu": nu_boot,
                            "b_std": float(result.b_err) if n_boot > 1 and bootstrap_error is None else None,
                            "error": bootstrap_error,
                        },
                        "reference_comparison": comparison,
                        "lengths_in_fit": length_values,
                        "mixed_lengths": len(length_values) > 1,
                        "warnings": fit_warnings,
                        "scope": "finite_size_pilot_constraint",
                        "asymptotic_claim": False,
                    }
                )
    return fits, skipped


def _fit_group_summary(rows: list[dict]) -> dict:
    if not rows:
        return {}
    xc = np.asarray([row["x_c"] for row in rows])
    delta = np.asarray([row["reference_comparison"]["delta_x_c"] for row in rows])
    contains = [
        row["reference_comparison"]["bootstrap_ci95_contains_reference"] for row in rows
    ]
    return {
        "n_fits": len(rows),
        "x_c_min": float(xc.min()),
        "x_c_max": float(xc.max()),
        "x_c_median": float(np.median(xc)),
        "delta_from_reference_min": float(delta.min()),
        "delta_from_reference_max": float(delta.max()),
        "n_bootstrap_ci95_contains_reference": sum(value is True for value in contains),
        "n_bootstrap_ci95_excludes_reference": sum(value is False for value in contains),
        "all_central_fits_converged": all(row["converged"] for row in rows),
        "max_chi2_dof": max(row["chi2_dof"] for row in rows),
    }


def summarize_fits(fits: list[dict]) -> dict:
    by_width_set: dict[str, list[dict]] = {}
    for row in fits:
        by_width_set.setdefault(row["width_set"], []).append(row)
    return {name: _fit_group_summary(rows) for name, rows in by_width_set.items()}


def largest_width_stability(fits: list[dict]) -> list[dict]:
    """Compare archived-only and all-available fits at matched window/order."""
    baseline = {
        (tuple(row["window"]), row["poly_order"]): row
        for row in fits
        if row["width_set"] == "archived_M8_10_12"
    }
    all_available = {
        (tuple(row["window"]), row["poly_order"]): row
        for row in fits
        if row["width_set"] == "all_available"
    }
    rows: list[dict] = []
    for key in sorted(set(baseline) & set(all_available)):
        old = baseline[key]
        new = all_available[key]
        delta = float(new["x_c"] - old["x_c"])
        rows.append(
            {
                "window": list(key[0]),
                "poly_order": key[1],
                "archived_widths": old["widths"],
                "all_available_widths": new["widths"],
                "archived_x_c": old["x_c"],
                "all_available_x_c": new["x_c"],
                "delta_x_c": delta,
                "abs_delta_x_c": abs(delta),
                "abs_delta_x_c_lt_0p005": bool(abs(delta) < 0.005),
                "archived_bootstrap_ci95": old["reference_comparison"]["bootstrap_ci95"],
                "all_available_bootstrap_ci95": new["reference_comparison"]["bootstrap_ci95"],
                "mixed_lengths_in_all_available_fit": new["mixed_lengths"],
            }
        )
    return rows


def build_readiness(series: dict[int, WidthSeries], fits: list[dict], inventory: dict) -> dict:
    widths = sorted(series)
    larger = [width for width in widths if width > 12]
    archived_complete = all(width in series for width in (8, 10, 12))
    converged = sum(row["converged"] for row in fits)
    if archived_complete and converged:
        status = "ready_archived_smoke_test_passed"
        message = (
            "Archived M=8,10,12 analysis completed. M14/M16 or other larger-width inputs "
            "are absent or incomplete, so larger-width size convergence remains pending."
        )
    elif converged:
        status = "ready_with_available_larger_width_data"
        message = "Available precision widths were analysed; interpret all outputs as finite-size constraints."
    else:
        status = "not_ready_no_converged_fit"
        message = "No VP fit converged; inspect the input inventory and skipped-fit records."
    if larger:
        message = (
            "Larger-width data were loaded and combined with the archived widths. "
            "Check crossing drift, matched-window fit shifts, mixed lengths, and bootstrap "
            "intervals before making any asymptotic statement."
        )
    return {
        "status": status,
        "message": message,
        "archived_M8_10_12_complete": archived_complete,
        "larger_widths_loaded": larger,
        "missing_M14": 14 not in series,
        "missing_M16": 16 not in series,
        "n_converged_fits": converged,
        "n_total_fits": len(fits),
        "jax_import_shim_used": inventory["jax_import_shim_used"],
    }


def _print_report(report: dict) -> None:
    reference = report["reference"]["p_q"]
    print("SC dilution size-convergence analysis (E=3.1)")
    print(f"Literature reference: Ujfalusi-Varga p_q = {reference:.8f}")
    if report["input_inventory"]["jax_import_shim_used"]:
        print("Note: JAX is absent; used a NumPy shim for src.io_utils' unused jax.numpy import.")
    print("\nInputs:")
    for row in report["input_inventory"]["inputs"]:
        if row["exists"]:
            metadata = row.get("metadata", {})
            print(
                f"  {row['path']}  widths={row.get('widths_loaded', [])} "
                f"L={metadata.get('L', '?')} n_real={metadata.get('n_real', '?')}"
            )
        else:
            print(f"  {row['path']}  [absent optional input]")
    print(
        "  Precision widths: "
        + ", ".join(f"M{width}" for width in report["input_inventory"]["widths_loaded"])
    )
    print(
        "  Excluded widths: "
        + ", ".join(f"M{width}" for width in report["input_inventory"]["excluded_widths_present"])
        + " (vacancy regulator not converged)"
    )

    print("\nRaw pairwise crossings of raw-realization mean Lambda_M curves:")
    if not report["crossings"]:
        print("  none in the selected crossing window")
    for row in report["crossings"]:
        bootstrap = row.get("bootstrap")
        extra = ""
        if bootstrap and bootstrap.get("ci95"):
            extra = f"  boot95=[{bootstrap['ci95'][0]:.8f}, {bootstrap['ci95'][1]:.8f}]"
        print(
            f"  M{row['M1']}-M{row['M2']}: x={row['x']:.8f} "
            f"bracket=[{row['bracket'][0]:.8f}, {row['bracket'][1]:.8f}] "
            f"x-p_q={row['delta_from_reference']:+.8f}{extra}"
        )

    print("\nAdjacent-width crossing drift (raw, no extrapolation):")
    drift_rows = report["adjacent_width_drift"]["drifts"]
    if not drift_rows:
        print("  insufficient adjacent-width crossings")
    for row in drift_rows:
        print(
            f"  M{row['from_pair'][0]}-M{row['from_pair'][1]} -> "
            f"M{row['to_pair'][0]}-M{row['to_pair'][1]}: "
            f"delta_x={row['delta_x']:+.8f}"
        )

    print(f"\nVariable-projection FSS (fixed y={report['fss_settings']['y_irrel']}, one M^-y correction):")
    print("  width set       window          order       x_c       boot std      nu      chi2/dof   x_c-p_q")
    for row in report["fits"]:
        bootstrap = row["bootstrap"]["x_c"]
        std_text = f"{bootstrap['std']:.8f}" if bootstrap and bootstrap.get("std") is not None else "     --    "
        print(
            f"  {row['width_set']:<16s} "
            f"[{row['window'][0]:.2f},{row['window'][1]:.2f}]     {row['poly_order']:>2d}     "
            f"{row['x_c']:.8f}  {std_text:>10s}  {row['nu']:.6f}  "
            f"{row['chi2_dof']:8.3f}  {row['reference_comparison']['delta_x_c']:+.8f}"
        )
        ci95 = row["reference_comparison"]["bootstrap_ci95"]
        if ci95 is not None:
            contains = row["reference_comparison"]["bootstrap_ci95_contains_reference"]
            print(f"      raw-realization boot95 x_c=[{ci95[0]:.8f}, {ci95[1]:.8f}] contains p_q={contains}")
        for message in row["warnings"]:
            print(f"      warning: {message}")

    stability = report["largest_width_stability"]
    if stability:
        print("\nMatched-window shift when all available larger widths are added:")
        for row in stability:
            print(
                f"  window=[{row['window'][0]:.2f},{row['window'][1]:.2f}] order={row['poly_order']}: "
                f"delta_x_c={row['delta_x_c']:+.8f} "
                f"(|delta|<0.005: {row['abs_delta_x_c_lt_0p005']})"
            )

    print("\nScope and readiness:")
    print(f"  {report['readiness']['message']}")
    for caveat in report["caveats"]:
        print(f"  - {caveat}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        default=None,
        help="additional HDF5 input; may be repeated (auto-discovered pilot M*.h5 files are also loaded)",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        type=Path,
        default=None,
        help="path to omit from the combined inputs; repeatable (e.g. an old pilot superseded by production)",
    )
    parser.add_argument(
        "--window",
        action="append",
        nargs=2,
        type=float,
        default=None,
        metavar=("MIN", "MAX"),
        help="FSS window; repeat to override the default physically reasonable windows",
    )
    parser.add_argument("--orders", default="2,3,4", help="comma-separated polynomial orders (default: 2,3,4)")
    parser.add_argument("--crossing-window", nargs=2, type=float, default=(0.46, 0.54))
    parser.add_argument("--width-set", action="append", default=None, help="explicit comma-separated width set; repeatable")
    parser.add_argument("--reference", type=float, default=DEFAULT_REFERENCE_P_Q)
    parser.add_argument("--xc-guess", type=float, default=DEFAULT_REFERENCE_P_Q)
    parser.add_argument("--nu-guess", type=float, default=1.57)
    parser.add_argument("--y", type=float, default=2.8, help="fixed irrelevant exponent (default: 2.8)")
    parser.add_argument("--bootstrap", type=int, default=100, help="raw-realization FSS bootstrap resamples (default: 100)")
    parser.add_argument("--crossing-bootstrap", type=int, default=0, help="raw-realization crossing bootstrap resamples")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--output", type=Path, default=None, help="write the full report as JSON")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.bootstrap < 0 or args.crossing_bootstrap < 0:
        parser.error("bootstrap counts must be nonnegative")
    if not np.isfinite(args.reference) or not 0.0 < args.reference < 1.0:
        parser.error("reference p_q must be finite and in (0,1)")
    if not np.isfinite(args.y) or args.y <= 0:
        parser.error("y must be finite and positive")
    windows = [tuple(map(float, row)) for row in args.window] if args.window else list(DEFAULT_WINDOWS)
    crossing_window = tuple(map(float, args.crossing_window))
    for window in [*windows, crossing_window]:
        if len(window) != 2 or not np.all(np.isfinite(window)) or window[0] >= window[1]:
            parser.error(f"invalid window {window}")
    orders = list(dict.fromkeys(_parse_int_list(args.orders)))
    if any(order < 1 for order in orders):
        parser.error("polynomial orders must be positive")

    paths = _discover_inputs(args.data_dir, args.input or [], args.exclude or [])
    series, inventory, merge_warnings = load_width_series(paths, MIN_PRECISION_WIDTH)
    widths = sorted(series)
    width_sets = choose_width_sets(widths, args.width_set)

    crossings, pair_status = find_pairwise_crossings(
        series,
        widths,
        crossing_window,
        args.reference,
        args.crossing_bootstrap,
        args.seed,
    )
    drift = adjacent_width_drift(crossings, widths)
    fits, skipped = run_fss_fits(
        series,
        width_sets,
        windows,
        orders,
        args.reference,
        args.y,
        args.bootstrap,
        args.seed,
        args.xc_guess,
        args.nu_guess,
    )

    all_lengths = sorted({length for entry in series.values() for length in entry.lengths if length > 0})
    caveats = [
        "M=4 and M=6 are excluded from all precision crossings and FSS fits because the vacancy regulator is not converged there.",
        "The reported x_c and nu values are finite-size pilot constraints over the listed widths and windows, not asymptotic threshold determinations.",
        "The irrelevant exponent y=2.8 is fixed, not fitted; polynomial-order and window spread are model/systematic diagnostics, not bootstrap errors.",
        "Raw-realization bootstrap intervals quantify sampling uncertainty conditional on the chosen FSS ansatz and window; they do not include regulator, length, or model systematics.",
        "The Ujfalusi-Varga value p_q=0.50628 is a literature comparison, not a fit constraint or proof of universality.",
    ]
    if len(all_lengths) > 1:
        caveats.append(
            "The inputs mix bar lengths L=" + ", ".join(str(length) for length in all_lengths) +
            "; all-available-width fits therefore combine different length conventions and remain pilot constraints."
        )
    else:
        caveats.append(
            f"All loaded data use L={all_lengths[0] if all_lengths else 'unknown'}; length convergence is a separate gate and is not established by this script."
        )
    if merge_warnings:
        caveats.append("Conflicting duplicate (M,p) inputs were resolved by keeping the earlier file; see merge_warnings.")

    report = {
        "title": "SC dilution E=3.1 size-convergence analysis",
        "reference": {
            "name": "Ujfalusi-Varga PRB 90, 174203 (2014), Table II",
            "p_q": args.reference,
            "literature_interval": (
                [0.50606, 0.50647]
                if np.isclose(args.reference, DEFAULT_REFERENCE_P_Q, rtol=0.0, atol=1e-12)
                else None
            ),
        },
        "input_inventory": inventory,
        "crossing_window": list(crossing_window),
        "crossings": crossings,
        "crossing_pair_status": pair_status,
        "adjacent_width_drift": drift,
        "fss_settings": {
            "y_irrel": args.y,
            "y_fitted": False,
            "poly_orders": orders,
            "windows": [list(window) for window in windows],
            "n_corrections": 1,
            "bootstrap": args.bootstrap,
            "crossing_bootstrap": args.crossing_bootstrap,
            "seed": args.seed,
        },
        "fits": fits,
        "skipped_fits": skipped,
        "fit_summary_by_width_set": summarize_fits(fits),
        "largest_width_stability": largest_width_stability(fits),
        "readiness": build_readiness(series, fits, inventory),
        "caveats": caveats,
    }
    _print_report(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
