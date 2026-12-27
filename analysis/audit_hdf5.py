#!/usr/bin/env python3
"""Read-only audit of the archived HDF5 Lyapunov data.

This script deliberately does not import the transfer-matrix solver or JAX.  It
checks the archive, recomputes Lambda_M from the stored gammas, finds raw
pairwise crossings, and performs a small independent finite-size-scaling
analysis.  The FSS polynomial coefficients (and correction amplitude) are
profiled by weighted linear least squares; only x_c and nu are nonlinear.

Examples
--------
python analysis/audit_hdf5.py
python analysis/audit_hdf5.py --crossing-bootstrap 1000 --fss-bootstrap 500
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import scipy
from scipy.optimize import differential_evolution, minimize, minimize_scalar
from scipy.stats import chi2 as chi2_dist


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def attrs_equal(a: h5py.AttributeManager, b: h5py.AttributeManager) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    for key in a.keys():
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            return False
    return True


def object_paths(f: h5py.File):
    groups, datasets = set(), set()

    def visit(name, obj):
        (datasets if isinstance(obj, h5py.Dataset) else groups).add(name)

    f.visititems(visit)
    return groups, datasets


def compare_hdf5(path_a: Path, path_b: Path) -> dict:
    """Compare file bytes, object paths, attributes, and every common dataset."""
    out = {
        "a": path_a.name,
        "b": path_b.name,
        "file_bytes_equal": filecmp.cmp(path_a, path_b, shallow=False),
    }
    with h5py.File(path_a, "r") as a, h5py.File(path_b, "r") as b:
        ga, da = object_paths(a)
        gb, db = object_paths(b)
        common = sorted(da & db)
        exact, shape_dtype_mismatch = [], []
        for name in common:
            x, y = a[name], b[name]
            if x.shape != y.shape or x.dtype != y.dtype:
                shape_dtype_mismatch.append(name)
            elif x[...].tobytes() == y[...].tobytes():
                exact.append(name)
        common_objects = (ga & gb) | (da & db)
        attr_total = attr_exact = 0
        attr_mismatch = []
        for name in sorted(common_objects):
            x, y = a[name], b[name]
            for key in set(x.attrs) & set(y.attrs):
                attr_total += 1
                xv, yv = np.asarray(x.attrs[key]), np.asarray(y.attrs[key])
                if xv.shape == yv.shape and xv.dtype == yv.dtype and xv.tobytes() == yv.tobytes():
                    attr_exact += 1
                else:
                    attr_mismatch.append(f"{name}@{key}")
        out.update(
            object_paths_equal=(ga == gb and da == db),
            datasets_a=len(da),
            datasets_b=len(db),
            common_datasets=len(common),
            exact_common_datasets=len(exact),
            unequal_common_datasets=len(common) - len(exact),
            shape_dtype_mismatches=shape_dtype_mismatch,
            common_attrs=attr_total,
            exact_common_attrs=attr_exact,
            mismatched_common_attrs=attr_mismatch[:12],
            mismatched_common_attr_count=len(attr_mismatch),
            metadata_attrs_equal=attrs_equal(a["metadata"].attrs, b["metadata"].attrs),
        )
    return out


def audit_file(path: Path) -> dict:
    row_hashes = set()
    row_counts = Counter()
    gamma_min_hashes = set()
    gamma_min_counts = Counter()
    first_group = {}
    cross_group_hashes = set()
    dataset_hashes = {}
    series = {}
    finite_count = nonfinite_count = 0
    shape_errors, dtype_errors, order_errors, sign_errors = [], [], [], []
    missing, extra = [], []
    attr_mean_errors, attr_stderr_errors, attr_x_errors = [], [], []
    pair_symmetry_abs = []
    pair_symmetry_by_M = {}
    gamma_min_pair_errors = []
    symmetric_lambda_shifts = []
    symmetric_lambda_relative_shifts = []
    gamma_min_values, lambda_rel_errors, lambda_cvs = [], [], []
    scalar_count = 0

    with h5py.File(path, "r") as f:
        meta = {k: jsonable(v) for k, v in f["metadata"].attrs.items()}
        root_attrs = {k: jsonable(v) for k, v in f.attrs.items()}
        M_list = [int(m) for m in meta["M_list"]]
        x_values = np.asarray(meta["x_values"], dtype=np.float64)
        n_real = int(meta["n_real"])
        expected_datasets = {
            f"data/M_{M}/x_{ix:04d}/gammas"
            for M in M_list for ix in range(len(x_values))
        }
        _, actual_datasets = object_paths(f)
        missing = sorted(expected_datasets - actual_datasets)
        extra = sorted(actual_datasets - expected_datasets)
        actual_M = set(f["data"].keys())
        expected_M = {f"M_{M}" for M in M_list}
        if actual_M != expected_M:
            extra += sorted(actual_M - expected_M)
            missing += sorted(expected_M - actual_M)

        for M in M_list:
            N = M * M
            means, stderrs, samples = [], [], []
            gamma_min_samples, gamma_min_pair_samples = [], []
            actual_x = set(f[f"data/M_{M}"].keys())
            expected_x = {f"x_{ix:04d}" for ix in range(len(x_values))}
            if actual_x != expected_x:
                missing += sorted(f"data/M_{M}/{x}" for x in expected_x - actual_x)
                extra += sorted(f"data/M_{M}/{x}" for x in actual_x - expected_x)
            for ix, x in enumerate(x_values):
                grp = f[f"data/M_{M}/x_{ix:04d}"]
                d = grp["gammas"]
                g = d[...]
                scalar_count += g.size
                finite_count += int(np.isfinite(g).sum())
                nonfinite_count += int((~np.isfinite(g)).sum())
                if g.shape != (n_real, 2 * N):
                    shape_errors.append(f"M={M},x={x}:{g.shape}")
                    continue
                if g.dtype != np.dtype("float64"):
                    dtype_errors.append(f"M={M},x={x}:{g.dtype}")
                if not np.all(g[:, :-1] >= g[:, 1:]):
                    order_errors.append(f"M={M},x={x}")
                if np.any(g[:, N - 1] <= 0) or np.any(g[:, N] >= 0):
                    sign_errors.append(f"M={M},x={x}")
                pair_error = np.abs(g[:, :N] + g[:, N:][:, ::-1])
                pair_symmetry_abs.append(float(np.max(pair_error)))
                pair_symmetry_by_M[M] = max(pair_symmetry_by_M.get(M, 0.0), float(np.max(pair_error)))
                gamma_min_pair_errors.append(pair_error[:, -1])

                gamma_min = g[:, N - 1]
                lam = 1.0 / (M * gamma_min)
                lam_symmetric = 1.0 / (M * (0.5 * (gamma_min - g[:, N])))
                symmetric_lambda_shifts.append(float(np.mean(lam_symmetric) - np.mean(lam)))
                symmetric_lambda_relative_shifts.append(abs(float(np.mean(lam_symmetric) - np.mean(lam))) / float(np.mean(lam)))
                mean = float(np.mean(lam))
                stderr = float(np.std(lam, ddof=0) / np.sqrt(n_real))
                means.append(mean)
                stderrs.append(stderr)
                samples.append(lam)
                gamma_min_samples.append(gamma_min)
                gamma_min_pair_samples.append(pair_error[:, -1])
                gamma_min_values.append(gamma_min)
                lambda_rel_errors.append(stderr / mean)
                lambda_cvs.append(float(np.std(lam, ddof=0) / mean))
                attr_mean_errors.append(abs(float(grp.attrs["lambda_mean"]) - mean))
                attr_stderr_errors.append(abs(float(grp.attrs["lambda_stderr"]) - stderr))
                attr_x_errors.append(abs(float(grp.attrs["x_value"]) - float(x)))

                dataset_hashes[f"data/M_{M}/x_{ix:04d}/gammas"] = hashlib.sha256(g.tobytes()).hexdigest()
                group_rows = set()
                for row in g:
                    h = hashlib.sha256(row.tobytes()).digest()
                    row_hashes.add(h)
                    row_counts[h] += 1
                    group_rows.add(h)
                    gid = (M, ix)
                    if h in first_group and first_group[h] != gid:
                        cross_group_hashes.add(h)
                    else:
                        first_group[h] = gid
                # Number of literal duplicate rows inside this one dataset.
                if len(group_rows) != n_real:
                    shape_errors.append(f"duplicate rows:M={M},x={x}")
                for value in gamma_min:
                    h = hashlib.sha256(np.asarray(value, dtype=np.float64).tobytes()).digest()
                    gamma_min_hashes.add(h)
                    gamma_min_counts[h] += 1
            series[M] = {
                "mean": np.asarray(means),
                "stderr": np.asarray(stderrs),
                "samples": np.asarray(samples),
                "gamma_min_samples": np.asarray(gamma_min_samples),
                "gamma_min_pair_samples": np.asarray(gamma_min_pair_samples),
            }

    gamma_min_all = np.concatenate(gamma_min_values)
    gamma_min_pair_all = np.concatenate(gamma_min_pair_errors)
    total_rows = sum(row_counts.values())
    total_gamma_min = sum(gamma_min_counts.values())
    L = int(meta["L"])
    return {
        "path": str(path),
        "name": path.name,
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "metadata": meta,
        "root_attrs": root_attrs,
        "datasets": len(dataset_hashes),
        "n_x": len(x_values),
        "x_min": float(x_values.min()),
        "x_max": float(x_values.max()),
        "x_step_min": float(np.diff(x_values).min()),
        "x_step_median": float(np.median(np.diff(x_values))),
        "x_step_max": float(np.diff(x_values).max()),
        "realizations": total_rows,
        "scalar_values": scalar_count,
        "finite_values": finite_count,
        "nonfinite_values": nonfinite_count,
        "shape_errors": shape_errors,
        "dtype_errors": dtype_errors,
        "ordering_errors": order_errors,
        "sign_boundary_errors": sign_errors,
        "missing": missing,
        "extra": extra,
        "max_pair_symmetry_abs_error": max(pair_symmetry_abs),
        "max_pair_symmetry_abs_error_by_M": pair_symmetry_by_M,
        "gamma_min_pair_error_max": float(gamma_min_pair_all.max()),
        "gamma_min_pair_error_median": float(np.median(gamma_min_pair_all)),
        "max_symmetric_lambda_mean_shift": float(max(symmetric_lambda_shifts)),
        "min_symmetric_lambda_mean_shift": float(min(symmetric_lambda_shifts)),
        "max_symmetric_lambda_relative_shift": float(max(symmetric_lambda_relative_shifts)),
        "max_lambda_mean_attr_error": max(attr_mean_errors),
        "max_lambda_stderr_attr_error": max(attr_stderr_errors),
        "max_x_value_attr_error": max(attr_x_errors),
        "gamma_min_min": float(gamma_min_all.min()),
        "gamma_min_median": float(np.median(gamma_min_all)),
        "gamma_min_max": float(gamma_min_all.max()),
        "L_gamma_min_min": float(L * gamma_min_all.min()),
        "L_gamma_min_median": float(L * np.median(gamma_min_all)),
        "L_gamma_min_max": float(L * gamma_min_all.max()),
        "max_lambda_relative_stderr": float(max(lambda_rel_errors)),
        "max_lambda_cv": float(max(lambda_cvs)),
        "unique_gamma_rows": len(row_hashes),
        "duplicate_gamma_row_excess": total_rows - len(row_hashes),
        "gamma_row_hashes_in_multiple_groups": len(cross_group_hashes),
        "unique_gamma_min_values": len(gamma_min_hashes),
        "duplicate_gamma_min_excess": total_gamma_min - len(gamma_min_hashes),
        "dataset_hashes": dataset_hashes,
        "row_hashes": row_hashes,
        "gamma_min_hashes": gamma_min_hashes,
        "series": series,
        "x_values": x_values,
    }


def find_crossings(audit: dict, widths: list[int], window: tuple[float, float]) -> list[dict]:
    x = audit["x_values"]
    out = []
    for m1, m2 in itertools.combinations(widths, 2):
        d = audit["series"][m1]["mean"] - audit["series"][m2]["mean"]
        for i in range(len(x) - 1):
            if not (window[0] <= x[i] <= window[1] and window[0] <= x[i + 1] <= window[1]):
                continue
            d1, d2 = d[i], d[i + 1]
            if d1 == 0:
                out.append({"pair": (m1, m2), "i": i, "x": float(x[i]), "bracket": (float(x[i]), float(x[i]))})
            elif d1 * d2 < 0:
                cross = x[i] - d1 * (x[i + 1] - x[i]) / (d2 - d1)
                out.append({"pair": (m1, m2), "i": i, "x": float(cross), "bracket": (float(x[i]), float(x[i + 1]))})
        if d[-1] == 0 and window[0] <= x[-1] <= window[1]:
            out.append({"pair": (m1, m2), "i": len(x) - 1, "x": float(x[-1]), "bracket": (float(x[-1]), float(x[-1]))})
    return out


def bootstrap_crossings(audit: dict, crossings: list[dict], n_boot: int, seed: int) -> list[dict]:
    if n_boot <= 0:
        return []
    rng = np.random.default_rng(seed)
    n_real = audit["series"][crossings[0]["pair"][0]]["samples"].shape[1]
    out = []
    for c in crossings:
        m1, m2 = c["pair"]
        i = c["i"]
        values = []
        for _ in range(n_boot):
            x1, x2 = c["bracket"]
            if x1 == x2:
                values.append(x1)
                continue
            diffs = []
            for M in (m1, m2):
                idx = rng.integers(0, n_real, size=n_real)
                diffs.append(float(audit["series"][M]["samples"][i, idx].mean()))
            d1 = diffs[0] - diffs[1]
            idx = rng.integers(0, n_real, size=n_real)
            d2 = float(audit["series"][m1]["samples"][i + 1, idx].mean())
            idx = rng.integers(0, n_real, size=n_real)
            d2 -= float(audit["series"][m2]["samples"][i + 1, idx].mean())
            x1, x2 = c["bracket"]
            values.append(x1 if x1 == x2 else x1 - d1 * (x2 - x1) / (d2 - d1))
        values = np.asarray(values)
        out.append({**c, "ci95": np.percentile(values, [2.5, 97.5]).tolist(), "boot_std": float(values.std(ddof=1))})
    return out


def design_matrix(M, x, x_c, nu, y, order):
    u = M ** (1.0 / nu) * (x - x_c) / x_c
    cols = [u ** k for k in range(order + 1)]
    if y > 0:
        cols.append(M ** (-y))
    return np.column_stack(cols)


def profile_solution(M, x, lam, err, z, y, order):
    x_c, nu = z
    if x_c <= 0 or nu <= 0:
        return 1e100, None
    A = design_matrix(M, x, x_c, nu, y, order)
    coef = np.linalg.lstsq(A / err[:, None], lam / err, rcond=None)[0]
    resid = (A @ coef - lam) / err
    return float(resid @ resid), coef


def fit_fss(audit: dict, widths: list[int], window: tuple[float, float], y: float,
            order: int = 4, guess: float | None = None, global_search: bool = False,
            lam_override: np.ndarray | None = None, local_only: bool = False) -> dict:
    x_all = audit["x_values"]
    mask = (x_all >= window[0]) & (x_all <= window[1])
    xs = x_all[mask]
    Ms = np.concatenate([np.full(len(xs), M, dtype=float) for M in widths])
    x = np.tile(xs, len(widths))
    means = np.concatenate([audit["series"][M]["mean"][mask] for M in widths])
    errs = np.concatenate([audit["series"][M]["stderr"][mask] for M in widths])
    lam = means if lam_override is None else lam_override
    samples = np.concatenate([audit["series"][M]["samples"][mask] for M in widths], axis=0)
    span = max(window[1] - window[0], 1e-3)
    bounds = [(max(1e-8, window[0] - span), window[1] + span), (0.2, 5.0)]
    rough = float(guess if guess is not None else np.median([c["x"] for c in find_crossings(audit, widths, window)] or [np.mean(window)]))
    starts = [(rough, 1.57), (np.mean(window), 1.0), (np.mean(window), 2.2), (rough, 1.0), (rough, 2.5)]

    def obj(z):
        return profile_solution(Ms, x, lam, errs, z, y, order)[0]

    candidates = []
    if global_search and not local_only:
        de = differential_evolution(obj, bounds, seed=12345, popsize=12, maxiter=250,
                                    tol=1e-10, polish=True)
        candidates.append(de)
    for start in starts:
        start = (min(max(start[0], bounds[0][0]), bounds[0][1]), start[1])
        r = minimize(obj, start, method="Nelder-Mead", bounds=bounds,
                     options={"maxiter": 5000, "xatol": 1e-10, "fatol": 1e-8})
        candidates.append(r)
    best = min(candidates, key=lambda r: r.fun)
    x_c, nu = map(float, best.x)
    chi2, coef = profile_solution(Ms, x, lam, errs, best.x, y, order)
    n_params = order + 4 if y > 0 else order + 3
    dof = len(x) - n_params
    theta = np.r_[x_c, nu, coef]

    def model(theta):
        return design_matrix(Ms, x, theta[0], theta[1], y, order) @ theta[2:]

    cols = []
    for j in range(2):
        h = 1e-5 * max(1.0, abs(theta[j]))
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        cols.append((model(tp) - model(tm)) / (2 * h))
    cols.append(design_matrix(Ms, x, x_c, nu, y, order))
    J = np.column_stack(cols) / errs[:, None]
    cov = np.linalg.pinv(J.T @ J, rcond=1e-12)
    linear_err = np.sqrt(np.maximum(np.diag(cov), 0))
    corr = float(cov[0, 1] / (linear_err[0] * linear_err[1])) if linear_err[0] > 0 and linear_err[1] > 0 else float("nan")
    return {
        "widths": widths, "window": window, "y": y, "order": order,
        "x_c": x_c, "nu": nu, "b": float(coef[-1]) if y > 0 else 0.0,
        "chi2": chi2, "dof": dof, "chi2_dof": chi2 / dof,
        "Q": float(chi2_dist.sf(chi2, dof)), "n_data": len(x),
        "linear_x_c_err": float(linear_err[0]), "linear_nu_err": float(linear_err[1]),
        "corr_x_c_nu": corr, "jacobian_condition": float(np.linalg.cond(J)),
        "theta": theta, "samples": samples, "errs": errs, "M": Ms, "x": x,
        "objective": obj,
    }


def raw_bootstrap_fit(fit: dict, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_data, n_real = fit["samples"].shape
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_real, size=(n_data, n_real))
        lam = fit["samples"][np.arange(n_data)[:, None], idx].mean(axis=1)
        r = fit_fss_from_arrays(fit, lam, guess=(fit["x_c"], fit["nu"]))
        vals.append((r["x_c"], r["nu"]))
    vals = np.asarray(vals)
    return {
        "x_c_std": float(vals[:, 0].std(ddof=1)),
        "nu_std": float(vals[:, 1].std(ddof=1)),
        "x_c_ci95": np.percentile(vals[:, 0], [2.5, 97.5]).tolist(),
        "nu_ci95": np.percentile(vals[:, 1], [2.5, 97.5]).tolist(),
        "corr": float(np.corrcoef(vals.T)[0, 1]),
    }


def fit_fss_from_arrays(fit: dict, lam: np.ndarray, guess: tuple[float, float]) -> dict:
    y, order = fit["y"], fit["order"]
    M, x, err = fit["M"], fit["x"], fit["errs"]
    span = max(fit["window"][1] - fit["window"][0], 1e-3)
    bounds = [(max(1e-8, fit["window"][0] - span), fit["window"][1] + span), (0.2, 5.0)]

    def obj(z):
        return profile_solution(M, x, lam, err, z, y, order)[0]

    r = minimize(obj, guess, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8})
    chi2, coef = profile_solution(M, x, lam, err, r.x, y, order)
    return {"x_c": float(r.x[0]), "nu": float(r.x[1]), "chi2": chi2, "coef": coef}


def print_inventory(a: dict) -> None:
    m = a["metadata"]
    print(f"\n=== {a['name']} ===")
    print(f"size={a['size']} sha256={a['sha256']}")
    print("metadata=" + json.dumps(m, sort_keys=True))
    print(f"datasets={a['datasets']} realizations={a['realizations']} scalar_values={a['scalar_values']} "
          f"nonfinite={a['nonfinite_values']}")
    print(f"structure missing={a['missing']} extra={a['extra']} shape_errors={a['shape_errors']} "
          f"dtype_errors={a['dtype_errors']}")
    print(f"ordering_errors={len(a['ordering_errors'])} sign_boundary_errors={len(a['sign_boundary_errors'])} "
          f"max_pair_symmetry_abs_error={a['max_pair_symmetry_abs_error']:.3e}")
    print(f"pair symmetry max by M={a['max_pair_symmetry_abs_error_by_M']} "
          f"gamma_min pair error max/median={a['gamma_min_pair_error_max']:.3e}/{a['gamma_min_pair_error_median']:.3e}")
    print(f"symmetric-minus-positive Lambda mean shift range={a['min_symmetric_lambda_mean_shift']:.3e}.."
          f"{a['max_symmetric_lambda_mean_shift']:.3e} max_relative={a['max_symmetric_lambda_relative_shift']:.3e}")
    print(f"grid n={a['n_x']} range=[{a['x_min']:.9g},{a['x_max']:.9g}] "
          f"step min/median/max={a['x_step_min']:.9g}/{a['x_step_median']:.9g}/{a['x_step_max']:.9g}")
    print(f"max attr errors: lambda_mean={a['max_lambda_mean_attr_error']:.3e} "
          f"lambda_stderr={a['max_lambda_stderr_attr_error']:.3e} x_value={a['max_x_value_attr_error']:.3e}")
    print(f"gamma_min=[{a['gamma_min_min']:.6e},{a['gamma_min_median']:.6e},{a['gamma_min_max']:.6e}] "
          f"L*gamma_min=[{a['L_gamma_min_min']:.6e},{a['L_gamma_min_median']:.6e},{a['L_gamma_min_max']:.6e}]")
    print(f"max Lambda relative stderr={a['max_lambda_relative_stderr']:.6%} max Lambda CV={a['max_lambda_cv']:.6%}")
    print(f"unique gamma rows={a['unique_gamma_rows']} duplicate excess={a['duplicate_gamma_row_excess']} "
          f"hashes in multiple (M,x) groups={a['gamma_row_hashes_in_multiple_groups']}")
    print(f"unique gamma_min values={a['unique_gamma_min_values']} duplicate excess={a['duplicate_gamma_min_excess']}")


def print_fit(label: str, r: dict) -> None:
    print(f"{label:34s} M={r['widths']!s:18s} win=[{r['window'][0]:.5f},{r['window'][1]:.5f}] "
          f"y={r['y']:.2f} ord={r['order']} xc={r['x_c']:.8f} nu={r['nu']:.6f} b={r['b']:.6f} "
          f"chi2/dof={r['chi2_dof']:.6f} Q={r['Q']:.4g} dof={r['dof']} "
          f"lin_err=({r['linear_x_c_err']:.6g},{r['linear_nu_err']:.6g}) corr={r['corr_x_c_nu']:.4f} "
          f"condJ={r['jacobian_condition']:.3g}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--crossing-bootstrap", type=int, default=0)
    parser.add_argument("--fss-bootstrap", type=int, default=0)
    args = parser.parse_args()
    print(f"Python/numpy/scipy/h5py audit; numpy={np.__version__} scipy={scipy.__version__} h5py={h5py.__version__}")
    paths = sorted(args.data_dir.glob("*.h5"))
    audits = {p.name: audit_file(p) for p in paths}
    for a in audits.values():
        print_inventory(a)

    targets = {
        "sc_benchmark.h5": 16.6174,
        "sc_dilution_E0p1.h5": 0.35,
        "sc_dilution_E0p7.h5": 0.318,
        "sc_dilution_E3p1.h5": 0.505,
        "sc_dilution.h5": 0.505,
    }
    print("\n=== Single-L diagnostic at the stored grid point nearest the nominal crossing ===")
    for name, target in targets.items():
        if name not in audits:
            continue
        a = audits[name]
        ix = int(np.argmin(np.abs(a["x_values"] - target)))
        L = int(a["metadata"]["L"])
        print(f"{name} target={target} nearest_x={a['x_values'][ix]:.10f} index={ix}")
        for M in a["metadata"]["M_list"]:
            gm = a["series"][int(M)]["gamma_min_samples"][ix]
            pair = a["series"][int(M)]["gamma_min_pair_samples"][ix]
            print(f"  M={M:2d} gamma_min min/median/max={gm.min():.8e}/{np.median(gm):.8e}/{gm.max():.8e} "
                  f"L*gamma_min min={L * gm.min():.8e} gamma_min-pair error max/median={pair.max():.3e}/{np.median(pair):.3e}")

    print("\n=== Exact HDF5 comparisons ===")
    for name_a, name_b in [
        ("sc_dilution.h5", "sc_dilution_E3p1.h5"),
        ("sc_dilution_E0p1.h5", "sc_dilution_E0p7.h5"),
    ]:
        if name_a in audits and name_b in audits:
            print(json.dumps(compare_hdf5(args.data_dir / name_a, args.data_dir / name_b), indent=2))

    print("\n=== Exact raw-row overlap (number of distinct byte-identical gamma rows) ===")
    names = list(audits)
    print(" " * 24 + " ".join(f"{n[:10]:>10s}" for n in names))
    for a in names:
        vals = [len(audits[a]["row_hashes"] & audits[b]["row_hashes"]) for b in names]
        print(f"{a:24s}" + " ".join(f"{v:10d}" for v in vals))

    specs = {
        "sc_benchmark.h5": [(4, 6, 8, 10), (13.0, 20.0), (15.0, 18.5)],
        "sc_dilution_E0p1.h5": [(4, 6, 8, 10), (0.32, 0.65), (0.32, 0.65)],
        "sc_dilution_E0p7.h5": [(4, 6, 8, 10), (0.28, 0.55), (0.28, 0.55)],
        "sc_dilution_E3p1.h5": [(4, 6, 8, 10, 12), (0.40, 0.62), (0.40, 0.62)],
    }
    print("\n=== Raw pairwise crossings (linear interpolation of stored means) ===")
    for name, (widths, full_window, selected_window) in specs.items():
        if name not in audits:
            continue
        a = audits[name]
        for label, window in [("full", full_window), ("selected", selected_window)]:
            crossings = find_crossings(a, list(widths), window)
            boot = bootstrap_crossings(a, crossings, args.crossing_bootstrap, seed=20261227)
            print(f"{name} {label} window={window}")
            for j, c in enumerate(crossings):
                b = boot[j] if j < len(boot) else None
                extra = f" boot95={b['ci95'][0]:.8f}..{b['ci95'][1]:.8f}" if b else ""
                print(f"  M{c['pair'][0]}-M{c['pair'][1]} x={c['x']:.10f} bracket={c['bracket']}{extra}")

    print("\n=== Independent profiled FSS diagnostics ===")
    if "sc_benchmark.h5" in audits:
        a = audits["sc_benchmark.h5"]
        central = fit_fss(a, [4, 6, 8, 10], (15.0, 18.5), 1.12, global_search=True)
        fits = [("benchmark central", central)]
        fits += [(f"benchmark y={y}", fit_fss(a, [4, 6, 8, 10], (15.0, 18.5), y, guess=central["x_c"])) for y in (1.04, 1.20)]
        fits += [(f"benchmark order={o}", fit_fss(a, [4, 6, 8, 10], (15.0, 18.5), 1.12, order=o, guess=central["x_c"])) for o in (3, 5)]
        fits += [("benchmark y=0 [15,18.5]", fit_fss(a, [4, 6, 8, 10], (15.0, 18.5), 0.0, guess=central["x_c"])),
                 ("benchmark y=0 [15.5,17.5]", fit_fss(a, [4, 6, 8, 10], (15.5, 17.5), 0.0, guess=central["x_c"]))]
        for label, r in fits:
            print_fit(label, r)
        if args.fss_bootstrap:
            print("benchmark raw-realization bootstrap=" + json.dumps(raw_bootstrap_fit(central, args.fss_bootstrap, 314159)))

    if "sc_dilution_E3p1.h5" in audits:
        a = audits["sc_dilution_E3p1.h5"]
        print("\nE3.1 values at literature p=0.50628 (linear interpolation, not a sampled point):")
        for M in (10, 12):
            print(f"  M={M}: {np.interp(0.50628, a['x_values'], a['series'][M]['mean']):.10f}")
        central = fit_fss(a, [10, 12], (0.46, 0.54), 1.12, guess=0.502, global_search=True)
        fits = [("E3.1 M10,12 central", central)]
        fits += [(f"E3.1 M10,12 y={y}", fit_fss(a, [10, 12], (0.46, 0.54), y, guess=central["x_c"])) for y in (1.04, 1.20)]
        fits += [(f"E3.1 M10,12 order={o}", fit_fss(a, [10, 12], (0.46, 0.54), 1.12, order=o, guess=central["x_c"])) for o in (3, 5)]
        fits += [(f"E3.1 M10,12 win={w}", fit_fss(a, [10, 12], w, 1.12, guess=central["x_c"]))
                 for w in [(0.46, 0.52), (0.47, 0.53), (0.48, 0.52), (0.46, 0.54)]]
        fits += [("E3.1 M8,10,12 central", fit_fss(a, [8, 10, 12], (0.46, 0.54), 1.12, guess=0.492, global_search=True)),
                 ("E3.1 all5 [0.40,0.62]", fit_fss(a, [4, 6, 8, 10, 12], (0.40, 0.62), 1.12, guess=0.492, global_search=True)),
                 ("E3.1 M8,10,12 y0 [0.40,0.52]", fit_fss(a, [8, 10, 12], (0.40, 0.52), 0.0, guess=0.492)),
                 ("E3.1 M8,10,12 y0 [0.40,0.62]", fit_fss(a, [8, 10, 12], (0.40, 0.62), 0.0, guess=0.492))]
        for label, r in fits:
            print_fit(label, r)
        mask = (a["x_values"] >= 0.46) & (a["x_values"] <= 0.54)
        quoted_lam = np.concatenate([a["series"][M]["mean"][mask] for M in [10, 12]])
        quoted = minimize_scalar(
            lambda nu: profile_solution(central["M"], central["x"], quoted_lam, central["errs"],
                                        (0.5167, nu), 1.12, 4)[0],
            bounds=(0.2, 5.0), method="bounded")
        quoted_chi2, quoted_coef = profile_solution(central["M"], central["x"], quoted_lam, central["errs"],
                                                    (0.5167, quoted.x), 1.12, 4)
        print(f"E3.1 profile at quoted xc=0.5167: nu={quoted.x:.8f} b={quoted_coef[-1]:.8f} "
              f"chi2={quoted_chi2:.8f} chi2/dof={quoted_chi2 / central['dof']:.8f} "
              f"Q={chi2_dist.sf(quoted_chi2, central['dof']):.6g} delta_chi2={quoted_chi2 - central['chi2']:.8f}")
        lam = np.concatenate([a["series"][M]["mean"][mask] for M in [10, 12]])
        initial = []
        for xc in (0.48, 0.502, 0.52, 0.54):
            for nu in (1.0, 1.57, 2.2):
                r = fit_fss_from_arrays(central, lam, guess=(xc, nu))
                initial.append((r["x_c"], r["nu"]))
        initial = np.asarray(initial)
        print(f"E3.1 M10,12 local-start range: xc={initial[:,0].min():.8f}..{initial[:,0].max():.8f} "
              f"nu={initial[:,1].min():.6f}..{initial[:,1].max():.6f}")
        if args.fss_bootstrap:
            print("E3.1 M10,12 raw-realization bootstrap=" + json.dumps(raw_bootstrap_fit(central, args.fss_bootstrap, 271828)))

    for name, widths, window, guess, label in [
        ("sc_dilution_E0p1.h5", [4, 6, 8, 10], (0.41, 0.50), 0.372, "E0.1 constrained"),
        ("sc_dilution_E0p7.h5", [4, 6, 8, 10], (0.28, 0.34), 0.318, "E0.7 crossing window"),
    ]:
        if name in audits:
            r = fit_fss(audits[name], widths, window, 1.12, guess=guess, global_search=True)
            print_fit(label, r)


if __name__ == "__main__":
    main()
