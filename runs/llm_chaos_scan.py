"""Production TMM scans with deterministic keys and per-point checkpoints.

The process should be launched through the ``LLM_chaos`` interpreter symlink
created in the virtual environment so GPU process lists use the requested
neutral name.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
import jax
import jax.numpy as jnp

from src.io_utils import save_run
from src.tmm import lambda_M, make_tmm_fns


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _code_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _config_hash(args: argparse.Namespace, M: int, x_index: int) -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for relative in ("src/config.py", "src/lattice.py", "src/tmm.py"):
        digest.update((root / relative).read_bytes())
    payload = {
        "lattice": args.lattice, "mode": args.mode, "M": M, "x_index": x_index,
        "E": args.E, "L": args.L, "W": args.W, "p": args.p,
        "n_real": args.n_real, "batch_size": args.batch_size,
        "seed": args.seed, "qr_method": args.qr_method, "t": 1.0,
        "qr_interval": args.qr_interval, "burn_in": args.burn_in,
        "absent_energy": args.absent_energy,
        "positive_modes": bool(args.positive_modes),
        "grid": _grid(args),
    }
    if args.transfer_application != "dense":
        payload["transfer_application"] = args.transfer_application
    if args.key_mode != "legacy":
        payload["key_mode"] = args.key_mode
        payload["matched_max_width"] = args.matched_max_width
    digest.update(json.dumps(payload, sort_keys=True).encode())
    return digest.hexdigest()


def _grid(args: argparse.Namespace) -> list[float]:
    if args.values:
        values = [float(v) for v in args.values.split(",")]
    else:
        if args.minimum is None or args.maximum is None or args.n_values is None:
            raise ValueError("provide --values or all of --minimum/--maximum/--n-values")
        values = list(np.linspace(args.minimum, args.maximum, args.n_values))
    if not values or not np.all(np.isfinite(values)):
        raise ValueError("parameter grid must be nonempty and finite")
    return sorted(set(values))


def _realization_keys(base_key, M: int, index: int, count: int, key_mode: str):
    if key_mode == "matched":
        return jax.random.split(base_key, count)
    point_key = jax.random.fold_in(jax.random.fold_in(base_key, M), index)
    return jax.random.split(point_key, count)


def _checkpoint_path(args: argparse.Namespace, M: int, index: int) -> Path:
    tag = "W" if args.mode == "anderson" else "p"
    return args.checkpoint_dir / f"{args.lattice}_{args.mode}_M{M}_L{args.L}_{tag}{index:03d}.npz"


def _load_checkpoint(path: Path, expected_hash: str, n_real: int, dim: int):
    if not path.exists():
        return None
    with np.load(path) as data:
        if "config_hash" not in data or str(data["config_hash"]) != expected_hash:
            raise RuntimeError(f"Checkpoint configuration mismatch: {path}")
        gammas = data["gammas"]
    if gammas.shape != (n_real, dim):
        raise RuntimeError(f"Checkpoint shape mismatch: {path}: {gammas.shape}")
    return gammas


def _save_checkpoint(path: Path, gammas: np.ndarray, config_hash: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, gammas=gammas, config_hash=config_hash)
    os.replace(temporary, path)


def _write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(manifest, indent=2))
    os.replace(temporary, path)


def _numerical_summary(gammas: np.ndarray, n: int, positive_modes: bool) -> dict:
    summary = {
        "spectrum_mode": "positive_modes" if positive_modes else "full",
        "nonfinite_gamma_count": int(np.sum(~np.isfinite(gammas))),
        "nonfinite_gamma_min_count": int(np.sum(~np.isfinite(gammas[:, n - 1]))),
    }
    if positive_modes:
        summary.update({
            "gamma_min_pair_residual_median": None,
            "gamma_min_pair_residual_max": None,
            "fraction_gamma_min_pair_residual_gt_5e3": None,
            "max_finite_pair_residual": None,
        })
        return summary
    pair_residual = gammas[:, :n] + gammas[:, n:][:, ::-1]
    summary.update({
        "gamma_min_pair_residual_median": float(np.median(np.abs(pair_residual[:, -1]))),
        "gamma_min_pair_residual_max": float(np.max(np.abs(pair_residual[:, -1]))),
        "fraction_gamma_min_pair_residual_gt_5e3": float(np.mean(np.abs(pair_residual[:, -1]) > 5e-3)),
        "max_finite_pair_residual": float(np.max(np.abs(pair_residual[np.isfinite(pair_residual)]))) if np.any(np.isfinite(pair_residual)) else None,
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice", choices=["sc", "bcc"], required=True)
    parser.add_argument("--mode", choices=["dilution", "anderson"], required=True)
    parser.add_argument("--M", required=True, help="comma-separated transverse widths")
    parser.add_argument("--E", type=float, default=3.1)
    parser.add_argument("--L", type=int, default=10000)
    parser.add_argument("--n-real", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--qr-method", choices=["auto", "classical", "mgs", "householder"], default="auto")
    parser.add_argument("--qr-interval", type=int, default=1)
    parser.add_argument("--burn-in", type=int, default=0)
    parser.add_argument("--absent-energy", type=float, default=1e7,
                        help="vacancy regulator for dilution; validated production value is 1e7")
    parser.add_argument("--positive-modes", action="store_true",
                        help="propagate only the N positive Lyapunov modes (exact for production QR paths)")
    parser.add_argument("--transfer-application", choices=["dense", "sparse"], default="dense",
                        help="dense matrix multiply or exact sparse/FFT transfer application")
    parser.add_argument("--key-mode", choices=["legacy", "matched"], default="legacy",
                        help="legacy independent streams or common 2D random fields across widths/points")
    parser.add_argument("--matched-max-width", type=int, default=32,
                        help="square field size used to crop matched random fields")
    parser.add_argument("--values", default=None, help="comma-separated p or W grid")
    parser.add_argument("--minimum", type=float, default=None)
    parser.add_argument("--maximum", type=float, default=None)
    parser.add_argument("--n-values", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--max-points", type=int, default=None, help="smoke-test limit")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.mode == "anderson":
        args.W, args.p = None, 1.0
    else:
        args.W, args.p = 0.0, None
    widths = [int(m) for m in args.M.split(",")]
    if args.matched_max_width < max(widths):
        raise ValueError("matched-max-width must be at least the largest width")
    values = _grid(args)
    if args.batch_size < 1 or args.batch_size > args.n_real:
        raise ValueError("batch-size must be between 1 and n-real")
    if args.L < 1 or args.n_real < 1:
        raise ValueError("L and n-real must be positive")
    if args.burn_in >= args.L:
        raise ValueError("burn-in must be smaller than L")
    if args.burn_in % args.qr_interval != 0:
        raise ValueError("burn-in must be a multiple of qr-interval")

    plan = []
    for M in widths:
        for index, x in enumerate(values):
            plan.append((M, index, x))
    if args.max_points is not None:
        plan = plan[:args.max_points]
    print(f"LLM_chaos plan: {args.lattice} {args.mode} M={widths} "
          f"x={values} L={args.L} N={args.n_real} batch={args.batch_size}", flush=True)
    if args.dry_run:
        for item in plan:
            print(item, flush=True)
        return

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.checkpoint_dir / "manifest.json"
    manifest = {
        "started_utc": _utc_now(), "host": socket.gethostname(),
        "platform": platform.platform(), "code_commit": _code_commit(),
        "jax_version": jax.__version__, "devices": [str(d) for d in jax.devices()],
        "lattice": args.lattice, "mode": args.mode, "M_list": widths,
        "x_values": values, "E": args.E, "L": args.L, "n_real": args.n_real,
        "batch_size": args.batch_size, "seed": args.seed,
        "qr_method": args.qr_method, "qr_interval": args.qr_interval,
        "burn_in": args.burn_in, "absent_energy": args.absent_energy,
        "positive_modes": bool(args.positive_modes),
        "transfer_application": args.transfer_application,
        "key_mode": args.key_mode,
        "matched_max_width": args.matched_max_width,
        "output": str(args.output),
        "completed": [],
    }
    _write_manifest(manifest_path, manifest)

    all_gammas: dict[int, dict[float, np.ndarray]] = {M: {} for M in widths}
    active_widths = sorted({M for M, _, _ in plan})
    run_t0 = time.time()
    for M in active_widths:
        _, batched = make_tmm_fns(
            M, args.lattice, E=args.E, qr_method=args.qr_method,
            qr_interval=args.qr_interval, burn_in=args.burn_in,
            absent_energy=args.absent_energy,
            positive_modes=args.positive_modes,
            transfer_application=args.transfer_application,
            key_mode=args.key_mode, matched_max_width=args.matched_max_width,
        )
        base_key = jax.random.PRNGKey(args.seed)

        # Compile once at the production batch size; discard the warmup result.
        first_M, first_index, first_x = next(item for item in plan if item[0] == M)
        first_keys = _realization_keys(
            base_key, first_M, first_index, args.batch_size, args.key_mode
        )
        warm_W = first_x if args.mode == "anderson" else 0.0
        warm_p = 1.0 if args.mode == "anderson" else first_x
        print(f"M={M}: compiling batch={args.batch_size}, dim={2*M*M}", flush=True)
        # L is dynamic in the compiled kernel.  A short warmup compiles the
        # same executable without paying for a full discarded production run.
        warm_L = min(args.L, 200)
        warm_t0 = time.time()
        _ = batched(first_keys, warm_L, warm_W, warm_p).block_until_ready()
        print(f"M={M}: warmup complete in {time.time() - warm_t0:.1f}s", flush=True)

        for current_M, index, current_x in plan:
            if current_M != M:
                continue
            path = _checkpoint_path(args, M, index)
            point_hash = _config_hash(args, M, index)
            spectrum_dim = M * M if args.positive_modes else 2 * M * M
            gammas = _load_checkpoint(path, point_hash, args.n_real, spectrum_dim)
            numerical = None
            if gammas is not None:
                print(f"M={M} x={current_x:.8g}: loaded checkpoint", flush=True)
            else:
                point_keys = _realization_keys(
                    base_key, M, index, args.n_real, args.key_mode
                )
                chunks = []
                t0 = time.time()
                W = current_x if args.mode == "anderson" else 0.0
                p = 1.0 if args.mode == "anderson" else current_x
                for start in range(0, args.n_real, args.batch_size):
                    chunk_keys = point_keys[start:start + args.batch_size]
                    valid = len(chunk_keys)
                    if valid < args.batch_size:
                        # Keep the compiled batch shape fixed.  Padding keys are
                        # discarded and never enter the saved realization array.
                        padding = jnp.repeat(chunk_keys[:1], args.batch_size - valid, axis=0)
                        chunk_keys = jnp.concatenate([chunk_keys, padding], axis=0)
                    chunk = np.asarray(batched(chunk_keys, args.L, W, p).block_until_ready())
                    chunks.append(chunk[:valid])
                gammas = np.concatenate(chunks, axis=0)
                _save_checkpoint(path, gammas, point_hash)
                elapsed = time.time() - t0
                mean, stderr = lambda_M(jnp.asarray(gammas), M)
                n = M * M
                numerical = _numerical_summary(gammas, n, args.positive_modes)
                pair_max = numerical["max_finite_pair_residual"]
                pair_text = f"{pair_max:.2e}" if pair_max is not None else "n/a"
                print(f"M={M} x={current_x:.8g}: Lambda={mean:.8f} +/- {stderr:.8f} "
                      f"({elapsed:.1f}s; nonfinite={numerical['nonfinite_gamma_count']}; "
                      f"pair_max={pair_text})", flush=True)
            if numerical is None:
                n = M * M
                numerical = _numerical_summary(gammas, n, args.positive_modes)
            all_gammas[M][current_x] = gammas
            manifest["completed"].append({"M": M, "x_index": index, "x": current_x,
                                           "utc": _utc_now(), "checkpoint": str(path),
                                           "numerical": numerical})
            _write_manifest(manifest_path, manifest)

        del batched
        jax.clear_caches()

    manifest["finished_utc"] = _utc_now()
    manifest["wall_seconds"] = float(time.time() - run_t0)
    _write_manifest(manifest_path, manifest)

    # Include every requested width/grid entry in the HDF5 file.  Missing
    # entries can only occur for an intentionally truncated --max-points run.
    complete_M = [M for M in widths if len(all_gammas[M]) == len(values)]
    complete_values = values if len(complete_M) == len(widths) else sorted(
        {x for M in complete_M for x in all_gammas[M]}
    )
    if not complete_M:
        print("No complete width to assemble; checkpoints and manifest were saved.", flush=True)
        return
    temporary_output = args.output.with_suffix(".tmp.h5")
    metadata = {
        "lattice": args.lattice, "E": args.E, "t": 1.0, "L": args.L,
        "n_real": args.n_real, "run_type": args.mode, "seed": args.seed,
        "batch_size": args.batch_size, "qr_method": args.qr_method,
        "qr_interval": args.qr_interval, "burn_in": args.burn_in,
        "absent_energy": args.absent_energy,
        "positive_modes": bool(args.positive_modes),
        "transfer_application": args.transfer_application,
        "key_mode": args.key_mode,
        "matched_max_width": args.matched_max_width,
        "spectrum_columns": "M^2" if args.positive_modes else "2*M^2",
        "code_commit": manifest["code_commit"], "host": manifest["host"],
        "config_hash": _config_hash(args, complete_M[0], 0),
        "started_utc": manifest["started_utc"], "finished_utc": manifest["finished_utc"],
    }
    if args.mode == "anderson":
        metadata["P"] = 1.0
    else:
        metadata["W"] = 0.0
    save_run(temporary_output, complete_M, complete_values, all_gammas, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary_output, args.output)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
