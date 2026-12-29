#!/usr/bin/env python3
"""Pilot common-random-field variance reduction across transverse widths."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
import jax

from src.tmm import make_tmm_fns


def _keys(base_key, M, index, n_real, mode):
    if mode == "matched":
        return jax.random.split(base_key, n_real)
    point_key = jax.random.fold_in(jax.random.fold_in(base_key, M), index)
    return jax.random.split(point_key, n_real)


def _run(batched, keys, L, W, p, batch_size):
    chunks = [
        np.asarray(
            batched(keys[i:i + batch_size], L, W, p).block_until_ready()
        )
        for i in range(0, len(keys), batch_size)
    ]
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lattice", choices=["sc", "bcc"], required=True)
    parser.add_argument("--M", type=int, nargs="+", required=True)
    parser.add_argument("--E", type=float, required=True)
    parser.add_argument("--W", type=float, default=0.0)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--L", type=int, default=5000)
    parser.add_argument("--n-real", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--qr-interval", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--matched-max-width", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.batch_size > args.n_real:
        raise ValueError("batch-size must be between 1 and n-real")
    if args.matched_max_width < max(args.M):
        raise ValueError("matched-max-width must cover the largest width")

    base_key = jax.random.PRNGKey(args.seed)
    report = {
        "config": vars(args) | {"output": str(args.output)},
        "devices": [str(device) for device in jax.devices()],
        "runs": {},
        "pairs": {},
    }
    samples = {"legacy": {}, "matched": {}}
    for mode in ("legacy", "matched"):
        for M in args.M:
            _, batched = make_tmm_fns(
                M, args.lattice, E=args.E, qr_interval=args.qr_interval,
                positive_modes=True, key_mode=mode,
                matched_max_width=args.matched_max_width,
            )
            keys = _keys(base_key, M, 0, args.n_real, mode)
            _run(batched, keys[:args.batch_size], min(args.L, 200), args.W, args.p, args.batch_size)
            t0 = time.time()
            gammas = _run(batched, keys, args.L, args.W, args.p, args.batch_size)
            elapsed = time.time() - t0
            lam = 1.0 / (M * gammas[:, M * M - 1])
            samples[mode][M] = lam
            report["runs"][f"{mode}_M{M}"] = {
                "seconds": elapsed,
                "lambda_mean": float(np.mean(lam)),
                "lambda_stderr": float(np.std(lam, ddof=1) / np.sqrt(len(lam))),
            }
            del batched
            jax.clear_caches()

    for m1, m2 in itertools.combinations(args.M, 2):
        legacy_diff = samples["legacy"][m1] - samples["legacy"][m2]
        matched_diff = samples["matched"][m1] - samples["matched"][m2]
        legacy_var = float(np.var(legacy_diff, ddof=1))
        matched_var = float(np.var(matched_diff, ddof=1))
        report["pairs"][f"M{m1}_M{m2}"] = {
            "legacy_difference_mean": float(np.mean(legacy_diff)),
            "legacy_difference_stderr": float(np.std(legacy_diff, ddof=1) / np.sqrt(len(legacy_diff))),
            "matched_difference_mean": float(np.mean(matched_diff)),
            "matched_difference_stderr": float(np.std(matched_diff, ddof=1) / np.sqrt(len(matched_diff))),
            "variance_ratio_legacy_over_matched": legacy_var / matched_var,
            "stderr_ratio_legacy_over_matched": float(np.sqrt(legacy_var / matched_var)),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
