#!/usr/bin/env python3
"""Benchmark exact prefix reuse and opt-in sparse transfer application.

This is a validation/benchmark tool, not a production scan.  It uses fixed
legacy keys, FP64, and the positive-mode path.  Results are written as JSON so
speed and numerical differences can be audited before enabling an optimization.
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
import jax
import jax.numpy as jnp

from src.tmm import lambda_M, make_tmm_fns


def _run_batched(batched, keys, L, W, p, batch_size):
    chunks = [
        np.asarray(
            batched(keys[i:i + batch_size], L, W, p).block_until_ready()
        )
        for i in range(0, len(keys), batch_size)
    ]
    return np.concatenate(chunks, axis=0)


def _stats(gammas, M):
    samples = 1.0 / (M * gammas[:, M * M - 1])
    return {
        "lambda_mean": float(np.mean(samples)),
        "lambda_stderr": float(np.std(samples, ddof=1) / np.sqrt(len(samples))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lattice", choices=["sc", "bcc"], required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--E", type=float, required=True)
    parser.add_argument("--W", type=float, default=0.0)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--L", type=int, required=True)
    parser.add_argument("--lengths", default=None,
                        help="comma-separated prefixes for exact reuse benchmark")
    parser.add_argument("--n-real", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--qr-interval", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.batch_size > args.n_real:
        raise ValueError("batch-size must be between 1 and n-real")

    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.n_real)
    report = {
        "config": {
            "lattice": args.lattice, "M": args.M, "E": args.E,
            "W": args.W, "p": args.p, "L": args.L,
            "n_real": args.n_real, "batch_size": args.batch_size,
            "qr_interval": args.qr_interval, "seed": args.seed,
            "positive_modes": True, "dtype": "float64",
        },
        "devices": [str(device) for device in jax.devices()],
    }

    _, dense = make_tmm_fns(
        args.M, args.lattice, E=args.E, qr_interval=args.qr_interval,
        positive_modes=True, transfer_application="dense",
    )
    _run_batched(dense, keys[:args.batch_size], min(args.L, 200), args.W, args.p, args.batch_size)
    t0 = time.time()
    dense_gammas = _run_batched(
        dense, keys, args.L, args.W, args.p, args.batch_size
    )
    dense_seconds = time.time() - t0
    report["dense"] = {
        "seconds": dense_seconds,
        **_stats(dense_gammas, args.M),
    }
    del dense
    jax.clear_caches()

    _, sparse = make_tmm_fns(
        args.M, args.lattice, E=args.E, qr_interval=args.qr_interval,
        positive_modes=True, transfer_application="sparse",
    )
    _run_batched(sparse, keys[:args.batch_size], min(args.L, 200), args.W, args.p, args.batch_size)
    t0 = time.time()
    sparse_gammas = _run_batched(
        sparse, keys, args.L, args.W, args.p, args.batch_size
    )
    sparse_seconds = time.time() - t0
    dense_samples = 1.0 / (args.M * dense_gammas[:, args.M * args.M - 1])
    sparse_samples = 1.0 / (args.M * sparse_gammas[:, args.M * args.M - 1])
    difference = sparse_samples - dense_samples
    report["sparse"] = {
        "seconds": sparse_seconds,
        "speedup": dense_seconds / sparse_seconds,
        **_stats(sparse_gammas, args.M),
        "mean_lambda_difference": float(np.mean(difference)),
        "mean_lambda_difference_stderr": float(
            np.std(difference, ddof=1) / np.sqrt(len(difference))
        ),
        "max_abs_lambda_difference": float(np.max(np.abs(difference))),
    }
    del sparse
    jax.clear_caches()

    if args.lengths:
        lengths = sorted(int(value) for value in args.lengths.split(","))
        if not lengths or lengths[-1] > args.L or len(set(lengths)) != len(lengths):
            raise ValueError("lengths must be unique, nonempty, and no larger than L")
        _, separate = make_tmm_fns(
            args.M, args.lattice, E=args.E, qr_interval=args.qr_interval,
            positive_modes=True, transfer_application="dense",
        )
        separate_seconds = 0.0
        separate_gammas = []
        for length in lengths:
            _run_batched(separate, keys[:args.batch_size], min(length, 200), args.W, args.p, args.batch_size)
            t0 = time.time()
            separate_gammas.append(_run_batched(
                separate, keys, length, args.W, args.p, args.batch_size
            ))
            separate_seconds += time.time() - t0
        del separate
        jax.clear_caches()

        _, shared = make_tmm_fns(
            args.M, args.lattice, E=args.E, qr_interval=args.qr_interval,
            positive_modes=True, transfer_application="dense",
            record_lengths=tuple(lengths),
        )
        shared_keys = keys[:args.batch_size]
        jax.block_until_ready(shared(shared_keys, min(args.L, 200), args.W, args.p))
        t0 = time.time()
        shared_chunks = [
            np.asarray(
                shared(keys[i:i + args.batch_size], args.L, args.W, args.p)[1]
                .block_until_ready()
            )
            for i in range(0, len(keys), args.batch_size)
        ]
        shared_gammas = np.concatenate(shared_chunks, axis=0)
        shared_seconds = time.time() - t0
        max_diff = max(
            float(np.max(np.abs(shared_gammas[:, index, :] - separate_gammas[index])))
            for index in range(len(lengths))
        )
        report["prefix_reuse"] = {
            "lengths": lengths,
            "separate_seconds": separate_seconds,
            "shared_seconds": shared_seconds,
            "speedup": separate_seconds / shared_seconds,
            "max_abs_gamma_difference": max_diff,
            "bitwise_identical": max_diff == 0.0,
        }
        del shared
        jax.clear_caches()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
