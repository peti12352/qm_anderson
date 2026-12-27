"""Benchmark the TMM kernel without changing the physics being measured.

Reports warmed execution time, throughput, and a gamma checksum so that
optimizations can be compared against the same disorder realizations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
import jax

from src.tmm import make_tmm_fns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice", choices=["sc", "bcc"], default="sc")
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--E", type=float, default=3.1)
    parser.add_argument("--W", type=float, default=0.0)
    parser.add_argument("--p", type=float, default=0.505)
    parser.add_argument("--L", type=int, default=1000)
    parser.add_argument("--n-real", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--qr-method", default="auto")
    parser.add_argument("--qr-interval", type=int, default=1)
    parser.add_argument("--burn-in", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.n_real)
    _, batched = make_tmm_fns(
        args.M, args.lattice, E=args.E, qr_method=args.qr_method,
        qr_interval=args.qr_interval, burn_in=args.burn_in,
    )
    print(f"Compiling {args.lattice} M={args.M} dim={2*args.M**2} "
          f"L={args.L} batch={args.n_real} qr={args.qr_method} "
          f"interval={args.qr_interval} burn={args.burn_in}", flush=True)
    t0 = time.time()
    warm = np.asarray(batched(keys, args.L, args.W, args.p).block_until_ready())
    compile_seconds = time.time() - t0
    times = []
    gamma = warm
    for _ in range(args.repeats):
        t0 = time.time()
        gamma = np.asarray(batched(keys, args.L, args.W, args.p).block_until_ready())
        times.append(time.time() - t0)
    n = args.M * args.M
    row = {
        "lattice": args.lattice, "M": args.M, "E": args.E, "W": args.W, "p": args.p,
        "L": args.L, "n_real": args.n_real, "qr_method": args.qr_method,
        "qr_interval": args.qr_interval, "burn_in": args.burn_in,
        "compile_seconds": float(compile_seconds),
        "times_seconds": [float(t) for t in times],
        "best_seconds": float(min(times)),
        "realizations_per_second": float(args.n_real / min(times)),
        "gamma_min_mean": float(np.mean(gamma[:, n - 1])),
        "gamma_min_stderr": float(np.std(gamma[:, n - 1]) / np.sqrt(args.n_real)),
        "gamma_sha256": hashlib.sha256(gamma.tobytes()).hexdigest(),
        "jax_version": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
    }
    print(json.dumps(row, indent=2), flush=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
