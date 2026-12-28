"""Benchmark and validate the integrated positive-mode TMM path.

Compares ``make_tmm_fns(positive_modes=True)`` against the full-spectrum solver
with identical PRNG keys.  The production sequential QR paths should give
bitwise-identical positive Lyapunov exponents while saving about 4-5.5x wall
time on GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
import jax

from src.tmm import make_tmm_fns


def _timed(fn, keys, L, W, p, repeats):
    times = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = np.asarray(fn(keys, L, W, p).block_until_ready())
        times.append(time.perf_counter() - t0)
    return out, times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice", choices=["sc", "bcc"], default="sc")
    parser.add_argument("--M", type=int, default=10)
    parser.add_argument("--E", type=float, default=3.1)
    parser.add_argument("--W", type=float, default=0.0)
    parser.add_argument("--p", type=float, default=0.505)
    parser.add_argument("--L", type=int, default=1000)
    parser.add_argument("--n-real", type=int, default=20)
    parser.add_argument("--qr-method", default="auto")
    parser.add_argument("--qr-interval", type=int, default=2)
    parser.add_argument("--burn-in", type=int, default=0)
    parser.add_argument("--absent-energy", type=float, default=1e7)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    N = args.M * args.M
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.n_real)
    warm_L = min(args.L, max(20, 2 * args.qr_interval))

    common = dict(
        E=args.E, qr_method=args.qr_method, qr_interval=args.qr_interval,
        burn_in=args.burn_in, absent_energy=args.absent_energy,
    )
    _, full_batched = make_tmm_fns(args.M, args.lattice, **common)
    _, thin_batched = make_tmm_fns(
        args.M, args.lattice, positive_modes=True, **common
    )

    t0 = time.perf_counter()
    full_batched(keys, warm_L, args.W, args.p).block_until_ready()
    full_compile = time.perf_counter() - t0
    full, full_times = _timed(
        full_batched, keys, args.L, args.W, args.p, args.repeats
    )

    t0 = time.perf_counter()
    thin_batched(keys, warm_L, args.W, args.p).block_until_ready()
    thin_compile = time.perf_counter() - t0
    thin, thin_times = _timed(
        thin_batched, keys, args.L, args.W, args.p, args.repeats
    )

    assert full.shape == (args.n_real, 2 * N), full.shape
    assert thin.shape == (args.n_real, N), thin.shape
    abs_diff = np.abs(full[:, :N] - thin)
    rel_diff = abs_diff / np.maximum(np.abs(full[:, :N]), 1e-300)
    result = {
        "lattice": args.lattice, "M": args.M, "E": args.E,
        "W": args.W, "p": args.p, "L": args.L, "n_real": args.n_real,
        "qr_method": args.qr_method, "qr_interval": args.qr_interval,
        "burn_in": args.burn_in, "absent_energy": args.absent_energy,
        "full_compile_seconds": full_compile,
        "thin_compile_seconds": thin_compile,
        "full_times_seconds": full_times,
        "thin_times_seconds": thin_times,
        "full_best_seconds": min(full_times),
        "thin_best_seconds": min(thin_times),
        "speedup": min(full_times) / min(thin_times),
        "max_positive_abs_diff": float(np.max(abs_diff)),
        "max_positive_rel_diff": float(np.max(rel_diff)),
        "gamma_min_max_rel_diff": float(np.max(
            np.abs(full[:, N - 1] - thin[:, -1]) / np.abs(full[:, N - 1])
        )),
        "bitwise_positive_equal": bool(np.array_equal(full[:, :N], thin)),
        "gamma_min_sha256": hashlib.sha256(
            thin[:, -1].tobytes()
        ).hexdigest(),
        "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
