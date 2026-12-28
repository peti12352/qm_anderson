"""Benchmark one full vs block-structured TMM variant in isolation.

Set JAX_COMPILATION_CACHE_DIR to a fresh directory before running to measure
clean compilation.  Example:

    $env:PYTHONPATH='...\\jax_cpu'; $env:JAX_PLATFORM_NAME='cpu'
    python docs/audits/review_deepseek/benchmark_block_tmm.py \
      --variant block --lattice sc --M 8 --L 100 --n-real 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import src.config  # noqa: F401
import jax
import numpy as np

from src.tmm import make_tmm_fns
from docs.audits.review_deepseek.block_tmm_prototype import make_block_tmm_fns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["full", "block", "block_scaled"], required=True)
    parser.add_argument("--lattice", choices=["sc", "bcc"], default="sc")
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--E", type=float, default=3.1)
    parser.add_argument("--W", type=float, default=0.0)
    parser.add_argument("--p", type=float, default=0.505)
    parser.add_argument("--L", type=int, default=100)
    parser.add_argument("--n-real", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--qr-method", default="auto")
    parser.add_argument("--qr-interval", type=int, default=1)
    parser.add_argument("--burn-in", type=int, default=0)
    parser.add_argument("--absent-energy", type=float, default=1e6)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.n_real)
    if args.variant == "full":
        _, batched = make_tmm_fns(
            args.M, args.lattice, E=args.E, qr_method=args.qr_method,
            qr_interval=args.qr_interval, burn_in=args.burn_in,
            absent_energy=args.absent_energy,
        )
    else:
        _, batched = make_block_tmm_fns(
            args.M, args.lattice, E=args.E, qr_method=args.qr_method,
            qr_interval=args.qr_interval, burn_in=args.burn_in,
            absent_energy=args.absent_energy,
            bcc_column_scale=(args.variant == "block_scaled"),
        )

    print(
        f"Compiling {args.variant} {args.lattice} M={args.M} dim={2*args.M*args.M} "
        f"L={args.L} batch={args.n_real} qr={args.qr_method} "
        f"interval={args.qr_interval} burn={args.burn_in}",
        flush=True,
    )
    t0 = time.time()
    compiled = batched.lower(keys, args.L, args.W, args.p).compile()
    compile_seconds = time.time() - t0
    print(f"compile_seconds={compile_seconds:.4f}", flush=True)

    row = dict(
        variant=args.variant,
        lattice=args.lattice,
        M=args.M,
        E=args.E,
        W=args.W,
        p=args.p,
        L=args.L,
        n_real=args.n_real,
        qr_method=args.qr_method,
        qr_interval=args.qr_interval,
        burn_in=args.burn_in,
        absent_energy=args.absent_energy,
        compile_seconds=float(compile_seconds),
        jax_version=jax.__version__,
        devices=[str(d) for d in jax.devices()],
    )

    if not args.compile_only:
        t0 = time.time()
        gamma = np.asarray(compiled(keys, args.L, args.W, args.p).block_until_ready())
        first_execute_seconds = time.time() - t0
        times = []
        for _ in range(args.repeats):
            t0 = time.time()
            gamma = np.asarray(compiled(keys, args.L, args.W, args.p).block_until_ready())
            times.append(time.time() - t0)
        best = float(min(times))
        n = args.M * args.M
        row.update(
            first_execute_seconds=float(first_execute_seconds),
            times_seconds=[float(t) for t in times],
            best_seconds=best,
            seconds_per_slice_per_realization=best / (args.L * args.n_real),
            gamma_min_mean=float(np.mean(gamma[:, n - 1])),
            gamma_min_stderr=float(np.std(gamma[:, n - 1]) / np.sqrt(args.n_real)),
            gamma_first=float(gamma[0, n - 1]),
        )
    try:
        mem = compiled.memory_analysis()
        if mem is not None:
            row["memory_analysis"] = {
                "temp_size_in_bytes": int(getattr(mem, "temp_size_in_bytes", 0)),
                "argument_size_in_bytes": int(getattr(mem, "argument_size_in_bytes", 0)),
                "output_size_in_bytes": int(getattr(mem, "output_size_in_bytes", 0)),
                "alias_size_in_bytes": int(getattr(mem, "alias_size_in_bytes", 0)),
            }
    except Exception:
        pass

    print(json.dumps(row, indent=2), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
