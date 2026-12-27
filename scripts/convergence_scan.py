"""Paired bar-length convergence scans using identical disorder keys."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice", choices=["sc", "bcc"], required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--E", type=float, required=True)
    parser.add_argument("--W", type=float, default=0.0)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--lengths", default="1000,3000,10000")
    parser.add_argument("--n-real", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--qr-interval", type=int, default=1)
    parser.add_argument("--burn-in", type=int, default=0)
    parser.add_argument("--absent-energy", type=float,
                        default=src.config.ABSENT_ENERGY)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.n_real)
    _, batched = make_tmm_fns(
        args.M, args.lattice, E=args.E,
        qr_interval=args.qr_interval, burn_in=args.burn_in,
        absent_energy=args.absent_energy,
    )
    rows = []
    previous = None
    for L in lengths:
        t0 = time.time()
        chunks = [np.asarray(batched(keys[i:i+args.batch_size], L, args.W, args.p).block_until_ready())
                  for i in range(0, args.n_real, args.batch_size)]
        gammas = np.concatenate(chunks)
        lam = 1.0 / (args.M * gammas[:, args.M * args.M - 1])
        row = {
            "lattice": args.lattice, "M": args.M, "E": args.E, "W": args.W, "p": args.p,
            "L": L, "n_real": args.n_real, "absent_energy": args.absent_energy,
            "lambda_mean": float(lam.mean()),
            "lambda_stderr": float(lam.std(ddof=1) / np.sqrt(len(lam))),
            "seconds": float(time.time() - t0),
        }
        if previous is not None:
            row["relative_change_from_previous"] = float(
                abs(row["lambda_mean"] - previous["lambda_mean"]) / abs(previous["lambda_mean"])
            )
            row["paired_mean_difference"] = float(np.mean(lam - previous["_samples"]))
            row["paired_difference_stderr"] = float(np.std(lam - previous["_samples"], ddof=1) / np.sqrt(len(lam)))
        rows.append(row)
        previous = {**row, "_samples": lam}
        print(json.dumps({k: v for k, v in row.items() if k != "_samples"}), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
