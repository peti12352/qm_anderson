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
    parser.add_argument("--positive-modes", action="store_true",
                        help="propagate only positive modes (exact for production QR paths)")
    parser.add_argument("--transfer-application", choices=["dense", "sparse"], default="dense")
    parser.add_argument("--key-mode", choices=["legacy", "matched"], default="legacy")
    parser.add_argument("--matched-max-width", type=int, default=32)
    parser.add_argument("--absent-energy", type=float,
                        default=src.config.ABSENT_ENERGY)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    lengths = sorted(int(x) for x in args.lengths.split(","))
    if not lengths or len(set(lengths)) != len(lengths):
        raise ValueError("lengths must be nonempty and unique")
    if lengths[0] <= args.burn_in:
        raise ValueError("all lengths must exceed burn-in")
    if args.batch_size < 1 or args.batch_size > args.n_real:
        raise ValueError("batch-size must be between 1 and n-real")
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.n_real)
    _, batched = make_tmm_fns(
        args.M, args.lattice, E=args.E,
        qr_interval=args.qr_interval, burn_in=args.burn_in,
        absent_energy=args.absent_energy, positive_modes=args.positive_modes,
        record_lengths=tuple(lengths), transfer_application=args.transfer_application,
        key_mode=args.key_mode, matched_max_width=args.matched_max_width,
    )
    t0 = time.time()
    recorded_chunks = [
        np.asarray(
            batched(keys[i:i+args.batch_size], lengths[-1], args.W, args.p)[1]
            .block_until_ready()
        )
        for i in range(0, args.n_real, args.batch_size)
    ]
    recorded = np.concatenate(recorded_chunks, axis=0)
    elapsed = float(time.time() - t0)
    rows = []
    previous = None
    for index, L in enumerate(lengths):
        gammas = recorded[:, index, :]
        lam = 1.0 / (args.M * gammas[:, args.M * args.M - 1])
        row = {
            "lattice": args.lattice, "M": args.M, "E": args.E, "W": args.W, "p": args.p,
            "L": L, "n_real": args.n_real, "absent_energy": args.absent_energy,
            "positive_modes": bool(args.positive_modes),
            "transfer_application": args.transfer_application,
            "key_mode": args.key_mode,
            "matched_max_width": args.matched_max_width,
            "lambda_mean": float(lam.mean()),
            "lambda_stderr": float(lam.std(ddof=1) / np.sqrt(len(lam))),
            "seconds": elapsed,
            "timing_scope": "shared_prefix_to_max_length",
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
