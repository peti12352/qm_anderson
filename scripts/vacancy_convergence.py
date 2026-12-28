"""Measure finite-vacancy-energy convergence of the TMM observable."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
import jax
import jax.numpy as jnp

from src.tmm import make_tmm_fns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice", choices=["sc", "bcc"], default="sc")
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--L", type=int, default=10000)
    parser.add_argument("--E", type=float, default=3.1)
    parser.add_argument("--p", type=float, default=0.505)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-real", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--vacancies", default="1e5,1e6,1e7,1e8")
    parser.add_argument("--qr-methods", default="auto")
    parser.add_argument("--qr-interval", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    batch_size = args.batch_size or min(args.n_real, 25)
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.n_real)
    rows = []
    for vacancy in [float(v) for v in args.vacancies.split(",")]:
        for qr_method in args.qr_methods.split(","):
            jax.clear_caches()
            _, batched = make_tmm_fns(
                args.M, args.lattice, E=args.E, absent_energy=vacancy,
                qr_method=qr_method, qr_interval=args.qr_interval,
            )
            chunks = []
            for start in range(0, args.n_real, batch_size):
                chunk_keys = keys[start:start + batch_size]
                valid = len(chunk_keys)
                if valid < batch_size:
                    padding = jax.random.split(chunk_keys[:1], batch_size - valid + 1)[1:]
                    chunk_keys = jnp.concatenate([chunk_keys, padding], axis=0)
                chunk = np.asarray(batched(chunk_keys, args.L, 0.0, args.p).block_until_ready())
                chunks.append(chunk[:valid])
            gamma = np.concatenate(chunks, axis=0)
            n = args.M * args.M
            gm = gamma[:, n - 1]
            gn = gamma[:, n]
            gs = 0.5 * (gm - gn)
            lam = 1.0 / (args.M * gm)
            lam_s = 1.0 / (args.M * gs)
            row = {
                "lattice": args.lattice, "M": args.M, "L": args.L, "E": args.E,
                "p": args.p, "vacancy_energy": vacancy, "qr_method": qr_method,
                "qr_interval": args.qr_interval, "n_real": args.n_real,
                "gamma_min": float(gm.mean()),
                "gamma_min_stderr": float(gm.std(ddof=1) / np.sqrt(len(gm))) if len(gm) > 1 else 0.0,
                "gamma_max_negative": float(gn.mean()),
                "gamma_symmetrized": float(gs.mean()),
                "gamma_symmetrized_stderr": float(gs.std(ddof=1) / np.sqrt(len(gs))) if len(gs) > 1 else 0.0,
                "lambda_mean": float(lam.mean()),
                "lambda_stderr": float(lam.std(ddof=1) / np.sqrt(len(lam))) if len(lam) > 1 else 0.0,
                "lambda_symmetrized": float(lam_s.mean()),
                "lambda_symmetrized_stderr": float(lam_s.std(ddof=1) / np.sqrt(len(lam_s))) if len(lam_s) > 1 else 0.0,
                "pair_residual": float((gm + gn).mean()),
                "max_pair_residual": float(np.max(np.abs(gamma + gamma[:, ::-1]))),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
