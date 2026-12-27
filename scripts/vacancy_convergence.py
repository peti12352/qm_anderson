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

from src.tmm import make_tmm_fns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice", choices=["sc", "bcc"], default="sc")
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--L", type=int, default=10000)
    parser.add_argument("--E", type=float, default=3.1)
    parser.add_argument("--p", type=float, default=0.505)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--vacancies", default="1e5,1e6,1e7,1e8")
    parser.add_argument("--qr-methods", default="auto")
    parser.add_argument("--qr-interval", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    key = jax.random.PRNGKey(args.seed)
    rows = []
    for vacancy in [float(v) for v in args.vacancies.split(",")]:
        for qr_method in args.qr_methods.split(","):
            jax.clear_caches()
            single, _ = make_tmm_fns(
                args.M, args.lattice, E=args.E, absent_energy=vacancy,
                qr_method=qr_method, qr_interval=args.qr_interval,
            )
            gamma = np.asarray(single(key, args.L, 0.0, args.p))
            n = args.M * args.M
            row = {
                "lattice": args.lattice, "M": args.M, "L": args.L, "E": args.E,
                "p": args.p, "vacancy_energy": vacancy, "qr_method": qr_method,
                "qr_interval": args.qr_interval,
                "gamma_min": float(gamma[n - 1]), "gamma_max_negative": float(gamma[n]),
                "pair_residual": float(gamma[n - 1] + gamma[n]),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
