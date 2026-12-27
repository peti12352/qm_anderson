"""Compare QR implementations at the production bar length.

This is a numerical validation tool, not a production simulation.  It uses
one fixed disorder realization per case and compares the smallest positive
Lyapunov exponent and the +/- pair residual across L.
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

from src.tmm import make_tmm_fns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", default="1000,3000,10000")
    parser.add_argument("--output", default="results/solver_length_validation.json")
    args = parser.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    cases = [
        ("sc_dilution_M6", "sc", 6, 3.1, 0.0, 0.50),
        ("sc_dilution_M8", "sc", 8, 3.1, 0.0, 0.505),
        ("bcc_dilution_M6", "bcc", 6, 3.1, 0.0, 0.80),
    ]
    rows = []
    for name, lattice, M, E, W, p in cases:
        key = jax.random.PRNGKey(20261227 + M)
        methods = ("classical", "auto", "householder") if lattice == "sc" else ("auto", "householder")
        values = {}
        for method in methods:
            single, _ = make_tmm_fns(M, lattice, E=E, qr_method=method)
            for L in lengths:
                t0 = time.time()
                gamma = np.asarray(single(key, L, W, p))
                n = M * M
                pair_residual = float(np.max(np.abs(gamma[:n] + gamma[n:][::-1])))
                row = {
                    "case": name, "lattice": lattice, "M": M, "E": E, "W": W, "p": p,
                    "L": L, "qr_method": method,
                    "gamma_min": float(gamma[n - 1]),
                    "lambda_M": float(1.0 / (M * gamma[n - 1])),
                    "max_pair_residual": pair_residual,
                    "seconds": float(time.time() - t0),
                }
                rows.append(row)
                values[(method, L)] = row
                print(json.dumps(row), flush=True)
        for L in lengths:
            reference = values[("householder", L)]
            for method in methods:
                if method == "householder":
                    continue
                row = values[(method, L)]
                row["relative_gamma_difference_from_householder"] = float(
                    abs(row["gamma_min"] - reference["gamma_min"]) / abs(reference["gamma_min"])
                )
                print(
                    f"SUMMARY {name} L={L} {method}: "
                    f"rel.diff={row['relative_gamma_difference_from_householder']:.3e}",
                    flush=True,
                )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"jax_version": jax.__version__, "rows": rows}, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
