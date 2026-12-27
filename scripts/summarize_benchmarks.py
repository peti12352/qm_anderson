"""Summarize TMM benchmark JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    rows = []
    for directory in args.directories:
        for path in sorted(directory.glob("*.json")):
            data = json.loads(path.read_text())
            rows.append((directory.name, path.name, data))
    print(f"{'suite':32s} {'case':36s} {'M':>3s} {'N':>4s} {'qr':>12s} {'k':>2s} {'s':>9s} {'real/s':>8s} {'gamma_mean':>12s}")
    for suite, name, data in rows:
        print(f"{suite:32s} {name:36s} {data['M']:3d} {data['n_real']:4d} "
              f"{data['qr_method']:>12s} {data.get('qr_interval',1):2d} "
              f"{data['best_seconds']:9.3f} {data['realizations_per_second']:8.3f} "
              f"{data['gamma_min_mean']:12.8f}")
    # Group comparable SC M=10 cases and report relative gamma spread.
    groups = {}
    for suite, name, data in rows:
        if data["lattice"] == "sc" and data["M"] == 10:
            groups.setdefault(suite, []).append(data)
    for suite, values in groups.items():
        gammas = np.array([v["gamma_min_mean"] for v in values])
        print(f"{suite}: SC M=10 gamma mean range={gammas.min():.10f}..{gammas.max():.10f}, "
              f"relative spread={(gammas.max()-gammas.min())/gammas.mean():.3e}")


if __name__ == "__main__":
    main()
