#!/usr/bin/env python3
"""Assemble completed per-point checkpoints into an interim HDF5 file.

The production runner writes its final HDF5 only after every requested point.
This utility preserves the same raw realization arrays and metadata for
interim analysis without modifying or restarting the active scan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
from src.io_utils import save_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--M", type=int, default=None,
                        help="width to assemble (default: the only manifest width)")
    parser.add_argument("--allow-missing", action="store_true",
                        help="skip manifest entries whose checkpoints are not local yet")
    args = parser.parse_args()

    manifest_path = args.checkpoint_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    widths = [int(M) for M in manifest["M_list"]]
    if args.M is not None:
        if args.M not in widths:
            raise ValueError(f"M={args.M} is absent from {manifest_path}")
        M = args.M
    else:
        if len(widths) != 1:
            raise ValueError("manifest has multiple widths; pass --M explicitly")
        M = widths[0]

    positive_modes = bool(manifest.get("positive_modes", False))
    spectrum_dim = M * M if positive_modes else 2 * M * M
    points: dict[float, np.ndarray] = {}
    for item in manifest.get("completed", []):
        if int(item["M"]) != M:
            continue
        x = float(item["x"])
        if x in points:
            raise ValueError(f"duplicate completed point M={M}, p/W={x}")
        path = args.checkpoint_dir / Path(item["checkpoint"]).name
        if not path.exists() and args.allow_missing:
            continue
        with np.load(path) as data:
            if "config_hash" not in data:
                raise ValueError(f"{path}: missing config_hash")
            gammas = data["gammas"]
        expected_shape = (int(manifest["n_real"]), spectrum_dim)
        if gammas.shape != expected_shape:
            raise ValueError(f"{path}: shape {gammas.shape}, expected {expected_shape}")
        if not np.all(np.isfinite(gammas)):
            raise ValueError(f"{path}: nonfinite spectra")
        points[x] = gammas

    if not points:
        raise ValueError("no completed checkpoints for the selected width")
    x_values = sorted(points)
    metadata = {
        key: manifest[key]
        for key in (
            "lattice", "E", "t", "L", "n_real", "seed",
            "batch_size", "qr_method", "qr_interval", "burn_in",
            "absent_energy", "positive_modes", "code_commit", "host",
            "started_utc", "transfer_application", "key_mode",
            "matched_max_width",
        )
        if key in manifest
    }
    metadata["run_type"] = manifest.get("run_type", manifest.get("mode", "unknown"))
    metadata["spectrum_columns"] = "M^2" if positive_modes else "2*M^2"
    metadata["assembly"] = "interim_checkpoint_assembly"
    metadata["source_manifest"] = str(manifest_path)
    if manifest.get("mode") == "anderson":
        metadata["P"] = 1.0
    else:
        metadata["W"] = 0.0
    save_run(args.output, [M], x_values, {M: points}, metadata)
    print(f"Wrote {args.output} with {len(points)} completed points for M={M}")


if __name__ == "__main__":
    main()
