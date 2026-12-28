"""Run a reproducible local-CPU benchmark suite for full vs block TMM.

Each variant is launched in a fresh Python process with an isolated JAX
compilation cache so compile_seconds is not contaminated by disk-cache hits.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
BENCH = Path(__file__).resolve().parent / "benchmark_block_tmm.py"
CACHE_ROOT = Path(r"C:\Users\grego\AppData\Local\Temp\opencode\block_bench_caches")
CACHE_ROOT.mkdir(parents=True, exist_ok=True)


def run_case(case: dict) -> dict:
    rows = []
    variants = case["variants"]
    for variant in variants:
        cache = Path(tempfile.mkdtemp(prefix=f"{variant}_", dir=str(CACHE_ROOT)))
        out = cache / "result.json"
        env = os.environ.copy()
        env["JAX_PLATFORM_NAME"] = "cpu"
        env["JAX_COMPILATION_CACHE_DIR"] = str(cache / "jaxcache")
        env.setdefault("PYTHONPATH", r"C:\Users\grego\AppData\Local\Temp\opencode\jax_cpu")
        cmd = [
            sys.executable, str(BENCH),
            "--variant", variant,
            "--lattice", case["lattice"],
            "--M", str(case["M"]),
            "--E", str(case["E"]),
            "--W", str(case["W"]),
            "--p", str(case["p"]),
            "--L", str(case["L"]),
            "--n-real", str(case["n_real"]),
            "--repeats", str(case.get("repeats", 2)),
            "--qr-interval", str(case["qr_interval"]),
            "--absent-energy", str(case.get("absent_energy", 1e7)),
            "--output", str(out),
        ]
        print(f"[{case['name']}] {variant} ...", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise RuntimeError(f"failed: {case['name']} {variant}")
        row = json.loads(out.read_text())
        row["case"] = case["name"]
        rows.append(row)
        print(
            f"[{case['name']}] {variant}: compile={row['compile_seconds']:.3f}s "
            f"best={row['best_seconds']:.3f}s "
            f"per_slice_real={row['seconds_per_slice_per_realization']:.6g}",
            flush=True,
        )
        # Remove temp cache directory after reading result.
        shutil.rmtree(cache, ignore_errors=True)
    return rows


def main() -> None:
    out_path = Path(sys.argv[1])
    cases = []
    # SC dilution production-like settings (E=3.1, Vabs=1e7, p=0.505)
    sc_lengths = {8: 100, 10: 50, 12: 20, 14: 10}
    for M, L in sc_lengths.items():
        for qi in (1, 2):
            cases.append(dict(
                name=f"sc_M{M}_qi{qi}", lattice="sc", M=M, E=3.1, W=0.0,
                p=0.505, L=L, n_real=4, qr_interval=qi,
                variants=["full", "block"], absent_energy=1e7,
            ))
    # BCC Anderson production-like settings (E=0, W=20, p=1)
    bcc_cases = [
        (7, 20, 1), (7, 20, 2),
        (9, 20, 1), (9, 20, 2),
        (11, 10, 1), (11, 10, 2),
        (13, 10, 1), (13, 10, 2),
    ]
    for M, L, qi in bcc_cases:
        cases.append(dict(
            name=f"bcc_M{M}_qi{qi}", lattice="bcc", M=M, E=0.0, W=20.0,
            p=1.0, L=L, n_real=4, qr_interval=qi,
            variants=["full", "block", "block_scaled"], absent_energy=1e7,
        ))

    all_rows = []
    t0 = time.time()
    for case in cases:
        all_rows.extend(run_case(case))
    payload = {"total_seconds": time.time() - t0, "runs": all_rows}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out_path} ({len(all_rows)} runs, {payload['total_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
