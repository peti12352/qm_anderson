"""Run paired full/block CPU comparisons in fresh processes and aggregate."""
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
BENCH = Path(__file__).resolve().parent / "benchmark_compare.py"
CACHE_ROOT = Path(r"C:\Users\grego\AppData\Local\Temp\opencode\block_compare_caches")
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

CASES = [
    # SC qi=1/2 across widths
    dict(lattice="sc", M=8, L=200, n_real=2, qr_interval=1, repeats=6),
    dict(lattice="sc", M=8, L=200, n_real=2, qr_interval=2, repeats=8),
    dict(lattice="sc", M=10, L=50, n_real=4, qr_interval=1, repeats=6),
    dict(lattice="sc", M=10, L=50, n_real=4, qr_interval=2, repeats=8),
    dict(lattice="sc", M=12, L=20, n_real=4, qr_interval=1, repeats=6),
    dict(lattice="sc", M=12, L=20, n_real=4, qr_interval=2, repeats=8),
    dict(lattice="sc", M=14, L=10, n_real=4, qr_interval=1, repeats=6),
    dict(lattice="sc", M=14, L=10, n_real=4, qr_interval=2, repeats=8),
    # M14 with production batch-size 25, short L
    dict(lattice="sc", M=14, L=4, n_real=25, qr_interval=1, repeats=4),
    dict(lattice="sc", M=14, L=4, n_real=25, qr_interval=2, repeats=5),
    # BCC real production-like path (full, block, block_scaled)
    dict(lattice="bcc", M=7, L=50, n_real=4, qr_interval=1, variants="full,block,block_scaled", repeats=6),
    dict(lattice="bcc", M=7, L=50, n_real=4, qr_interval=2, variants="full,block,block_scaled", repeats=8),
    dict(lattice="bcc", M=9, L=20, n_real=4, qr_interval=1, variants="full,block,block_scaled", repeats=6),
    dict(lattice="bcc", M=9, L=20, n_real=4, qr_interval=2, variants="full,block,block_scaled", repeats=8),
    dict(lattice="bcc", M=11, L=10, n_real=4, qr_interval=1, variants="full,block,block_scaled", repeats=6),
    dict(lattice="bcc", M=11, L=10, n_real=4, qr_interval=2, variants="full,block,block_scaled", repeats=8),
    dict(lattice="bcc", M=13, L=10, n_real=4, qr_interval=1, variants="full,block,block_scaled", repeats=6),
    dict(lattice="bcc", M=13, L=10, n_real=4, qr_interval=2, variants="full,block,block_scaled", repeats=8),
]


def main() -> None:
    out_path = Path(sys.argv[1])
    results = []
    t0 = time.time()
    for case in CASES:
        cache = Path(tempfile.mkdtemp(prefix="cmp_", dir=str(CACHE_ROOT)))
        out = cache / "result.json"
        env = os.environ.copy()
        env["JAX_PLATFORM_NAME"] = "cpu"
        env["JAX_COMPILATION_CACHE_DIR"] = str(cache / "jaxcache")
        env.setdefault("PYTHONPATH", r"C:\Users\grego\AppData\Local\Temp\opencode\jax_cpu")
        cmd = [
            sys.executable, str(BENCH),
            "--lattice", case["lattice"], "--M", str(case["M"]),
            "--L", str(case["L"]), "--n-real", str(case["n_real"]),
            "--qr-interval", str(case["qr_interval"]),
            "--repeats", str(case["repeats"]),
            "--variants", case.get("variants", "full,block"),
            "--absent-energy", "1e7",
            "--output", str(out),
        ]
        print(f"running {case} ...", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise RuntimeError("compare failed")
        row = json.loads(out.read_text())
        results.append(row)
        vinfo = row["variants"]
        base = vinfo["full"]
        parts = [f"full={base['median_seconds']:.4f}s(c={base['compile_seconds']:.2f})"]
        for v, d in vinfo.items():
            if v == "full":
                continue
            parts.append(
                f"{v}={d['median_seconds']:.4f}s(c={d['compile_seconds']:.2f}) "
                f"speedup={d['speedup_vs_full_median']:.3f}x "
                f"red={d['runtime_reduction_pct_median']:.1f}%"
            )
        print("  " + " | ".join(parts), flush=True)
        shutil.rmtree(cache, ignore_errors=True)
    payload = {"total_seconds": time.time() - t0, "cases": results}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
