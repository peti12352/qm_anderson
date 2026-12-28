"""Paired, alternating-order CPU comparison of full vs block TMM variants."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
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
    p = argparse.ArgumentParser()
    p.add_argument("--lattice", choices=["sc", "bcc"], required=True)
    p.add_argument("--M", type=int, required=True)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--n-real", type=int, default=4)
    p.add_argument("--qr-interval", type=int, default=1)
    p.add_argument("--E", type=float, default=None)
    p.add_argument("--W", type=float, default=None)
    p.add_argument("--p", type=float, default=None)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--absent-energy", type=float, default=1e7)
    p.add_argument("--variants", default="full,block")
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    E = a.E if a.E is not None else (0.0 if a.lattice == "bcc" else 3.1)
    W = a.W if a.W is not None else (20.0 if a.lattice == "bcc" else 0.0)
    prob = a.p if a.p is not None else (1.0 if a.lattice == "bcc" else 0.505)
    keys = jax.random.split(jax.random.PRNGKey(a.seed), a.n_real)
    variants = a.variants.split(",")
    compiled = {}
    info = {}
    for variant in variants:
        if variant == "full":
            _, fn = make_tmm_fns(
                a.M, a.lattice, E=E, qr_interval=a.qr_interval,
                absent_energy=a.absent_energy,
            )
        else:
            _, fn = make_block_tmm_fns(
                a.M, a.lattice, E=E, qr_interval=a.qr_interval,
                absent_energy=a.absent_energy,
                bcc_column_scale=(variant == "block_scaled"),
            )
        t0 = time.time()
        comp = fn.lower(keys, a.L, W, prob).compile()
        ctime = time.time() - t0
        compiled[variant] = comp
        info[variant] = {"compile_seconds": ctime}
        try:
            mem = comp.memory_analysis()
            if mem is not None:
                info[variant]["temp_bytes"] = int(mem.temp_size_in_bytes)
        except Exception:
            pass

    # Warm all.
    for variant in variants:
        compiled[variant](keys, a.L, W, prob).block_until_ready()

    times = {v: [] for v in variants}
    # Alternate forward/reverse order each repeat.
    for rep in range(a.repeats):
        order = variants if rep % 2 == 0 else list(reversed(variants))
        for variant in order:
            t0 = time.time()
            out = compiled[variant](keys, a.L, W, prob).block_until_ready()
            times[variant].append(time.time() - t0)

    base = "full"
    rows = {}
    for v in variants:
        ts = times[v]
        rows[v] = {
            **info[v],
            "times_seconds": ts,
            "median_seconds": float(statistics.median(ts)),
            "min_seconds": float(min(ts)),
            "max_seconds": float(max(ts)),
            "median_per_slice_real": float(statistics.median(ts) / (a.L * a.n_real)),
        }
    # Paired ratios relative to full using median times.
    for v in variants:
        if v != base:
            rows[v]["speedup_vs_full_median"] = (
                rows[base]["median_seconds"] / rows[v]["median_seconds"]
            )
            rows[v]["runtime_reduction_pct_median"] = 100.0 * (
                1.0 - rows[v]["median_seconds"] / rows[base]["median_seconds"]
            )
    payload = {
        "case": f"{a.lattice}_M{a.M}_qi{a.qr_interval}_L{a.L}_b{a.n_real}",
        "lattice": a.lattice, "M": a.M, "E": E, "W": W, "p": prob,
        "L": a.L, "n_real": a.n_real, "qr_interval": a.qr_interval,
        "absent_energy": a.absent_energy, "repeats": a.repeats,
        "variants": rows,
        "jax_version": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
    }
    text = json.dumps(payload, indent=2)
    print(text, flush=True)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)


if __name__ == "__main__":
    main()
