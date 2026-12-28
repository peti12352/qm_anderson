"""Equivalence checks: block-structured TMM prototype vs current solver.

Run with the local CPU JAX environment on PYTHONPATH, e.g.:

    $env:PYTHONPATH='...\\jax_cpu'; $env:JAX_PLATFORM_NAME='cpu'
    python docs/audits/review_deepseek/validate_block_tmm.py --output ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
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


CASES = [
    # SC production-like dilution, even and odd lengths (odd exercises remainder)
    dict(name="sc_M4_qi1_L1000", lattice="sc", M=4, E=3.1, W=0.0, p=0.505, L=1000, qr_interval=1),
    dict(name="sc_M4_qi1_L1001", lattice="sc", M=4, E=3.1, W=0.0, p=0.505, L=1001, qr_interval=1),
    dict(name="sc_M4_qi2_L1000", lattice="sc", M=4, E=3.1, W=0.0, p=0.505, L=1000, qr_interval=2),
    dict(name="sc_M4_qi2_L1001", lattice="sc", M=4, E=3.1, W=0.0, p=0.505, L=1001, qr_interval=2),
    dict(name="sc_M6_qi1_L1001", lattice="sc", M=6, E=3.1, W=0.0, p=0.505, L=1001, qr_interval=1),
    dict(name="sc_M6_qi2_L1001", lattice="sc", M=6, E=3.1, W=0.0, p=0.505, L=1001, qr_interval=2),
    # BCC untwisted real path (Auto -> classical GS)
    dict(name="bcc_M5_real_qi1_L1001", lattice="bcc", M=5, E=0.0, W=20.0, p=1.0, L=1001, qr_interval=1),
    dict(name="bcc_M5_real_qi2_L1001", lattice="bcc", M=5, E=0.0, W=20.0, p=1.0, L=1001, qr_interval=2),
    dict(name="bcc_M5_dil_qi2_L1001", lattice="bcc", M=5, E=3.1, W=0.0, p=0.8, L=1001, qr_interval=2),
    # BCC twisted complex path (M divisible by 4 -> complex MGS reorthogonalized)
    dict(name="bcc_M4_complex_qi1_L1001", lattice="bcc", M=4, E=3.1, W=0.0, p=0.8, L=1001, qr_interval=1),
    dict(name="bcc_M4_complex_qi2_L1001", lattice="bcc", M=4, E=3.1, W=0.0, p=0.8, L=1001, qr_interval=2),
    # burn-in and explicit non-default absent energy
    dict(name="sc_M4_burn2_qi2_L1002", lattice="sc", M=4, E=3.1, W=0.0, p=0.505, L=1002, qr_interval=2, burn_in=2, absent_energy=1e7),
]


def compare(full_factory, block_factory, case, seed=20261227, batched=False, n_real=1):
    kwargs = dict(
        E=case["E"],
        qr_interval=case["qr_interval"],
        burn_in=case.get("burn_in", 0),
        absent_energy=case.get("absent_energy", 1e6),
    )
    full_pair = full_factory(case["M"], case["lattice"], **kwargs)
    block_pair = block_factory(case["M"], case["lattice"], **kwargs)
    fn_full = full_pair[1] if batched else full_pair[0]
    fn_block = block_pair[1] if batched else block_pair[0]
    if batched:
        keys = jax.random.split(jax.random.PRNGKey(seed), n_real)
        gf = np.asarray(fn_full(keys, case["L"], case["W"], case["p"]).block_until_ready())
        gb = np.asarray(fn_block(keys, case["L"], case["W"], case["p"]).block_until_ready())
        axis = 1
    else:
        key = jax.random.PRNGKey(seed)
        gf = np.asarray(fn_full(key, case["L"], case["W"], case["p"]).block_until_ready())
        gb = np.asarray(fn_block(key, case["L"], case["W"], case["p"]).block_until_ready())
        axis = 0
    n = case["M"] * case["M"]
    g0 = gf if axis == 0 else gf[:, n - 1]
    diff = np.abs(gf - gb)
    max_abs = float(np.max(diff))
    if axis == 0:
        rel_gmin = float(abs(gf[n - 1] - gb[n - 1]) / abs(gf[n - 1]))
        gmin_full = float(gf[n - 1])
        gmin_block = float(gb[n - 1])
    else:
        rel_gmin = float(np.max(np.abs(gf[:, n - 1] - gb[:, n - 1]) / np.abs(gf[:, n - 1])))
        gmin_full = float(np.mean(gf[:, n - 1]))
        gmin_block = float(np.mean(gb[:, n - 1]))
    return dict(
        **case,
        seed=seed,
        batched=batched,
        n_real=n_real if batched else 1,
        max_abs_diff=max_abs,
        rel_gamma_min_diff=rel_gmin,
        gamma_min_full=gmin_full,
        gamma_min_block=gmin_block,
        bitwise_identical=bool(np.array_equal(gf, gb)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()

    rows = []
    for case in CASES:
        t0 = time.time()
        row = compare(make_tmm_fns, make_block_tmm_fns, case, seed=args.seed)
        row["elapsed_seconds"] = time.time() - t0
        rows.append(row)
        print(json.dumps(row), flush=True)

    # BCC column-scaled upper-left variant should be algebraically identical
    for case in [c for c in CASES if c["lattice"] == "bcc"]:
        kwargs = dict(
            E=case["E"],
            qr_interval=case["qr_interval"],
            burn_in=case.get("burn_in", 0),
            absent_energy=case.get("absent_energy", 1e6),
            bcc_column_scale=True,
        )
        full_pair = make_tmm_fns(
            case["M"], case["lattice"], E=case["E"],
            qr_interval=case["qr_interval"],
            burn_in=case.get("burn_in", 0),
            absent_energy=case.get("absent_energy", 1e6),
        )
        block_pair = make_block_tmm_fns(case["M"], case["lattice"], **kwargs)
        key = jax.random.PRNGKey(args.seed)
        gf = np.asarray(full_pair[0](key, case["L"], case["W"], case["p"]).block_until_ready())
        gb = np.asarray(block_pair[0](key, case["L"], case["W"], case["p"]).block_until_ready())
        n = case["M"] * case["M"]
        row = dict(
            **{**case, "name": case["name"] + "_cols"},
            seed=args.seed,
            batched=False,
            n_real=1,
            max_abs_diff=float(np.max(np.abs(gf - gb))),
            rel_gamma_min_diff=float(abs(gf[n - 1] - gb[n - 1]) / abs(gf[n - 1])),
            gamma_min_full=float(gf[n - 1]),
            gamma_min_block=float(gb[n - 1]),
            bitwise_identical=bool(np.array_equal(gf, gb)),
            bcc_column_scale=True,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)

    # One batched (vmap) verification on SC and BCC, both intervals
    for case in [
        dict(name="sc_M4_batched_qi1_L1001", lattice="sc", M=4, E=3.1, W=0.0, p=0.505, L=1001, qr_interval=1),
        dict(name="sc_M4_batched_qi2_L1001", lattice="sc", M=4, E=3.1, W=0.0, p=0.505, L=1001, qr_interval=2),
        dict(name="bcc_M5_batched_qi2_L1001", lattice="bcc", M=5, E=0.0, W=20.0, p=1.0, L=1001, qr_interval=2),
    ]:
        row = compare(make_tmm_fns, make_block_tmm_fns, case, seed=args.seed, batched=True, n_real=2)
        rows.append(row)
        print(json.dumps(row), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"cases": rows}, indent=2))
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
