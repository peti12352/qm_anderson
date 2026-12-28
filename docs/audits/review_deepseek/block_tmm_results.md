# Block-structured TMM prototype: results and assessment

Date: 2026-12-28

## Scope and deliverables

Standalone prototype and integration patch under `docs/audits/review_deepseek/` only. No shared production file was modified by this work.

- `block_tmm_prototype.py`: block TMM using `T @ Q = [A @ Q0 - Q1; Q0]` with unchanged QR/GS routines, accumulation, burn-in, remainder handling, and key derivation.
- `block_tmm.patch`: minimal patch adding `make_upper_left_fn` to `src/lattice.py` and switching `src/tmm.py` to block transfer application, including `qr_interval > 1`, remainder slices, and BCC column-scaled `A`.
- `validate_block_tmm.py` + `block_tmm_equivalent_results.json`: equivalence checks against `src.tmm.make_tmm_fns`.
- `benchmark_block_tmm.py`, `benchmark_compare.py`, `benchmark_suite.py`, `compare_suite.py` + JSON results: CPU compile/runtime, FLOP/byte/memory, and HLO measurements.

All measurements used local CPU JAX `0.12.2` (`JAX_PLATFORM_NAME=cpu`) on a 2-core/4-thread i3 with 8 GB RAM. No GPU benchmark was run because active `LLM_chaos` jobs occupied both remote GPUs; those jobs were left untouched.

## Equivalence

Identical PRNG keys and solver settings were used for the current full-matrix solver and the prototype.

| Case group | Settings | Result |
|---|---|---|
| SC M=4,6 | `qr_interval=1,2`, `L=1000/1001`, dilution `p=0.505`, `absent_energy=1e7`, burn-in case | Bitwise identical (`max_abs_diff=0`, `rel_gamma_min_diff=0`) |
| Real BCC M=5 | Anderson and dilution, `qr_interval=1,2`, odd `L=1001`, batched `vmap` | Bitwise identical |
| Real BCC M=5, column-scaled `A` | Same as above | Bitwise identical |
| Twisted complex BCC M=4 | `qr_interval=1`, `L=1001` | Not bitwise: `max_abs_diff=1.63e-5`, `rel_gamma_min_diff=4.46e-11` |
| Twisted complex BCC M=4 | `qr_interval=2`, `L=1001` | Not bitwise: `max_abs_diff=3.74e-2`, `rel_gamma_min_diff=1.35e-6` |
| Twisted complex BCC M=4, column-scaled `A` | Same as above | Same negligible deviations as unscaled block |

Additional complex BCC `L=2001` spot checks gave `rel_gamma_min_diff=6.22e-12` (`qi=1`) and `3.37e-6` (`qi=2`). The complex non-bitwise differences come from different floating-point contraction/accumulation order; the production SC and untwisted odd-M BCC paths are bitwise identical. Of the 20 JSON rows, 16 are bitwise identical and the 4 non-bitwise rows are the twisted complex cases.

`git apply --check --verbose docs/audits/review_deepseek/block_tmm.patch` passes. Applying the patch to a temporary checkout and running 12 single-realization validation cases (SC/BCC, both intervals, complex BCC, burn-in, `absent_energy=1e7`) matched the prototype `gamma_min` exactly (`max_rel=0.0`). `pytest` is not installed in the local Python environment, so the repository test suite was not run.

## Deterministic work reduction

XLA `cost_analysis()` on SC M=14, batch=4, `L=10`:

| Setting | FLOPs (full -> block) | Reduction | Bytes accessed (full -> block) | Reduction |
|---|---:|---:|---:|---:|
| `qr_interval=1` | 485,651,072 -> 124,502,232 | 3.90x fewer | 77,891,112 -> 63,139,336 | 18.9% |
| `qr_interval=2` | 1,453,716,992 -> 370,308,960 | 3.92x fewer | 176,993,600 -> 144,109,440 | 18.6% |

Compiled workspace (`memory_analysis().temp_size_in_bytes`):

- SC M=14, batch=25, `qi=1`: 124,283,744 -> 107,995,344 bytes (13.1% lower).
- SC M=14, batch=4, `qi=1`: 20,955,168 -> 17,574,544 bytes (16.1% lower).
- SC M=14, batch=4, `qi=2`: 25,873,664 -> 20,034,400 bytes (22.6% lower).

Compiled HLO at M=14, batch=25:

- `qi=1`: full 1,688 lines / ~208.0k chars vs block 1,666 lines / ~205.7k chars.
- `qi=2`: full 3,897 lines / ~523.6k chars vs block 3,835 lines / ~516.1k chars.
- The QR scan/while structure is unchanged; only the transfer matmul/fusion portion shrinks.

## CPU compile time and runtime

Fresh-process compile times were 0.7-1.7 s for both variants across all tested widths/batches, with no systematic block advantage. Examples at M=14: `qi=1`, batch=25: 0.97 s (full) vs 0.91 s (block); `qi=2`, batch=25: 1.67 s vs 1.55 s; batch=4: 0.83/0.85 s (`qi=1`) and 1.20/1.18 s (`qi=2`). Differences are comparable to run-to-run noise, and CPU HLO compilation is not the production bottleneck.

Paired alternating-order CPU runtime comparisons are in `block_tmm_paired_results.json`. Each cell shows median speedup over full, with min-time speedup in parentheses. Absolute times are medians for the full solver.

| Case | Full median | Variant median (speedup; min-based) |
|---|---:|---|
| SC M=8 qi=1 L=200 b=2 | 0.4138 s | block 1.078x (1.110x) |
| SC M=8 qi=2 L=200 b=2 | 0.2421 s | block 1.226x (1.163x) |
| SC M=10 qi=1 L=50 b=4 | 0.8559 s | block 1.060x (1.044x) |
| SC M=10 qi=2 L=50 b=4 | 0.4801 s | block 1.104x (1.081x) |
| SC M=12 qi=1 L=20 b=4 | 0.8201 s | block 1.025x (1.003x) |
| SC M=12 qi=2 L=20 b=4 | 0.4292 s | block 1.098x (1.095x) |
| SC M=14 qi=1 L=10 b=4 | 1.1195 s | block 1.019x (1.040x) |
| SC M=14 qi=2 L=10 b=4 | 0.5661 s | block 1.079x (1.135x) |
| SC M=14 qi=1 L=4 b=25 | 11.6223 s | block 1.049x (1.017x) |
| SC M=14 qi=2 L=4 b=25 | 5.7764 s | block 1.033x (1.018x) |
| BCC M=7 qi=1 L=50 b=4 | 0.1033 s | block 1.124x (1.180x); scaled 1.142x (1.168x) |
| BCC M=7 qi=2 L=50 b=4 | 0.0600 s | block 1.206x (1.212x); scaled 1.259x (1.286x) |
| BCC M=9 qi=1 L=20 b=4 | 0.2287 s | block 1.011x (1.011x); scaled 1.022x (1.048x) |
| BCC M=9 qi=2 L=20 b=4 | 0.1226 s | block 0.953x (1.034x); scaled 0.937x (1.062x) |
| BCC M=11 qi=1 L=10 b=4 | 0.3142 s | block 1.078x (1.021x); scaled 1.097x (1.030x) |
| BCC M=11 qi=2 L=10 b=4 | 0.1656 s | block 1.071x (1.100x); scaled 1.146x (1.150x) |
| BCC M=13 qi=1 L=10 b=4 | 0.8845 s | block 0.916x (1.031x); scaled 0.892x (1.014x) |
| BCC M=13 qi=2 L=10 b=4 | 0.4686 s | block 1.105x (1.045x); scaled 1.122x (1.100x) |

CPU timing was noisy on the 2-core machine (10-37% run-to-run variation), so small median regressions such as BCC M=9/13 qi=1 are not reliable; deterministic FLOP/byte/memory counts and most paired runs support a modest benefit. `block_scaled` (column-scaled BCC upper-left block) was generally the best BCC variant.

## M14 bottleneck assessment

- The block prototype cuts transfer-matmul FLOPs by ~3.9x and workspace/traffic by roughly 13-23%, but the QR/orthogonalization scan dominates both runtime and the compiled graph. HLO size falls by only ~1-2%, and M=14 CPU runtime improves only ~2-5% (`qi=1`) and ~3-8% (`qi=2`) in most paired tests.
- Therefore **this does not remove the M14 compilation/runtime bottleneck**. It is a modest, low-risk optimization, not a fix for the QR-dominated graph/runtime. A meaningful M14 fix would need to reduce QR cost or graph complexity (or adjust batching/checkpointing), not just the transfer-matrix product.
- The campaign note of ">2h compilation" should be treated cautiously: read-only inspection of Spark PID `3328126` showed 100% CPU and ~95% GPU utilization with the log still at `M=14: compiling batch=25, dim=392`, indicating active execution/progress rather than a pure compile stall. Prior Spark benchmark JSON also has `compile_seconds` only ~0.6-1.5 s above `best_seconds` (e.g. M=10 batch=100: 90.49 s vs 89.72 s), consistent with `compile_seconds` including first warm execution. No intervention was made on either active GPU job.
- No GPU timing claim is made because Spark and x11 were busy. Any GPU speedup is unmeasured; the QR-dominated structure implies it will also be limited.

## Recommendation

Do not integrate this as the solution to the M14 bottleneck. The patch is clean and low-risk (bitwise identical on production SC and real untwisted BCC; only tiny non-bitwise differences on non-production twisted complex BCC), and it reduces FLOPs and memory with modest runtime gains. If further optimization work is useful, integrate it as an optional secondary improvement after running the repository pytest suite and, ideally, one brief GPU timing check when the GPUs are idle.
