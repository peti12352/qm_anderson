# Handoff - 28 December 2026 (optimized solver)

## Goal

Obtain publication-quality 3D Anderson and quantum site-percolation results,
primarily the BCC `p_q(E)`, with quantified systematics. Correctness takes
priority over speed; new speedups are used to finish the planned production
and validation runs.

## Main new development

The production solver now supports `positive_modes=True` (runner flag
`--positive-modes`). Because the validated Gram-Schmidt QR is
column-sequential, the first `N=M^2` columns of the QR factor evolve
independently of the trailing negative-mode columns. Propagating only those
columns and applying the transfer matrix block-wise as
`[A @ Q_top - Q_bot; Q_top]` is algebraically exact for `gamma_min` and the
positive spectrum.

Validated T4 fixed-key benchmarks:

- SC M=10, E=3.1, p=0.505, L=1000, N=20, k=2: 12.70 s -> 2.29 s, **5.55x**;
  max positive-mode difference `0.0` (bitwise).
- BCC M=11, E=4.13, p=0.48, L=1000, N=20, k=2: 21.33 s -> 5.12 s, **4.16x**;
  max positive-mode difference `0.0` (bitwise).
- CPU tests verify SC and untwisted BCC positive-mode/full equality and HDF5
  round-trip. Positive-mode HDF5 arrays have shape `(N_real, N)`; `gamma_min`
  is index `N-1` and existing loaders/`lambda_M` work unchanged.

Use `--positive-modes` for new production. `make_tmm_fns` defaults to
`positive_modes=False` so old validation scripts and full-spectrum tests keep
their previous behavior. Do not combine `positive_modes=True` with
`qr_method="householder"` for production; Householder is not sequential and
finite-L differences of order a few percent were observed in the test.

## Validated state and current results

- SC TMM matches independent Householder QR at production length; clean
  SC/BCC Bloch limits pass.
- BCC production uses odd, untwisted, time-reversal-preserving widths.
- Archived SC Anderson data give `W_c=16.47965`, `nu=1.57258` with
  literature-motivated `y=2.8`.
- SC Anderson M=10, W=16.54 length check: L=20000
  `Lambda=0.57536192 +/- 0.00093729`; L=50000
  `Lambda=0.57553480 +/- 0.00061706` (+0.030%, paired difference
  `0.000173 +/- 0.000724`). The L=20000 Anderson point is effectively length
  converged for this check.
- SC dilution M=14 pilot at E=3.1, L=20000, N=100, p=0.48..0.54 (two-step QR)
  is complete and pulled locally. Full-QR control at p=0.50:
  `0.50796149 +/- 0.00105583` vs two-step `0.50981520 +/- 0.00099893`
  (nominal -0.36%, ~1.25 combined sigma) — retain as QR systematic.
- Matched SC controls at L=20000/Vabs=1e7: M=8, M=10, and M=12 p=0.50..0.515
  complete and local (see below).
- BCC Anderson M=7,9,11,13 L=20000 complete (M=11 optimized points 603.1 s each,
  4.38x faster than old 2641 s/point; M=13 full-QR control 2588.1 s/point).
  Four-width FSS (y=2.8, N=200): order 2 `W_c=20.7631 +/- 0.0421`,
  `nu=1.5588 +/- 0.0523`, `chi2/dof=0.946` (dof=30); orders 3/4
  `W_c=20.7613/20.7554`, `nu=1.5363/1.5381`
  (`results/bcc_anderson_four_width_production.json`). Compatible with
  literature `W_c=20.85(1)`, `nu=1.61(1)`; much tighter than three-width
  `20.7075 +/- 0.0917`. HDF5 local: M=11
  (`data/bcc_anderson_M11_L20000.h5`, SHA256
  `f9f666d4d76b8db1db3aa348b2a696334febc5cb95a9e1c26e260a45272fb5e8`), M=13
  (`data/bcc_anderson_M13_L20000.h5`, SHA256
  `66e917939b783ea94b5bc62a4b0e43348311aeb74c6d17f0d75a723b646aba18`).
- SC M=8,10,12 matched L=20000/Vabs=1e7 controls complete p=0.50..0.515.
  M=12 values: `0.51203951`, `0.54760137`, `0.58786089`, `0.62683442`
  (+0.16% to +0.62% versus archived L=10000); matched M=10-M=12 crossing
  0.50107 vs 0.50209 archived. HDF5 local
  (`data/sc_dilution_M12_matched_controls.h5`, SHA256
  `6868510fa1523f05d35894996241471b59b42bb009dd8c2752ec4d4c76b8b72b`).
- BCC dilution pilots: E=3.1 has crossings near 0.32 with likely
  percolation-crossover contamination; E=4.13 has one clean crossing near
  0.48193 and is the primary production energy.

## Active and queued GPU work

All processes are `nohup` jobs named `LLM_chaos`; logs are under `results/`.
See `docs/audits/campaign_status.md` for the live queue and PIDs.

### DGX Spark

Runner script: `scripts/run_spark_optimized_campaign.sh`; log:
`results/spark_optimized_campaign.log`. Wrapper PID `3951108`.

1. Completed: BCC Anderson M=11, E=0, L=20000, N=200, batch=50,
   qr_interval=2, `--positive-modes`, W=20.3..21.5. Copied locally;
   checkpoints/manifest/log snapshot in `data/remote_spark/m11_optimized/`.
2. Completed: BCC Anderson M=13, E=0, L=20000, N=200, batch=25,
   qr_interval=1 (full-QR control), `--positive-modes`, W=20.3..21.5; all 9
   points complete; HDF5 copied locally.
3. Active: BCC dilution E=4.13 M=15, L=20000, N=200, batch=10,
   qr_interval=2, `--positive-modes`, p=0.45..0.55; active `LLM_chaos` PID
   `29371` started 23:26 UTC; first point running.

### Tesla T4

Runner script: `scripts/run_x11_optimized_campaign.sh`; log:
`results/x11_optimized_campaign.log`. Wrapper PID started 15:45 UTC:
`1802744`; first `LLM_chaos` child `1802746`.

1. Completed: SC M=12 matched controls, E=3.1, L=20000, N=100, batch=25,
   qr_interval=1, `--positive-modes`, p=0.50..0.515 (HDF5 copied locally).
2. Active: SC M=14 dilution production, E=3.1, L=20000, N=500, batch=25,
   qr_interval=2, `--positive-modes`, 13 points p=0.48..0.54. First point
   p=0.48 complete (`Lambda=0.37819354 +/- 0.00029950`, 12015.4 s = 3.34 h);
   checkpoint p000 saved; remaining 12 points projected ~40 h.
3. Queued: BCC dilution E=4.13 production, M=9,11,13, L=20000, N=500,
   batch=50, qr_interval=2, `--positive-modes`, p=0.45..0.55; starts on T4
   after M=14 production completes (~40 h remaining).

### Preserved local data

Raw HDF5 files are ignored by git but preserved locally under `data/`:
`bcc_anderson_M11_L20000.h5`, `bcc_anderson_M13_L20000.h5`,
`sc_dilution_E3p1_M14_pilot.h5`, `sc_dilution_E3p1_M14_fullqr_check.h5`,
`sc_dilution_M8_matched_controls.h5`, `sc_dilution_M10_matched_controls.h5`,
`sc_dilution_M12_matched_controls.h5`, and checkpoint/log snapshots under
`data/remote_x11/` and `data/remote_spark/` (completed M=11 in
`data/remote_spark/m11_optimized/`; M=13 checkpoints remain on Spark and the
full M=13 HDF5 is local).

## Rough duration estimates

Measured optimized throughput: Spark BCC Anderson M=11 is 603.1 s/point
(10.1 min) versus 2641 s/point before, a 4.38x speedup; T4 SC M=12 matched
full-QR control is 1862-1884 s/point (31 min) versus 6960 s/point before, a
3.7x speedup. SC M=14 two-step positive-mode production measured 12015.4 s
(3.34 h) for the first N=500 point (p=0.48), so the 13-point scan projects
~43 h total. M=13 full-QR control is 2588 s/point (~43 min), giving ~3 h
remaining for its open points; BCC dilution timings should be measured from
the first completed optimized points. No timing benchmark is being run
concurrently with production.

## Analysis commands

```bash
python analysis/analyze_sc_size_convergence.py --bootstrap 200 --output results/sc_size_convergence.json
python analysis/analyze_bcc_pilots.py --bootstrap 300 --output results/bcc_pilot_analysis.json
python analysis/analyze_bcc_dilution.py --input data/bcc_dilution_E4p13_M9M11M13.h5 --input data/bcc_dilution_E4p13_M15.h5 --bootstrap 200 --crossing-bootstrap 200 --output results/bcc_dilution_E4p13_production.json
python analysis/analyze_bcc_anderson.py data/bcc_anderson_M7_L20000.h5 data/bcc_anderson_M9_L20000.h5 data/bcc_anderson_M11_L20000.h5 data/bcc_anderson_M13_L20000.h5 --bootstrap 300 --y 2.8 --orders 2,3,4
python analysis/fss_analysis.py
python analysis/plot_results.py data/sc_benchmark.h5 --widths 4,6,8,10 --window 15 18.5 --guess 16.5 --y 2.8 --order 4 --xlabel "Disorder $W/t$" --xc-label W_c --output figures/validation/sc_anderson
```

Use `src/fss_vp.py`, raw-realization bootstrap, and report the
y/order/window envelope. Do not quote two-width fits. Pull remote HDF5 files
with `python scripts/pull_h5.py HOST REMOTE_PATH LOCAL_PATH` if scp is flaky.
Production scans use `runs/llm_chaos_scan.py`; add `--positive-modes` for new
runs. The helper scripts `scripts/run_spark_optimized_campaign.sh`,
`scripts/run_x11_optimized_campaign.sh`, and
`scripts/run_bcc_dilution_production.sh` already include it.

## Known systematics

- SC vacancy regulator: production Vabs=1e7; M=10 can drift by a few tenths of
  a percent per decade. Matched controls and Vabs=1e8 repeats are required.
- Bar length: L=10000 is not fully converged; production uses L=20000 with
  L=50000 checks. The SC Anderson M=10 length check is now complete.
- Two-step QR: changes gamma_min by ~0.1-0.17% at tested M=7/M=8 points and
  ~0.36% in the M=14 p=0.50 mean vs full QR; repeat selected final points with
  full QR and carry the systematic.
- BCC M=7 is a regulator diagnostic only; precision BCC widths are M=9,11,13,15.
- Do not mix archived SC Vabs=1e6/L=10000 data with production Vabs=1e7/L=20000
  data without the matched-control correction.
- Positive-mode optimization is exact for `auto`/`classical`/`mgs`; do not use
  it with Householder for production.

## Final validation performed

- Fast tests (`-m "not slow"`) 27 passed including new positive-mode and HDF5
  tests; the seven independent-reference slow tests were validated earlier.
- T4 positive-mode benchmarks are recorded in
  `results/optimization_benchmarks_x11/positive_*_L1000.json`.
- Both GPU servers synced to `7a7b64b` and production queues restarted with
  checkpoint reuse verified in logs.
- Active GPU processes appear as `LLM_chaos`; unrelated PID `1157071`
  (`/lsiopy/bin/python3`) on Spark is intentional and untouched.
- Remote repos last synced to `aaf96cc`; later commits (`a915fe3`, `e7f6d17`,
  `a8ddadf`, `94b1dad`, `32d7c87`) are docs/results/analysis only, with no
  production solver changes since `21a09e3`.

## Completion checklist

- [ ] BCC Anderson M=11 and M=13 complete; four-width fit stable under
      y/order/window changes.
- [ ] M=14 SC pilot shows a coherent crossing; production M=14 continues it and
      matched controls complete.
- [ ] BCC E=4.13 production complete at M=9,11,13,15; crossing drift stable.
- [ ] BCC E=3.1 secondary production complete or explicitly reported as
      crossover-limited.
- [ ] Length, regulator, and full-QR repeats complete at largest widths.
- [ ] Raw data pulled locally, SHA-256 manifests saved, all result JSONs
      regenerated from final HDF5 files.
- [ ] Figures regenerated from frozen configurations; uncertainty budget
      includes statistical, length, regulator, QR, size, and model terms.

## Git

Local is on `main`; latest commit at handoff: `32d7c87` (solver optimization
commit `21a09e3`). Server repositories are on `main` at `aaf96cc` (docs-only
difference).
