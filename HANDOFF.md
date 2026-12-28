# Handoff - 28 December 2026

## Goal

Obtain publication-quality 3D Anderson and quantum site-percolation results, with the primary new measurement `p_q(E)` on BCC. Correctness and quantified systematics take priority over speed.

## Validated state

- SC TMM matches independent Householder QR at production length; clean SC/BCC Bloch limits pass.
- BCC production uses odd, untwisted, time-reversal-preserving widths.
- Archived SC Anderson data give `W_c=16.47965`, `nu=1.57258` with literature-motivated `y=2.8`.
- Archived SC dilution M=8,10,12 are pilot data only. M=4,6 are excluded from precision because the vacancy regulator is not converged.
- BCC Anderson M=7,9 production at L=20000 is complete, but two-width FSS is not identifiable. M=11,13 are queued.
- BCC dilution pilots: E=3.1 has crossings near 0.32 and likely percolation-crossover contamination; E=4.13 has one clean crossing at 0.48193 and is the primary production energy.

## Active and queued GPU work

All processes are `nohup` jobs named `LLM_chaos`. Do not kill them unless a log shows a real failure. Active PIDs at handoff: Spark `3410427`; T4 `1783921`.

### DGX Spark

1. Active: SC M=14 dilution pilot, E=3.1, L=20000, N=100, batch=25, two-step QR, Vabs=1e7.
   - Log: `results/sc_dilution_M14_pilot_k2_final.log`
   - Warmup completed in 18.8 s; the first full point takes roughly hours.
2. BCC Anderson M=11, L=20000, N=200.
3. BCC Anderson M=13, L=20000, N=200, full QR.
4. SC M=14 production, L=20000, N=500, 13 p points.
5. BCC dilution M=15, E=4.13, L=20000, N=200, p=0.45-0.55.

### Tesla T4

1. Active: SC Anderson M=10 length check, W=16.54, L=20000,50000, N=100.
2. SC M=10 vacancy-regulator ensemble check, Vabs=1e6,1e7,1e8, auto and Householder QR.
3. SC M=14 full-QR checks at p=0.48,0.50,0.54.
3. Matched SC M=8,10,12 controls at L=20000, Vabs=1e7.
4. BCC dilution E=4.13 production, M=9,11,13, L=20000, N=500, p=0.45-0.55.
5. BCC dilution E=3.1 secondary production, M=9,11,13, L=20000, N=500, p=0.28-0.40.

The T4 campaign log is `results/t4_campaign.log`; individual production scripts are in `scripts/run_t4_campaign.sh` and `scripts/run_bcc_dilution_production.sh`.

## Rough duration estimates

- SC M=14 pilot: about 1.9 h per point; roughly 14 h for seven points.
- BCC Anderson M=11/M=13: roughly 1-2 days combined on Spark.
- SC M=14 production: about 5 days at N=500.
- BCC M=15 E=4.13: several days at N=200.
- T4 validation block (Anderson length, regulator, full-QR, matched controls): roughly 1 day.
- BCC dilution production on T4: likely 1-2 weeks depending on width and final grid.

These are scaling estimates from measured M=9/M=10 runtimes, not guarantees.

## Analysis commands

```bash
python analysis/analyze_sc_size_convergence.py --bootstrap 200 --output results/sc_size_convergence.json
python analysis/analyze_bcc_pilots.py --bootstrap 300 --output results/bcc_pilot_analysis.json
python analysis/analyze_bcc_anderson.py data/bcc_anderson_M7_L20000.h5 data/bcc_anderson_M9_L20000.h5 data/bcc_anderson_M11_L20000.h5 data/bcc_anderson_M13_L20000.h5 --bootstrap 300 --y 2.8 --orders 2,3,4
python analysis/fss_analysis.py
python analysis/plot_results.py data/sc_benchmark.h5 --widths 4,6,8,10 --window 15 18.5 --guess 16.5 --y 2.8 --order 4 --xlabel "Disorder $W/t$" --xc-label W_c --output figures/validation/sc_anderson
```

Use `src/fss_vp.py`, raw-realization bootstrap, and report the y/order/window envelope. Do not quote two-width fits. Pull remote HDF5 files with `python scripts/pull_h5.py HOST REMOTE_PATH LOCAL_PATH` if scp is flaky.

## Known systematics

- SC vacancy regulator: production Vabs=1e7; M=10 can drift by a few tenths of a percent per decade. Matched controls and Vabs=1e8 repeats are required.
- Bar length: L=10000 is not fully converged; production uses L=20000 with L=50000 checks.
- Two-step QR: about 0.1-0.17% numerical difference in tested cases; full-QR repeats are queued.
- BCC M=7 is a regulator diagnostic only; precision BCC widths are M=9,11,13,15.
- Do not mix archived SC Vabs=1e6/L=10000 data with production Vabs=1e7/L=20000 data without the matched-control correction.

## Final validation performed

- 24 fast tests pass; the seven independent solver-reference tests also pass.
- Both server repositories are synced to `main`.
- Active GPU processes appear as `LLM_chaos`; the old LLM worker is not running.
- Spark and T4 have sufficient free disk space.
- Active jobs and all downstream queue wrappers were verified.
- Raw pilot/benchmark HDF5 files and result JSONs are preserved locally and on the servers.

## Completion checklist

- [ ] M=14 pilot shows a coherent crossing and acceptable QR/regulator diagnostics.
- [ ] BCC Anderson M=11,13 complete; four-width fit is stable under y/order/window changes.
- [ ] BCC E=4.13 production complete at M=9,11,13,15; crossing drift is stable.
- [ ] BCC E=3.1 secondary production complete or explicitly reported as crossover-limited.
- [ ] Length, regulator, and full-QR repeats complete at the largest widths.
- [ ] Raw data pulled locally, SHA-256 manifests saved, and all result JSONs regenerated from final HDF5 files.
- [ ] Figures regenerated from frozen fit configurations; raw and corrected collapses both shown.
- [ ] Final uncertainty budget includes statistical, length, regulator, QR, size, and model terms.

## Git

Local and both server repositories are on `main`. Latest commit at handoff: `e824825`.
