# Handoff - 29 December 2026

## Goal and acceptance

Publication-quality 3D Anderson and quantum site-percolation results, primarily
the BCC `p_q(E)` mobility edge, with exact FP64 solver arithmetic, quantified
systematics, reproducible checkpoints, and fits that can be turned into figures
later. Correctness precedes speed; no uncontrolled approximation is used.

## Solver correctness and optimizations kept

- Production solver: `src/tmm.py`, `src/lattice.py`, `runs/llm_chaos_scan.py`.
  Use `--positive-modes` with the sequential QR paths `auto`/`classical`/`mgs`.
  The thin QR propagates the first `N=M^2` columns and applies the transfer
  block as `[A Q_top - Q_bot; Q_top]`; it is algebraically exact for
  `gamma_min` and bitwise identical to the dense full-spectrum path on fixed-key
  SC and real untwisted BCC checks. Do not combine it with Householder production.
- Measured positive-mode speedups (fixed-key, bitwise):
  - SC M=10: 5.55x; BCC M=11: 4.16x.
  - Production BCC Anderson M=11: 4.38x versus old full solver.
  - Production BCC Anderson M=13 full-QR positive-mode control: ~43 min/point;
    production BCC dilution M=15 N=200: ~69 min/point (batch 10);
    SC M=14 N=500: ~3.2-3.4 h/point.
- Also kept: two-step QR (`qr_interval<=2`) with full-QR controls and a
  quantified systematic; exact length-prefix reuse (`record_lengths` in
  `make_tmm_fns`, used by `scripts/convergence_scan.py`), bitwise identical to
  separate runs and 1.13-1.21x faster on measured two-length SPARK tests.
- Opt-in common random fields across widths/points (`--key-mode matched`,
  2D field cropped to M x M) with paired bootstrap in
  `analysis/analyze_bcc_dilution.py` and `src/fss_vp.py`. BCC pilot at
  p=0.71 showed ~1.4-1.9x variance reduction for M9-M11/M7-M11 differences
  with no runtime penalty; new fine-grid BCC production uses matched keys.
  Legacy path remains default for checkpoint compatibility.
- Benchmarked and rejected for production: sparse SC roll and FFT BCC transfer
  application (`--transfer-application sparse`) are algebraically exact in unit
  tests but gave ~1.00x GPU speedup and no accuracy advantage; blocked one-pass
  GS and CholeskyQR2 were rejected earlier for instability. Symplectic/
  gamma-min-only/Green's-function alternatives remain research topics, not
  validated drop-in accelerations.
- Interim HDF5 assembly from completed checkpoints:
  `scripts/assemble_checkpoints.py` (does not modify active scans).
- Sweet spot for optimization work: all useful validated improvements are in
  production or available as opt-in tools; further speculative kernel work
  should not displace physics runs.

## Physics results so far

- BCC Anderson E=0, M=7,9,11,13, L=20000, N=200, full four-width VP FSS
  (`results/bcc_anderson_four_width_production.json`): W_c ~20.76, nu ~1.56,
  chi2/dof ~0.95, stable across polynomial orders 2-4. Broadly consistent with
  Eilmes-Fischer-Romer W_c=20.85(1), nu=1.61(1), whose own fit-model spread is
  ~20.75-20.95. Their estimator is the traditional Lambda_M = <1/(M gamma_min)>,
  matching ours; Slevin-Ohtsuki Gamma uses a different averaging.
- SC quantum percolation E=3.1 literature benchmark: p_q=0.50628 (95%
  [0.50606,0.50647]), nu~1.60 (Ujfalusi-Varga 2014). Our archived M8/10/12
  L=10000/Vabs=1e6 data are finite-size pilots (~0.5146); new matched
  L=20000/Vabs=1e7 controls M8/10/12 plus production M14 are the production
  route. Raw adjacent crossings include M8-M10 ~0.482, M10-M12 ~0.501-0.502,
  and matched M12-M14 production ~0.504. Do not mix archived and production
  inputs without quantified shifts.
- BCC quantum percolation E=4.13: no verified literature p_q was found;
  E=4.13/(8t) matches the SC reduced energy E/(6t) but is not a benchmark.
  Pilot M7-M9 crossing ~0.482 was a small-width L=10000 result. The M=15
  L=20000 production scan and extension pilots show the M9-M15 crossing near
  p~0.714, so the old p=0.45..0.55 fine grid was retargeted to p=0.67..0.76.
  Broad p=0.45..0.55 M=15 data and extension pilots are preserved as curve/
  diagnostics; high-p M15 extension points above ~0.85 show numerical loss of
  positivity and are excluded from fits.

## Active GPU work

Both processes use the `LLM_chaos` interpreter name. Logs are in `results/`;
data/checkpoints are ignored by git and preserved on servers/local `data/`.

### DGX Spark

- Finished: BCC Anderson M=11/M=13, BCC dilution E=4.13 M=15 broad p=0.45..0.55,
  M9/M15 extension pilots p=0.60..0.95.
- Completed: BCC dilution E=4.13 M=15 fine production; HDF5 local as
  `data/bcc_dilution_E4.13_M15_production.h5`.
- Completed diagnostics: BCC E=3.1 two-step pilots are not reliable for
  production. M=15 p=0.60 differs by about 6x between full and two-step QR;
  M=9 full-QR controls are 10-20% below the two-step pilot. Existing E=3.1
  two-step files are retained as diagnostics only.
- Active: `scripts/run_spark_fullqr_controls.sh 1488941`, log
  `results/fullqr_controls.log`. Runs full-QR E=3.1 M=9,11,13,15 pilot at
  p=0.50,0.60,0.70,0.80, then full-QR E=4.13 M=13/M=15 controls. BCC E=3.1
  production must use `qr_interval=1`.
- Fixed long queue: `scripts/run_spark_66h_queue.sh 1582796`, log
  `results/spark_66h_queue.log`. After the low-p full-QR pilot it runs
  full-QR E=4.13 M=15 production, full-QR E=3.1 M=15 production, an E=5.5
  all-width pilot, and E=5.5 M=15 production. Estimated >75h including
  current controls.

### Tesla T4

- Completed: SC dilution E=3.1 M=14 production; HDF5 local as
  `data/sc_dilution_E3p1_M14_production.h5`. Matched M8/10/12/14 analysis is in
  `results/sc_matched_M8M10M12M14_production.json`.
- Active: BCC dilution E=4.13 M=9,11,13 fine production, log
  `results/x11_post_m14_bcc.log`. M=9 is complete; M=11 is running.
- Held: the BCC E=3.1 production queue was stopped before launch. The
  two-step pilot is unreliable (see Spark note), so E=3.1 production will be
  queued with `qr_interval=1` after the full-QR pilot identifies the crossing.
- Queued after E=4.13: `scripts/run_x11_e413_fullqr_controls.sh 1827699`,
  log `results/x11_e413_fullqr_controls.log`, for M=9/M=11 full-QR spot checks.
- Fixed long queue: `scripts/run_x11_66h_queue.sh 1853164`, log
  `results/x11_66h_queue.log`. Runs full-QR E=3.1 M=9,11,13 production,
  full-QR E=4.13 M=13 production, an E=5.5 M=9,11,13 pilot, and E=5.5 M=13
  production. Estimated >90h including the current E=4.13 run.

## Analysis and handoff rules

- Pull HDF5 with `python scripts/pull_h5.py HOST REMOTE LOCAL`; for npz or
  other files use `python scripts/pull_file.py HOST REMOTE LOCAL` when scp
  stalls. For partial checkpoints use `scripts/assemble_checkpoints.py
  --allow-missing` on pulled manifest + npz files, then pass the interim HDF5
  explicitly to analyzers.
- Combine BCC fine-grid HDF5 files with
  `analysis/analyze_bcc_dilution.py --input ... --bootstrap 200
  --crossing-bootstrap 200 --output results/bcc_dilution_E4p13_production.json`.
  It rejects duplicate `(M,p)` points, reports crossings, paired bootstrap
  when `key_mode=matched`, and cumulative-width VP FSS.
- SC convergence: `analysis/analyze_sc_size_convergence.py` uses explicit
  `--input` for matched production files; do not auto-include superseded
  pilot/full-QR diagnostics.
- Report raw curves, crossing drift, and y/order/window fit envelopes;
  bootstrap errors are statistical only. Keep bar-length, vacancy-regulator,
  QR-method, estimator, and FSS-model systematics separate.
- Do not write the LaTeX manuscript until the final data are frozen.

## Validation and provenance

- Full fast test suite passes (including new prefix-reuse, sparse-apply,
  matched-key, and paired-bootstrap tests); earlier slow independent-reference
  tests passed and are unaffected by default dense paths.
- Fixed-key checks: positive-mode/dense bitwise equality on SC and BCC;
  prefix reuse bitwise equality for qr_interval=1 and 2; BCC dilution M=9
  positive/dense bitwise equality at L=10000; dense positive-mode operation
  continues to pass clean-lattice and QR agreement checks.
- Benchmarks: `results/optimization_benchmarks_spark/` and
  `results/optimization_benchmarks_x11/`; literature review notes in
  `docs/audits/solver_validation.md`.
- Active code synced to `origin/main` on local, Spark, and T4; no uncommitted
  solver changes. Do not touch Spark `/lsiopy/bin/python3` PID `1157071`.
