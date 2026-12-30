# GPU campaign status

Updated 2026-12-29 ~16:10 UTC. All GPU processes are launched through the
`LLM_chaos` interpreter symlink. Raw HDF5/checkpoints are preserved locally and
on servers; see `HANDOFF.md` for analysis rules.

## Optimization status

- Production uses `--positive-modes` (bitwise exact vs full positive modes on
  SC/BCC fixed keys; 4.16-5.55x fixed-key speedups, ~4.38x in BCC M=11
  production).
- Exact length-prefix reuse is integrated in `src/tmm.py` and used by
  `scripts/convergence_scan.py`; SPARK two-length tests gave 1.13-1.21x speedup
  with `max_abs_gamma_difference=0.0` for qr_interval=1 and 2.
- Common 2D random fields (`--key-mode matched`) and paired bootstrap are
  integrated and validated. BCC p=0.71 pilot with M=7,9,11 gave 1.4-1.9x
  variance reduction for M9-M11/M7-M11 differences, no runtime penalty.
- Sparse SC/FFT BCC transfer application is algebraically exact in unit tests
  but measured ~1.00x on GPU and is rejected for production.

## DGX Spark (`spark`)

- Completed: BCC Anderson M=11, M=13; BCC dilution E=4.13 M=15 broad
  p=0.45..0.55 (N=200); M9/M15 extension pilots p=0.60..0.95 (N=50).
- Completed: BCC dilution E=4.13 M=15 fine production, p=0.67..0.76;
  HDF5 local as `data/bcc_dilution_E4.13_M15_production.h5`.
- Active: full-QR BCC E=3.1 all-width pilot M=9,11,13,15, N=50,
  p=0.50,0.60,0.70,0.80, followed by full-QR E=4.13 M=13/M=15 controls.
  Log `results/fullqr_controls.log`. This was prompted by a large M=15 E=3.1
  two-step/full-QR discrepancy at p=0.60; E=3.1 production must use full QR.
- Fixed long queue: `scripts/run_spark_66h_queue.sh 1582796`, log
  `results/spark_66h_queue.log`; >75h estimated including current controls.
- Data-driven retarget: M9-M15 pilot crossing is near p=0.714; the old
  p=0.45..0.55 fine grid was therefore superseded for production. Points above
  p~0.85 in the M15 extension pilot show loss of positivity and are excluded.

## Tesla T4 (`x11`)

- Completed: SC dilution E=3.1 M=14 production; HDF5 local as
  `data/sc_dilution_E3p1_M14_production.h5`. Matched M8/10/12/14 analysis gives
  raw M12-M14 crossing ~0.5036 and finite-size VP constraint ~0.5112;
  see `results/sc_matched_M8M10M12M14_production.json`.
- Active: BCC dilution E=4.13 M=9,11,13 fine production. M=9 is complete;
  M=11 is running. Log `results/x11_post_m14_bcc.log`.
- Held: BCC E=3.1 production queue was stopped before launch. The
  two-step pilot is unreliable (see Spark note), so E=3.1 production will use
  `qr_interval=1`.
- Queued after E=4.13: `scripts/run_x11_e413_fullqr_controls.sh 1827699`,
  log `results/x11_e413_fullqr_controls.log`, for M=9/M=11 full-QR spot checks.
- Fixed long queue: `scripts/run_x11_66h_queue.sh 1853164`, log
  `results/x11_66h_queue.log`; >90h estimated including the current E=4.13 run.

## Local preserved HDF5

- BCC Anderson M=7,9,11,13 L=20000; four-width report
  `results/bcc_anderson_four_width_production.json`.
- SC matched L=20000/Vabs=1e7 controls M=8,10,12; SC M=14 pilot,
  full-QR check, and interim production checkpoints in
  `data/remote_x11/m14_production/` (p=0.48..0.505).
- BCC dilution E=4.13 M=15 broad, M9/M15 extension pilots, and E=3.1 pilot.
- `data/sc_dilution_E3p1_M14_interim.h5` assembled from completed M=14
  checkpoints; matched M12-M14 production crossing ~0.504 on p=0.50..0.505.

## Validation summary

- Fast tests pass, including prefix reuse, sparse apply, matched key, and paired
  bootstrap; slow independent-reference checks passed earlier and default
  dense solver paths are unchanged.
- BCC Anderson FSS (M=7,9,11,13): W_c ~20.76, nu ~1.56, chi2/dof ~0.95,
  broadly consistent with Eilmes et al. W_c=20.85(1), nu=1.61(1) given their
  model spread ~20.75-20.95.
- SC literature p_q(3.1)=0.50628 (Ujfalusi-Varga 2014); our production SC
  convergence is in progress. No verified BCC E=4.13 literature p_q found.
