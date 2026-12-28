# GPU campaign status

Updated 2026-12-28 ~16:45 CET (15:45 UTC). All GPU processes are launched
through `LLM_chaos` interpreter symlinks.

## Solver optimization and migration

The exact positive-mode thin-QR path is integrated and committed (`21a09e3`).
On T4, fixed-key checks gave bitwise-identical positive modes and `gamma_min`:

- SC M=10, E=3.1, p=0.505, L=1000, N=20, qr_interval=2: 12.70 s -> 2.29 s
  (**5.55x**).
- BCC M=11, E=4.13, p=0.48, L=1000, N=20, qr_interval=2: 21.33 s -> 5.12 s
  (**4.16x**).

Old queues were stopped only after checkpointing completed points. Spark BCC
M=11 W=20.3 and W=20.45 completed and were converted from `(N,2N)` full
checkpoints to `(N,N)` positive-mode checkpoints for continuation; originals are
preserved in `data/checkpoints/bcc_anderson_M11_L20000_full_backup/`. T4 SC M=12
matched-control p=0.50 was likewise converted and preserved in
`data/checkpoints/sc_dilution_M12_matched_controls_full_backup/`.

## DGX Spark (`spark`)

Active queue: `scripts/run_spark_optimized_campaign.sh`.
Log: `results/spark_optimized_campaign.log`; wrapper PID `3951108`; active
`LLM_chaos` PID `3951111` (start 15:47 UTC).

1. **Active: BCC Anderson M=11**, E=0, L=20000, N=200, batch=50, qr_interval=2,
   `--positive-modes`, W=20.3..21.5. W=20.3 (`Lambda=1.23681544 +/- 0.00231995`)
   and W=20.45 (`Lambda=1.20802680 +/- 0.00214842`) loaded from imported
   checkpoints; remaining points run with the optimized solver.
2. **Queued: BCC Anderson M=13**, E=0, L=20000, N=200, batch=25, qr_interval=1
   (full-QR control), `--positive-modes`, W=20.3..21.5.
3. **Queued: BCC dilution E=4.13 M=15**, L=20000, N=200, batch=10,
   qr_interval=2, `--positive-modes`, p=0.45..0.55 in steps of 0.01.

## Tesla T4 (`x11`)

Active queue: `scripts/run_x11_optimized_campaign.sh`.
Log: `results/x11_optimized_campaign.log`; wrapper PID `1802744`; active
`LLM_chaos` PID `1802746` (start 15:45 UTC).

1. **Active: SC M=12 matched control**, E=3.1, L=20000, N=100, batch=25,
   qr_interval=1, `--positive-modes`, p=0.50..0.515. p=0.50 loaded from the
   imported checkpoint (`Lambda=0.51203951 +/- 0.00082405`); remaining three
   points are running.
2. **Queued: SC M=14 dilution production**, E=3.1, L=20000, N=500, batch=25,
   qr_interval=2, `--positive-modes`, 13 points p=0.48..0.54.
3. **Queued: BCC dilution E=4.13 production**, M=9,11,13, L=20000, N=500,
   batch=50, qr_interval=2, `--positive-modes`, p=0.45..0.55 (21 points).

## Completed data preserved locally

- `data/sc_dilution_E3p1_M14_pilot.h5` (M=14, E=3.1, p=0.48..0.54, N=100,
  two-step QR; pulled from Spark).
- `data/sc_dilution_E3p1_M14_fullqr_check.h5` (M=14, p=0.50, full QR;
  `Lambda=0.50796149 +/- 0.00105583`; pulled from T4).
- `data/sc_dilution_M8_matched_controls.h5` and
  `data/sc_dilution_M10_matched_controls.h5` (L=20000, Vabs=1e7, full QR;
  pulled from T4).
- `data/remote_x11/sc_dilution_M12_L20000_p000.npz` and `manifest.json`
  (original full-spectrum p=0.50 checkpoint).
- `data/remote_spark/bcc_anderson_M11_L20000_W000.npz`, `_W001.npz`,
  `manifest.json`, and logs (original full-spectrum Spark data).
- `results/conv_sc_anderson_m10_x11.json`: SC Anderson M=10 L=20000 and L=50000.

## Completed numerical results

- SC Anderson M=10, W=16.54: L=20000 `0.57536192 +/- 0.00093729`; L=50000
  `0.57553480 +/- 0.00061706`; relative change `+0.030%`, paired difference
  `0.000173 +/- 0.000724`.
- SC M=14 dilution p=0.50 L=20000: two-step QR `0.50981520 +/- 0.00099893`
  vs full QR `0.50796149 +/- 0.00105583` (nominal -0.36%, ~1.25 combined
  sigma). Retain as QR systematic.
- SC M=8 matched control p=0.50..0.515: `0.50117854`, `0.52982832`,
  `0.55924449`, `0.58976973` (errors ~0.0008-0.0010).
- SC M=10 matched control p=0.50..0.515: `0.51297481`, `0.54417913`,
  `0.58082057`, `0.61554047` (errors ~0.0008-0.0012).
- BCC Anderson M=11: W=20.3 `1.23681544 +/- 0.00231995`; W=20.45
  `1.20802680 +/- 0.00214842`.

## Numerical validation summary

- 27 fast tests pass, including positive-mode/full-spectrum equivalence for SC
  and untwisted BCC and HDF5 round-trip; 7 independent-reference slow tests pass
  separately (verified before the optimization and unaffected numerically).
- Earlier independent checks: SC classical/auto vs Householder QR ~1e-9 at
  production length; untwisted BCC auto vs Householder ~1e-5; clean Bloch
  limits pass.
- `positive_modes=True` is exact for the sequential production QR paths
  (`auto`/`classical`/`mgs`) but not recommended together with Householder QR
  because Householder rounding produces a different finite-L trajectory.
- Blocked one-pass GS and CholeskyQR2 were tested and rejected for accuracy
  (blocked GS deviated strongly on ill-conditioned vacancy products; CholeskyQR2
  produced non-finite values).
