# GPU campaign status

Updated 2026-12-29 ~00:35 CET (23:35 UTC, 28 Dec). All GPU processes are
launched through `LLM_chaos` interpreter symlinks.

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
`LLM_chaos` PID `29371` for M=15 (start 23:26 UTC).

1. **Completed: BCC Anderson M=11**, E=0, L=20000, N=200, batch=50,
   qr_interval=2, `--positive-modes`, W=20.3..21.5. All 9 points complete;
   optimized points took 603.1 s each (4.38x faster than the old 2641 s/point).
   HDF5 pulled locally as `data/bcc_anderson_M11_L20000.h5`
   (SHA256 `f9f666d4d76b8db1db3aa348b2a696334febc5cb95a9e1c26e260a45272fb5e8`).
2. **Completed: BCC Anderson M=13**, E=0, L=20000, N=200, batch=25,
   qr_interval=1 (full-QR control), `--positive-modes`, W=20.3..21.5. All 9
   points complete at 2588.1 s/point; HDF5 pulled locally as
   `data/bcc_anderson_M13_L20000.h5`
   (SHA256 `66e917939b783ea94b5bc62a4b0e43348311aeb74c6d17f0d75a723b646aba18`).
3. **Active: BCC dilution E=4.13 M=15**, L=20000, N=200, batch=10,
   qr_interval=2, `--positive-modes`, p=0.45..0.55 in steps of 0.01; first
   point running (start 23:26 UTC).

## Tesla T4 (`x11`)

Active queue: `scripts/run_x11_optimized_campaign.sh`.
Log: `results/x11_optimized_campaign.log`; wrapper PID `1802744`; active
`LLM_chaos` PID `1802746` (start 15:45 UTC).

1. **Completed: SC M=12 matched control**, E=3.1, L=20000, N=100, batch=25,
   qr_interval=1, `--positive-modes`, p=0.50..0.515. Points: p=0.50
   `0.51203951 +/- 0.00082405`, p=0.505 `0.54760137 +/- 0.00106999` (1862.3 s),
   p=0.51 `0.58786089 +/- 0.00117823` (1884.4 s), p=0.515
   `0.62683442 +/- 0.00139022` (1949.4 s). HDF5 pulled locally as
   `data/sc_dilution_M12_matched_controls.h5` (SHA256
   `6868510fa1523f05d35894996241471b59b42bb009dd8c2752ec4d4c76b8b72b`). The
   matched points are +0.16% to +0.62% above archived L=10000 inputs; the
   matched M=10-M=12 crossing is 0.50107 versus 0.50209 archived.
2. **Active: SC M=14 dilution production**, E=3.1, L=20000, N=500, batch=25,
   qr_interval=2, `--positive-modes`, 13 points p=0.48..0.54. First point
   p=0.48 complete (`Lambda=0.37819354 +/- 0.00029950`, 12015.4 s = 3.34 h);
   checkpoint p000 saved. Remaining 12 points projected ~40 h total.
3. **Queued: BCC dilution E=4.13 production**, M=9,11,13, L=20000, N=500,
   batch=50, qr_interval=2, `--positive-modes`, p=0.45..0.55 (21 points).

## Completed data preserved locally

- `data/sc_dilution_E3p1_M14_pilot.h5` (M=14, E=3.1, p=0.48..0.54, N=100,
  two-step QR; pulled from Spark).
- `data/sc_dilution_E3p1_M14_fullqr_check.h5` (M=14, p=0.50, full QR;
  `Lambda=0.50796149 +/- 0.00105583`; pulled from T4).
- `data/sc_dilution_M8_matched_controls.h5` (SHA256
  `07e3878354652eb2b0410865eaf55220155429b62a9ff1d64e16e5b57f9ebbdc`),
  `data/sc_dilution_M10_matched_controls.h5` (SHA256
  `5bee42d3862b691ff26419af2791b54e134d65b69d1c697cd1913992cee399e9`), and
  `data/sc_dilution_M12_matched_controls.h5` (SHA256
  `6868510fa1523f05d35894996241471b59b42bb009dd8c2752ec4d4c76b8b72b`)
  (L=20000, Vabs=1e7, full QR; pulled from T4).
- `data/remote_x11/m12_matched_optimized/` (p000, p001, manifest, log
  snapshot; later scp retries hit banner timeouts).
- `data/remote_spark/m11_optimized/` (completed M=11 checkpoints, manifest
  and log snapshot).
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
- BCC Anderson four-width production FSS (M=7,9,11,13; L=20000, N=200,
  y=2.8): order 2 `W_c=20.7631 +/- 0.0421`, `nu=1.5588 +/- 0.0523`,
  `chi2/dof=0.946` (dof=30); order 3 `W_c=20.7613`, `nu=1.5363`;
  order 4 `W_c=20.7554`, `nu=1.5381`. Consistent with literature
  `W_c=20.85(1)`, `nu=1.61(1)` (W_c ~2.1 sigma, nu ~1 sigma) and much
  tighter than three-width `W_c=20.7075 +/- 0.0917`. Report:
  `results/bcc_anderson_four_width_production.json`.
- BCC Anderson M=13 points (full-QR control): W=20.3 `1.25070419 +/- 0.00232218`,
  20.45 `1.21577680 +/- 0.00225725`, 20.6 `1.18286528 +/- 0.00237182`,
  20.75 `1.14862648 +/- 0.00211818`, 20.9 `1.12015509 +/- 0.00208198`,
  21.05 `1.09564856 +/- 0.00190109`, 21.2 `1.06394719 +/- 0.00206346`,
  21.35 `1.03499123 +/- 0.00177190`, 21.5 `1.01338258 +/- 0.00171922`.
- BCC Anderson M=11 points: W=20.3 `1.23681544 +/- 0.00231995`, 20.45
  `1.20802680 +/- 0.00214842`, 20.6 `1.17963448 +/- 0.00192245`, 20.75
  `1.15198381 +/- 0.00220039`, 20.9 `1.12130158 +/- 0.00179232`, 21.05
  `1.09751655 +/- 0.00179886`, 21.2 `1.06988186 +/- 0.00178361`, 21.35
  `1.04743453 +/- 0.00192089`, 21.5 `1.02244015 +/- 0.00180050`.
- SC M=8,10,12 matched L=20000/Vabs=1e7 controls are complete p=0.50..0.515.
  M=12 values: p=0.50 `0.51203951 +/- 0.00082405` (+0.618% vs archived
  L=10000), p=0.505 `0.54760137 +/- 0.00106999` (+0.453%), p=0.51
  `0.58786089 +/- 0.00117823` (+0.565%), p=0.515 `0.62683442 +/- 0.00139022`
  (+0.496%). Matched M=10-M=12 crossing 0.50107 vs 0.50209 archived.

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
