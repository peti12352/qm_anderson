# Independent review responses

## DeepSeek V4.1 Flash Free

Applied:

- Corrected the vacancy pair-residual sign and recomputed all stored derived residuals; `gamma_min` values were unchanged.
- Fixed the vacancy-energy check to compare JAX at each requested regulator.
- Passed `absent_energy` through the independent solver validation.
- Fixed legacy checkpoint-resume Lambda ranges.
- Added regulator provenance to convergence scans.
- Added fixed-shape padding for partial production batches and graceful partial-run assembly.
- Added per-point numerical pair-residual diagnostics to production manifests.
- Enforced `qr_interval <= 2`.

Not applied:

- Changing the global `ABSENT_ENERGY` default from 1e6 to 1e7. The legacy default is retained so archived data remain reproducible; production explicitly passes 1e7 and records it.

Block-structured TMM prototype: validated and archived, but not integrated. It reduces transfer-matmul work by about 3.9x while QR dominates; measured CPU runtime gains are only about 2-8% at M=14. It is a secondary optimization, not a solution to the large-width cost.

## Hy4.1 Flash Free

Applied:

- Ragged/unequal-realization crossing bootstrap fix.
- Explicit `qr_interval <= 2` guard.
- Production-length/regulator checks and matched SC controls added to the campaign.
- BCC Anderson M=13 added to the production chain.
- BCC dilution production expanded to four widths M=7,9,11,13.
- BCC pilot model systematic stated explicitly.

Not applied:

- Switching the Lyapunov observable from `<1/(M gamma_min)>` to `1/(M <gamma_min>)`. The former matches standard TMM practice and the archived data; the difference is small and will be documented rather than mixed silently.
- Exact-deletion scattering solver. The finite-V regulator is being converged empirically at the production widths; M=4,6 SC and M=7 BCC are excluded from precision fits or receive explicit regulator checks.
- SC regulator drift is treated as a first-class systematic. Matched L=20000/Vabs=1e7 controls at M=8,10,12 and Vabs=1e8 repeats are queued; M=14 production will not be combined blindly with archived Vabs=1e6/L=10000 data.

## M14 logging correction

The M=14 log message "compiling" remains during warmup and the first full point. Explicit warmup logging shows 18.8 s for the M=14 two-step kernel; earlier multi-hour delays were first-point execution, not a demonstrated compiler deadlock.
