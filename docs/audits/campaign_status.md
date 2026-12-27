# GPU campaign status

Updated 2026-12-27. All GPU processes are launched through `LLM_chaos` interpreter symlinks.

## DGX Spark (`spark`)

- Active: SC dilution M=14 pilot, E=3.1, L=20000, N=100, batch=25, full QR, Vabs=1e7, p=0.48..0.54. The two-step-QR kernel was stopped after >2h of compilation without a point; full QR with batch 50 was then stopped after >1h, so batch 25 is being tested to shrink the compiled graph.
  - Log: `results/sc_dilution_M14_pilot_b25.log`
  - Output: `data/sc_dilution_E3p1_M14_pilot.h5`
- Queued after M14: BCC Anderson M=11, E=0, L=20000, N=200, batch=50, two-step QR, W=20.3..21.5.
  - Log: `results/bcc_anderson_M11_L20000.log`
- Queued after M11: BCC Anderson M=13, E=0, L=20000, N=200, batch=25, full QR, W=20.3..21.5.
  - Log: `results/bcc_anderson_M13_L20000.log`
- Queued after M13: SC M=14 production, E=3.1, L=20000, N=500, batch=25, full QR, Vabs=1e7, 13 p points from 0.48 to 0.54.
  - Log: `results/sc_dilution_M14_production.log`

## Tesla T4 (`x11`)

- Complete: BCC Anderson pilot M=5,7,9, E=0, L=10000, N=100. Cubic y=2.8 fit: W_c=20.65 +/- 0.10, nu=1.75 +/- 0.15 (provisional pass).
- Active: optimization benchmark suite.
- Active: BCC Anderson M=9, E=0, L=20000, N=200, batch=50, two-step QR, W=20.3..21.5. The first four points (W=20.30..20.75) agree with the L=10000 pilot within errors.
- Queued after M9: BCC Anderson M=7 at L=20000, N=200, followed by BCC dilution pilots at E=3.1 and E=4.13, M=7,9, L=10000, N=50, batch=50, two-step QR, Vabs=1e7.
- Queued after pilots: SC Anderson M=10 length check at W=16.54, L=20000,50000, N=100, followed by an SC M=14 full-QR check at p=0.50 and matched L=20000/Vabs=1e7 controls at M=8,10,12.
- Queued last: BCC dilution production at E=3.1, M=7,9,11,13, L=20000, N=500. Energy and p grid will be updated from the pilot analysis before this stage starts.

## Completed numerical gates

- SC solver vs Householder QR at L=10000: relative gamma_min agreement ~1e-9.
- BCC real path vs Householder QR at L=10000: ~1e-5.
- Clean SC/BCC Bloch limits: absolute gamma error <3e-4.
- SC M=10 length extrapolation: Lambda_inf ~0.5465-0.5473; L=20000 is about 0.7% low.
- BCC M=7 length extrapolation: Lambda_inf ~2.91-2.92; L=20000 is about 0.3-0.8% low.
- Two-step QR speedup: ~1.8x SC, ~1.7x BCC; selected final points must be repeated with full QR.
- Vacancy regulator: production Vabs=1e7; precision SC M>=8, BCC M>=9.
