# BCC dilution pilots

Date: 2026-12-28. Odd untwisted widths, Vabs=1e7, two-step QR, L=10000, N=50.

## E=3.1t

The M=7,9 pilot is complete. Raw Lambda curves cross twice, at p=0.31735 and p=0.32440. The two-width FSS is not identifiable and fails for low polynomial order; the cubic fit gives p_q=0.4156 with a huge correction amplitude and chi2/dof=2.56, so it is not a threshold measurement.

The crossing region is close to the classical BCC threshold p_c=0.24596. Taking p_q~0.32 gives p_q-p_c~0.074 and xi_perc/A~10, comparable to or larger than M=7,9. This is consistent with percolation-crossover contamination. Larger widths or a higher energy are required.

## E=4.13t

The M=7,9 pilot is complete. There is one clean crossing at p=0.48193. The cubic two-width FSS gives p_q=0.4970, nu=1.18, chi2/dof=10.6, so the fit is not acceptable as a threshold measurement, but the raw crossing is coherent. The estimated p_q-p_c is about 0.25 and xi_perc/A~3.4, smaller than the widths. This is the better primary energy for production.

## Numerical diagnostics

The pilot manifests record Lyapunov-pair residuals. For M=9, the median `gamma_min` pair residual is about 0.002-0.0045, with up to 40% of realizations above 5e-3 near the crossing. The maximum residual over the full spectrum is much larger (about 13) because high-vacancy-energy channels dominate the spectrum; this does not directly affect `gamma_min`, but it motivates the queued full-QR and Vabs=1e8 controls.

## Production choice

- Primary: E=4.13t, precision widths M=9,11,13,15, L=20000, N=500 for M=9,11,13 and N=200 for M=15, fine p grid 0.45-0.55. M=7 is retained as a regulator diagnostic only.
- Secondary: E=3.1t, M=9,11,13, L=20000, N=500, p=0.28-0.40, to test the low-energy/percolation-crossover region with larger widths.

Do not quote either pilot FSS value as p_q. Production requires a clean, monotonic crossing region and stability under addition of M=11,13.
