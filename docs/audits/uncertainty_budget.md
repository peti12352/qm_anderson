# Uncertainty budget template

Final thresholds must report the following terms separately. Current numbers are validation estimates, not final error bars.

| Source | Current evidence | Treatment in final result |
|---|---|---|
| Statistical | Raw-realization bootstrap of stored Lambda samples | Report 1 sigma and 68/95% intervals conditional on the fit model |
| Bar length | SC M=10 Anderson W=16.54: L=20000 vs L=50000 changes +0.030% (paired 0.000173 +/- 0.000724); SC M=10 dilution L=20000 is about 0.7% below Lambda_inf; BCC M=7: about 0.3-0.8% low | Repeat largest width at L=20000 and 50000; propagate shifts |
| Vacancy regulator | Production Vabs=1e7; SC M=8 residual about 0.2%, BCC M=9 about 0.02-0.17%; matched SC L=20000/Vabs=1e7 controls (M=8,10,12, p=0.50..0.515) are 0.16-0.62% above archived L=10000 inputs (M=10-M=12 crossing shifts 0.50209 -> 0.50107) | Compare Vabs=1e7 and 1e8 at selected points; matched M=8,10,12 controls are complete and serve as the length/regulator comparison |
| QR method | Two-step QR changes gamma_min by about 0.1-0.17% at M=7/M=8 tested cases; SC M=14 p=0.50 L=20000 two-step 0.50982 +/- 0.00100 vs full QR 0.50796 +/- 0.00106 (nominal -0.36%) | Repeat selected final points with full QR; carry the observed M=14 difference as a systematic |
| FSS model | y, polynomial order, window, and correction form produce a spread | Report the envelope and use it as a systematic |
| Transverse size | Crossings drift with M; archived SC M=8,10,12 is not asymptotic | Add largest width and require stability |
| Boundary/symmetry | BCC production uses odd, untwisted, time-reversal-preserving widths | Do not mix twisted and untwisted data |
| Data provenance | Deterministic keys, config hashes, manifests, raw samples | Archive manifests and checksums with released data |

The final quoted uncertainty should be dominated by quantified size/model/length systematics, not by optimizer behavior.
