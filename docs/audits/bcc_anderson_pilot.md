# BCC Anderson pilot

Date: 2026-12-27. Data: `data/bcc_anderson_pilot.h5`, produced on the Tesla T4 with odd widths M=5,7,9, E=0, L=10000, N=100 per point, and W=20.30..21.50. SHA-256: `6e9ecfed232828b2681b78ff119a0610c8811fd861e0a0b2ab812410702de389`.

## Purpose

Validate the BCC geometry, bandwidth, disorder normalization, transfer matrix, and FSS against Eilmes, Fischer, and Römer (2008): W_c=20.85(1), nu=1.61(1).

## Results

The variable-projection fits with y=2.8 give

```
order 2: W_c = 20.660 +/- 0.111 (stat), nu = 1.666 +/- 0.130 (stat), chi2/dof = 1.808
order 3: W_c = 20.653 +/- 0.104 (stat), nu = 1.753 +/- 0.152 (stat), chi2/dof = 1.846
order 4: W_c = 20.733 +/- 0.171 (stat), nu = 1.794 +/- 0.204 (stat), chi2/dof = 1.874
```

The central values are compatible with the literature benchmark at the current precision. Across polynomial orders 2-5, the y=2.8 fits give W_c=20.65-20.73 and nu=1.67-1.79; the legacy y=1.12 fits give W_c=20.39-20.51. This model spread is a systematic, not a statistical error. The exponent is higher than 1.61 but consistent within about one to two standard errors. The raw curves have the expected metallic/localized ordering, but the M=7,9 pair shows multiple small crossings due to finite-size/statistical wiggles; a crossing extrapolation is not stable.

## Production M=9 check

The M=9 run at L=20000, N=200 is complete. Its Lambda values agree with the L=10000 pilot within errors at all nine W points; the largest relative difference is about 0.8% at W=20.9. Bar-length effects are therefore small for this Anderson benchmark at the current precision. The matched M=7 and M=9 production files are also complete, but a two-width FSS fit is not identifiable: polynomial orders 2-4 give W_c anywhere from 20.30 to 20.82 with large errors. The M=11 and M=13 runs are therefore required before quoting a BCC Anderson critical point.

## Assessment

- **Operational geometry/solver sanity: pass.** Smooth Lambda(W), expected ordering with M, finite checkpoints, and small statistical errors.
- **Literature benchmark: provisional pass.** W_c and nu are compatible at the quoted precision, but the result is not yet a robust precision validation.
- **Next step:** M=9 and M=11 production runs at L=20000, N=200 are queued. These should reduce length and size systematics and provide a cleaner benchmark before BCC dilution production.
