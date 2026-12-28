# Next steps

Updated 27 December 2026 after the independent data, manuscript, literature, and solver audits. This supersedes the earlier planning notes where they conflict.

## Current state

- The SC transfer-matrix solver is numerically validated at `L=10000` against Householder QR for the tested Anderson and dilution setups. Clean SC/BCC Bloch limits also pass.
- The archived SC Anderson data are usable. With the literature-motivated correction exponent `y=2.8`, the quartic fit gives `W_c=16.47965`, `nu=1.57258`, `chi2/dof=2.651`. The legacy `y=1.12` fit is model-dependent and should not be the default.
- The archived SC dilution data are pilot data only. Crossings are `0.482239` (M=8,10) and `0.502232` (M=10,12); the two-width `p_q=0.51670` is not a controlled measurement.
- `data/sc_dilution.h5` is an exact duplicate of `data/sc_dilution_E3p1.h5`, not an E=0 dataset. No genuine archived E=0 dilution file exists. The BCC Anderson pilot is new and is not an archived dilution result.
- BCC Anderson M=7,9 production at L=20000 is complete, but two-width FSS is not identifiable. M=11 and M=13 are queued to complete the four-width benchmark.
- BCC dilution pilots are complete. E=3.1 shows two close M=7,9 crossings near p=0.32 and likely percolation-crossover contamination. E=4.13 has one clean crossing at p=0.48193 and is selected as the primary production energy; E=3.1 is retained as a secondary, larger-width study.

Details: `docs/audits/archived_data_audit.md`, `docs/audits/manuscript_physics_audit.md`, and `docs/audits/solver_validation.md`.

## Physics target

The primary new result is the site-dilution quantum-percolation threshold `p_q(E)` on the BCC lattice. It is lattice-dependent and apparently unmeasured. The critical exponent is expected to be universal; it is a consistency check, not the main result.

Use odd BCC widths with untwisted transverse periodic boundaries. This matches the boundary-condition convention of Eilmes, Fischer, and Römer (2008), preserves time reversal, avoids the singular/twisted even-width path, and allows real `float64` arithmetic.

Vacant sites are represented by a large finite onsite energy as a numerical regulator. Exact deletion produces zero-transmission cuts at fixed width, so the regulator must be converged explicitly. Production uses `Vabs=1e7`; precision SC fits use M>=8 and precision BCC fits use M>=9, with larger-regulator checks retained as systematics.

## Ordered run plan

**Length convergence is now an active gate.** Paired scans with identical disorder keys show that the mean `Lambda_M` at `L=10000` is still changing: for SC M=10 at E=3.1, p=0.505 it changes by 1.58% from L=3000 to L=10000; for BCC M=7 at E=3.1, p=0.50 the change is 3.20%. Extended L=20000 and L=50000 checks are therefore required before fixing the production length. Do not assume the archived L=10000 data are asymptotic.

### 1. SC size convergence at E=3.1

Run M=14 first, and M=16 if the timing budget permits, with `L=20000`, 100 realizations for the pilot, `Vabs=1e7`, full QR, and batch size 50. Use a fine p grid around 0.48-0.54. Retain a coarse grid to detect spurious crossings. Precision fits exclude archived M=4,6 because the vacancy regulator is not converged there.

Combine with archived M=8,10,12 data. Acceptance requires a new crossing near the published SC value `p_q=0.50628` and a stable extrapolation when the largest width is added. Do not force agreement by changing the fit window after seeing the result.

### 2. BCC Anderson benchmark

At `E=0`, scan box disorder near `W_c=20.85` using odd M values M=7,9,11,13 at L=20000, N=200. M=7 and M=9 are complete; M=11 and M=13 are queued. Two-step QR and batch size 50 are validated optimizations for the smaller widths; M=13 uses full QR as a conservative control.

Acceptance: `W_c` within about 0.15 of 20.85 and `nu` consistent with 1.6 within the size/model uncertainty. This validates BCC geometry, bandwidth, disorder normalization, and FSS together.

### 3. BCC dilution pilot

Run coarse p scans at two candidate energies:

- `E=3.1t`, for continuity with the original proposal;
- `E=4.13t`, matching the SC reduced energy `E/(zt)`.

Use moderate L and N for exploration, odd widths, and identical boundary conditions. Locate the crossing region and estimate `p_q-p_c`. Use the measured difference to decide whether the available widths are larger than the classical percolation length throughout the intended fit window.

### 4. BCC production measurement

At the selected energy, use precision widths M=9,11,13,15, with M=7 retained only as a regulator diagnostic, `L` validated by doubling, `Vabs=1e7`, two-step QR, batch size 50, and at least 500 realizations per point for M=9,11,13 (N=200 is acceptable for the expensive M=15 width if the error remains subdominant).

Acceptance requires:

- monotonic, interpretable crossings;
- stability of `p_q` when the largest width is added (target <0.005);
- L-doubling changes below the target uncertainty;
- raw-realization bootstrap errors;
- stability under polynomial order, fit window, correction exponent, and reasonable ansatz variations;
- no mixture of time-reversal classes or boundary conditions.

## Analysis rules

- Use `src/fss_vp.py` with multi-start fits and raw per-realization bootstrap samples.
- Report pairwise crossings and crossing extrapolation alongside FSS.
- Compare literature-motivated `y` values and model orders; use the spread as a systematic uncertainty.
- The final error budget must include statistical, bar-length, vacancy-regulator, QR-method, boundary-condition, and FSS-model systematics separately.
- Do not use the Harris criterion as a validation gate.
- Do not transfer the SC ratio `p_q/p_c` to BCC.
- Treat `p_q/p_c` as a descriptive material parameter, not a universal ratio.

## Hardware and provenance

Both the Tesla T4 and DGX Spark are available. Launch GPU Python through the `LLM_chaos` interpreter symlink so process lists use the requested neutral name.

New runs use `runs/llm_chaos_scan.py`, which stores deterministic per-point keys, configuration hashes, checkpoints, code commit, host, timestamps, and JAX version. Raw HDF5 outputs remain local/server-side; lightweight results and analysis configurations are committed.

## Manuscript status

The May manuscript is stale. Its abstract, SC dilution threshold, universality claim, sharp M=8/M=10 exclusion, and BCC predictions must be corrected before further writing. Final numerical claims should be added only after the gates above pass.
