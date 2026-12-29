# Next steps

Updated 28 December 2026 after the independent data, manuscript, literature, and solver audits and the positive-mode TMM optimization. This supersedes the earlier planning notes where they conflict. Live queue state and timings are in `HANDOFF.md` and `docs/audits/campaign_status.md`.

## Current state

- The SC transfer-matrix solver is numerically validated against Householder QR for the tested Anderson and dilution setups, including production length `L=20000`. Clean SC/BCC Bloch limits also pass.
- The exact positive-mode thin-QR path (`--positive-modes`) is integrated and validated: fixed-key SC/BCC tests give bitwise-identical positive modes and `gamma_min`, with 4.2-5.5x GPU speedup. New production runs use it with the sequential `auto` QR path. Matched SC Anderson length check at M=10, W=16.54: L=20000 `0.57536192 +/- 0.00093729`, L=50000 `0.57553480 +/- 0.00061706` (+0.030%, paired difference `0.000173 +/- 0.000724`).
- The archived SC Anderson data are usable. With the literature-motivated correction exponent `y=2.8`, the quartic fit gives `W_c=16.47965`, `nu=1.57258`, `chi2/dof=2.651`. The legacy `y=1.12` fit is model-dependent and should not be the default.
- The archived SC dilution data are pilot data only. Crossings are `0.482239` (M=8,10) and `0.502232` (M=10,12); the two-width `p_q=0.51670` is not a controlled measurement. A new M=14 pilot at L=20000/p=0.48..0.54 (two-step QR, N=100) has a raw M=12-M=14 crossing near `0.4987`; its full-QR control at p=0.50 differs by -0.36% (about 1.3 sigma, different keys), retained as a QR systematic. M=14 production (N=500) and matched M=8,10,12 L=20000 controls are in progress.
- `data/sc_dilution.h5` is an exact duplicate of `data/sc_dilution_E3p1.h5`, not an E=0 dataset. No genuine archived E=0 dilution file exists. The BCC Anderson pilot is new and is not an archived dilution result.
- BCC Anderson M=7,9,11,13 production at L=20000 is complete. Four-width FSS gives `W_c~20.76`, `nu~1.56`, `chi2/dof~0.95`, broadly consistent with literature `20.85(1)`, `1.61(1)`; see `results/bcc_anderson_four_width_production.json`.
- BCC dilution pilots are complete. E=3.1 shows two close M=7,9 crossings near p=0.32 and likely percolation-crossover contamination. E=4.13 has a small-width M=7,9 crossing at p=0.48193, but M=15 extension data move the M9-M15 crossing to ~0.714; the latter is the production window. E=3.1 is retained as a secondary, larger-width study.

Details: `docs/audits/archived_data_audit.md`, `docs/audits/manuscript_physics_audit.md`, and `docs/audits/solver_validation.md`.

## Physics target

The primary new result is the site-dilution quantum-percolation threshold `p_q(E)` on the BCC lattice. It is lattice-dependent and apparently unmeasured. The critical exponent is expected to be universal; it is a consistency check, not the main result.

Use odd BCC widths with untwisted transverse periodic boundaries. This matches the boundary-condition convention of Eilmes, Fischer, and Römer (2008), preserves time reversal, avoids the singular/twisted even-width path, and allows real `float64` arithmetic.

Vacant sites are represented by a large finite onsite energy as a numerical regulator. Exact deletion produces zero-transmission cuts at fixed width, so the regulator must be converged explicitly. Production uses `Vabs=1e7`; precision SC fits use M>=8 and precision BCC fits use M>=9, with larger-regulator checks retained as systematics.

## Ordered run plan

**Length convergence is now an active gate.** Paired scans with identical disorder keys show that the mean `Lambda_M` at `L=10000` is still changing: for SC M=10 at E=3.1, p=0.505 it changes by 1.58% from L=3000 to L=10000; for BCC M=7 at E=3.1, p=0.50 the change is 3.20%. Extended L=20000 and L=50000 checks are therefore required before fixing the production length. Do not assume the archived L=10000 data are asymptotic.

### 1. SC size convergence at E=3.1

The M=14 pilot (`L=20000`, N=100, two-step QR) is complete over p=0.48..0.54; its full-QR control at p=0.50 is `Lambda=0.50796149 +/- 0.00105583` versus two-step `0.50981520 +/- 0.00099893`. Production M=14 uses `L=20000`, N=500, `Vabs=1e7`, two-step QR, 13 points p=0.48..0.54 on T4 with `--positive-modes`; p=0.48..0.505 are complete. Matched L=20000/Vabs=1e7 controls at M=8,10,12 are complete (p=0.50..0.515). Run M=16 only if the timing budget permits.

Combine with archived M=8,10,12 data. Acceptance requires a new crossing near the published SC value `p_q=0.50628` and a stable extrapolation when the largest width is added. Do not force agreement by changing the fit window after seeing the result. Precision fits exclude archived M=4,6 because the vacancy regulator is not converged there.

### 2. BCC Anderson benchmark

At `E=0`, scan box disorder near `W_c=20.85` using odd M values M=7,9,11,13 at L=20000, N=200. M=7 and M=9 are complete; M=11 is running on Spark (W=20.3 and 20.45 preserved; optimized positive-mode solver gives 598.6 s/point, 4.4x faster than the old 2641 s/point) and M=13 is queued. M=11 uses two-step QR and batch size 50; M=13 uses full QR (`qr_interval=1`) and batch size 25 as a conservative control.

Acceptance: `W_c` within about 0.15 of 20.85 and `nu` consistent with 1.6 within the size/model uncertainty. This validates BCC geometry, bandwidth, disorder normalization, and FSS together.

### 3. BCC dilution pilot

Run coarse p scans at two candidate energies:

- `E=3.1t`, for continuity with the original proposal;
- `E=4.13t`, matching the SC reduced energy `E/(zt)`.

Use moderate L and N for exploration, odd widths, and identical boundary conditions. Locate the crossing region and estimate `p_q-p_c`. Use the measured difference to decide whether the available widths are larger than the classical percolation length throughout the intended fit window.

### 4. BCC production measurement

At the selected energy E=4.13, use precision widths M=9,11,13,15, with M=7 retained only as a regulator diagnostic, `L` validated by doubling, `Vabs=1e7`, two-step QR, and `--positive-modes`. Extension pilots show the M9-M15 crossing near p=0.714, so production is retargeted to p=0.67..0.76 (10 points). T4 runs M=9,11,13 with N=500 and batch 50 after SC M=14; Spark runs M=15 with N=200 and batch 10. All fine-grid runs use `--key-mode matched` with a 16x16 field; the analyzer applies paired bootstrap when counts and seeds match. Combine the resulting files with `analysis/analyze_bcc_dilution.py --input ...` (explicit inputs; it rejects conflicting duplicate `(M, p)` points and reports crossings, cumulative-width FSS fits, and raw-realization bootstrap intervals).

Acceptance requires:

- monotonic, interpretable crossings;
- stability of `p_q` when the largest width is added (target <0.005);
- L-doubling changes below the target uncertainty;
- raw-realization bootstrap errors;
- stability under polynomial order, fit window, correction exponent, and reasonable ansatz variations;
- no mixture of time-reversal classes or boundary conditions.

### 5. BCC energy dependence (Setup B)

After the primary E=4.13 widths, run BCC E=3.1 at M=9,11,13,15. Spark first
runs a larger-width N=100 pilot over p=0.25..0.45, then M=15 N=200 production;
T4 runs M=9,11,13 N=500 on the same broad grid. Refine the grid only after the
pilot identifies the stable crossing. A third BCC energy is optional future
work; see `future_energy_dependence.md`. Do not spend large compute on
L=50000 repeats unless the extracted threshold is length-limited.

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

New runs use `runs/llm_chaos_scan.py`, which stores deterministic per-point keys, configuration hashes, checkpoints, code commit, host, timestamps, and JAX version. New production runs add `--positive-modes`, which stores only the N positive exponents per realization `(N_real, N)`; `gamma_min` remains index N-1 and existing analysis loaders support both layouts. Raw HDF5 outputs remain local/server-side; lightweight results and analysis configurations are committed.

## Manuscript status

The May manuscript is stale. Its abstract, SC dilution threshold, universality claim, sharp M=8/M=10 exclusion, and BCC predictions must be corrected before further writing. Final numerical claims should be added only after the gates above pass.
