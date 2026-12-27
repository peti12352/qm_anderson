# Independent audit of `qm_anderson`

Date: 2026-12-27. Scope: numerical solver, finite-size analysis, data sufficiency, and performance for the 3D SC/BCC Anderson and quantum-percolation campaign. No production code or data were modified, and no GPU jobs were touched. The local host has no JAX, so JAX/GPU results were checked against archived logs/JSON/HDF5 plus independent pure-NumPy Householder-QR calculations. Only files under `docs/audits/review_deepseek/` were created.

## Executive summary

- The core transfer-matrix construction and QR algebra are correct: the SC/BCC transfer matrices have the right form, the twisted BCC coupling is exactly Hermitian, and `qr_interval=2` is algebraically exact (including an odd remainder). The main numerical risks are accuracy of the one-pass real QR path at short length/short-width validation cases, finite-`V_abs` drift, and finite-length shifts, not a wrong matrix equation.
- Six low-risk, clear code defects are supplied as minimal patches: wrong pair-residual sign, ignored regulator in the energy-check script, a broken checkpoint-resume range calculation, ignored `absent_energy` in `validate_solver`, a default regulator mismatch, and missing regulator provenance in `convergence_scan`.
- The archived SC dilution data are not asymptotic: all `M=8,10,12` fits give `p_q≈0.514–0.517` with raw-bootstrap 95% intervals excluding `0.50628`, crossings drift from `0.482` to `0.502`, and `χ²/dof` is up to `5.08`. The BCC Anderson pilot (`M=5,7,9`) has non-monotonic crossings and `W_c=20.65±0.10`, `ν=1.75±0.15`.
- The planned publication data are directionally appropriate but have three material gaps: archived SC widths were computed at `L=10000`, `V_abs=1e6`, while new production uses `V_abs=1e7` and plans `L=20000`; several BCC plans contain only three widths; and existing length/regulator scans were run with legacy settings and cannot directly serve as production-systematic appendices.
- Performance advice: keep batch size 50 where benchmarked, use `qr_interval=2` only with full-QR repeats and width-specific validation (M14 showed >2 h compile), consider Householder interval-2 for SC, pad remainder batches to avoid extra XLA compiles, and prototype block-structured `T@Q` multiplication for large widths.

## 1. Verified solver/mathematics findings

- `src/tmm.py` propagates the standard symplectic transfer matrix `T=[[V^{-1}(E-H),-I],[I,0]]`; SC has `V=-tI`, BCC uses the four diagonal shifts. The sign of the upper-left block and the `-I` upper-right block are correct for both untwisted real and twisted complex BCC couplings. I checked that the twisted BCC coupling matrix is exactly Hermitian (`||V-V†||=0`), so the legacy `-I` block is not a Hermiticity error for the implemented coupling.
- `classical_gs_qr` (`src/tmm.py:94-113`) is actually one-pass modified Gram-Schmidt despite its name; `mgs_qr(..., reorthogonalize=True)` is used for complex twisted BCC. `auto` therefore uses one-pass MGS for all real SC/BCC matrices and two-pass MGS for complex twisted BCC. Householder is only used when `qr_method="householder"`.
- `qr_interval=2` is algebraically exact: with QR at every second step, the product of the two diagonal `R` factors equals the full two-step `R` product up to orthogonal factors, and the remainder branch (`src/tmm.py:265-279`) is correct for odd `L`. Observed differences from full QR are numerical orthogonality loss, not a physics/equation difference.
- `lambda_M` (`src/tmm.py:293-322`) implements `Λ_M = mean(1/(M γ_min))`, not `1/(M mean(γ_min))`. Archived stored means match this implementation. Several prose descriptions still quote the inverse-mean estimator; see §4.
- `burn_in` algebra is consistent when `0≤burn_in<L` and `burn_in % qr_interval == 0`, but `make_tmm_fns` never checks `burn_in < L` (`src/tmm.py:126-131`); callers can produce division by zero or empty/negative accumulation (`src/tmm.py:225-235,281`). `llm_chaos_scan.py:143-144` does guard this at CLI level, but the library API does not.
- All reported pair-symmetry residuals in archived `vacancy_convergence_*.json` files are computed with the wrong sign (patch P1). The stored `gamma_min` values are unaffected, but the `pair_residual` columns should not be used.

## 2. Definite code bugs and supplied patches

Apply patches individually with `git apply docs/audits/review_deepseek/<patch>` from the repository root. All six pass `git apply --check` against HEAD and are also mutually compatible as one set.

| ID | Location | Defect and impact | Patch |
|---|---|---|---|
| B1 | `scripts/vacancy_convergence.py:48` | Computes `gamma[n-1] - gamma[n]`; since `gamma[n]<0`, this is the sum of pair magnitudes (~`0.481` for SC M8 `p=.505`, `V_abs=1e6`) instead of the signed pair residual `gamma[n-1]+gamma[n]` (~`-0.00131`). Corrupts all stored `pair_residual` fields. | `p1_vacancy_pair_residual.patch` |
| B2 | `scripts/vacancy_energy_check.py:90-92` | JAX comparison hardcodes `make_tmm_fns(..., E=args.E)` with default regulator and prints `Vabsent=1e6`, ignoring the requested `--vacancies` list. Comparison is against the wrong regulator for every non-`1e6` row. | `p2_vacancy_energy_check.patch` |
| B3 | `runs/sc_benchmark.py:110-113`; `runs/sc_dilution.py:219-220`; `runs/bcc_dilution.py:207-208` | `sc_benchmark` builds `lam_by_W` from resumed `done_W` then immediately overwrites it with `{}`. Both dilution runners never prefill `lam_by_p` from resumed `done_p`. If a resumed mid-M run has no new points, `min(lam_vals)` crashes; otherwise the printed range covers only newly run points. | `p4_checkpoint_resume.patch` |
| B4 | `scripts/validate_solver.py:154-159` | `compare_one` receives `absent_energy` and passes it to the NumPy reference, but omits it from `make_tmm_fns`, so actual uses the config default while reference uses the requested value. | `p3_validate_solver_absent_energy.patch` |
| B5 | `src/config.py:46-49` | `ABSENT_ENERGY=1e6` conflicts with production default `1e7` in `runs/llm_chaos_scan.py:121-122` and `docs/audits/solver_validation.md:101`. Archived SC data were generated at `1e6`, so changing this default requires keeping the archive/systematic distinction explicit. | `p5_absent_energy_default.patch` |
| B6 | `scripts/convergence_scan.py:38-41,50-55` | Ignores regulator entirely (always config default) and omits `absent_energy` from JSON rows. A length scan at production `1e7` cannot be reproduced from its own output, and scans silently used `1e6`. | `p6_convergence_scan_regulator.patch` |

Additional code/validation defects found but left as analysis fixes rather than one-line patches:

- **Checkpoint resume also changes random streams.** In `sc_benchmark.py:118-119`, `sc_dilution.py:225-226`, and `bcc_dilution.py:213-214`, remaining points after a mid-M restart start from the initial `rng` state, so resumed `W`/`p` points reuse the split stream already used for earlier points. This does not bias a point mean by itself, but correlates resumed points with already-saved points and makes a resumed run differ from an uninterrupted one. New production runs in `llm_chaos_scan.py:186-212` avoid this by deriving deterministic per-`(M,index)` keys with `fold_in`.
- **`load_lambda_samples` contract violation.** `src/io_utils.py:120-121` returns a Python list when realization counts differ, but `analysis/fss_analysis.py:25-27` and `analysis/analyze_bcc_anderson.py:24-26` index `samples[keep]` as an ndarray. `analysis/validate_fss_pipeline.py:28-35` handles both; the other two callers will fail on mixed-`N` inputs.
- **`scripts/validate_solver.py:142-151` twist check is vacuous.** Both `physical_twist=True` and the legacy branch compare `v` with `v.conj().T` after `v` is already Hermitian; it verifies a mathematical identity, not that the implemented backward block matches the intended twist. Direct comparison of actual vs reference transfer matrices is the meaningful test.
- **`runs/llm_chaos_scan.py:217-221` partial-batch compile.** If `n_real % batch_size != 0`, the final chunk has a different batch shape and triggers a second XLA compilation; pad the last chunk and slice off padding. A `--max-points` smoke test can also terminate with `RuntimeError("No complete width to assemble")` (`lines 241-246`) whenever no width has all grid points. `config_hash` is stored only for `complete_M[0]` (`line 255`), not per width/point.
- **Stale script metadata/logging.** `runs/sc_dilution.py:9` says `M∈{4,6,8,10}` while `:68` uses `[8,10,12,16]`; its saved metadata (`:272-274`) omits `p_q`/`nu`, yet `runs/bcc_dilution.py:136-139` reads those keys from `sc_dilution.h5` and prints `N/A`. `runs/bcc_dilution.py:67` uses mixed widths `[4,6,8,10]` (twisted M4,8 plus untwisted M6,10) and `:192` unconditionally prints "BCC complex128" although untwisted widths now use real float64.
- **Legacy fitter and figure defects.** `src/fss.py:171-174` enforces `<6` points only when `x_range` is supplied; `:213` clamps `dof=max(1,...)`; `:249` fixes the bootstrap seed; `:258-262` re-optimizes only with Nelder-Mead from one start. `src/fss.py:332,354` hardcodes one correction in `scan_fss_windows` even if `y_irrel=0`, making its `dof` off by one. `src/fss_vp.py:201-204` uses a single local start with `max_nfev=300` and ignores the returned convergence flag in bootstrap, so reported statistical intervals are conditional on local convergence. `analysis/plot_publication_corrected.py:18,156-158,174-194` uses legacy `fit_fss` with `y=1.12`, loads the duplicate `sc_dilution.h5`, fits `M=8,10,12` but collapses only `M=10,12`, and uses all stored `x` values in the collapse rather than the fit window. `analysis/length_extrapolation.py:12-46` fits unweighted means only, ignoring `lambda_stderr` and the paired-difference errors recorded by `convergence_scan.py:60-61`.

## 3. Model/definition inconsistencies and stale claims

- **SC dilution mask vs documentation/BCC.** `src/lattice.py:22-26` says dilution is encoded solely in the onsite energy and `V` is static for both lattices. BCC keeps `V` dense/static (`src/lattice.py:182-188`), but SC masks in-plane hopping with `hop_mask=outer(mask,mask)` (`:154-156`) while interlayer `V=-tI` remains static. This is a definition mismatch between SC and BCC and between code and docstring. At `V_abs=1e7`, relative `gamma_min` differences between the SC `hop_mask` and static in-plane hopping at `p=.48` were about `3.46%` (`M=4`), `0.75%` (`M=6`), and `5.5e-5` (`M=8`) in pure-NumPy checks. It is small at usable widths but must be documented and not mixed silently with BCC conventions.
- **BCC widths/boundary conditions.** Production policy is odd, untwisted widths, matching the cited BCC benchmark convention. The legacy `[4,6,8,10]` list mixes twisted (`M=4,8`) and untwisted (`M=6,10`) boundary conditions in one FSS fit, so those data cannot support a single-boundary-condition asymptotic claim. The new `M=9,11,13` plan is consistent, but must add a fourth width (or justify why three suffice; see §7).
- **Estimator wording.** `docs/methodology.md` and the manuscript describe `1/(M⟨γ_min⟩)` while implementations and stored data use `⟨1/(Mγ_min)⟩`; the difference is small (~0.05–0.11% at representative archived points) but nonzero at quoted precision. Update prose or store both if desired.
- **Other stale docs.** `docs/methodology.md` says 80 benchmark points where the window contains 76 (`docs/audits/archived_data_audit.md:144,157`), quotes `σ(Λ)≈1e-4` while archived errors near the SC dilution crossing are `~4e-4–1.5e-3` (`docs/audits/manuscript_physics_audit.md:155`), and describes BCC `V` as non-symmetric/complex for real `E` even though untwisted BCC is real symmetric (`docs/methodology.md:50-54`). `data/sc_dilution.h5` is a byte-identical duplicate of `data/sc_dilution_E3p1.h5` (metadata `E=3.1`), not an `E=0` dataset; the existing publication script still loads it.

## 4. Finite-vacancy regulator and bar-length validity

### Vacancy regulator

Relative changes in `gamma_min` from archived `vacancy_convergence_*.json` (pair-residual fields invalid per B1; `gamma_min` fields usable):

| Case | `1e6→1e7` | `1e7→1e8` |
|---|---:|---:|
| SC M6, `p=.505` | `+0.403%` | `+0.403%` |
| SC M8, `p=.48` | `+0.216%` | `+0.214%` |
| SC M8, `p=.505` | `+0.0001%` | `~0` |
| SC M8, `p=.54` | `-0.0885%` | `-0.0047%` |
| BCC M9, `E=3.1`, `p=.50` | `-0.149%` | `-0.016%` |
| BCC M9, `E=4.13`, `p=.50` | `-0.044%` | `-0.0077%` |

`M=8` SC converges rapidly at `p=.505` but has persistent ~`0.2%`/decade drift at `p=.48`; M6 is not converged (~`0.4%`/decade). BCC M9 is substantially converged by `1e7` at both tested energies, while BCC M7 is known less converged. Therefore: production `V_abs=1e7` is defensible for SC `M≥8` and BCC `M≥9` **only with `1e8` repeats and a reported residual systematic**, especially at the lower-`p` edge of the SC fit window. Archived SC data at `1e6` cannot be mixed with new `1e7` data in one fit without quantifying/removing that shift. M14/M13 regulator convergence has not been tested and should be checked directly rather than inferred from M8/M9.

### Bar length

Archived paired scans (`results/sc_length_extrapolation.json`, `results/bcc_length_extrapolation.json`; unweighted mean-only fits, and BCC scan at `V_abs=1e6` with `auto` QR):

| Case | `L=1000` | `3000` | `10000` | `20000` | `50000` | fitted `λ∞` (fixed α=1 / free α) |
|---|---:|---:|---:|---:|---:|---:|
| SC M10, `p=.505` | 0.502659 | 0.533759 | 0.542176 | 0.544469 | 0.546700 | 0.547265 / 0.546517 (`α≈1.091`) |
| BCC M7, `p=.50` | 2.591241 | 2.787778 | 2.876911 | 2.899895 | 2.907818 | 2.909874 / 2.924584 (`α≈0.827`) |

- SC `L=10000` is ~0.8% below `L=50000` and ~0.9% below the fitted limit; even `L=20000` is ~0.4–0.5% low. The paired `20000→50000` increase is `0.00223±0.00077` (~2.9σ). The statement in runner comments that `L=10k` is converged is not valid at precision relevant to the quoted `p_q` error.
- BCC M7 shows a similar positive trend (`20000→50000`: `0.0079±0.0071`, ~1.1σ), though `N=100` limits the paired significance. The `L=1000/3000` points are additionally contaminated by the auto one-pass QR transient below; the unweighted fit including them is not a reliable extrapolation.
- **QR transient warning:** archived `results/solver_length_validation_t4.json` shows BCC M6 `auto` vs Householder relative `gamma_min` differences of **45.2% at L=1000**, **10.2% at L=3000**, and `4.5e-5` at `L=10000`. SC classical/auto agreement is `~1e-9` at tested lengths, but BCC short-L auto validation is not trustworthy. Do not use auto-QR short-L BCC points for length extrapolation; use Householder for short-L checks or fit only validated `L≥10000`.
- Archived SC E3.1 pair-symmetry residual max is `0.323` versus `0.002` for the benchmark, consistent with one-pass QR orthogonality loss and requiring validation of the production widths, not just M4/M6 at L=10000.
- `qr_interval=2` changes SC M8 `gamma_min` by ~`0.17%` at `V_abs=1e7` despite being algebraically exact, whereas Householder interval-2 matches full QR much more tightly. Treat two-step results as a controlled numerical optimization requiring full-QR repeats.

## 5. Realistic performance recommendations

Archived benchmark summaries (Spark/T4, `L=1000`; `compile` is first-call compile+warmup, `runtime` is warmed best time):

| Device/case | QR / interval | `N` | Compile (s) | Runtime (s) | Realizations/s |
|---|---|---:|---:|---:|---:|
| Spark SC M10 | auto / 1 | 50 | 30.22 | 29.35 | 1.70 |
| Spark SC M10 | auto / 1 | 100 | 90.49 | 89.72 | 1.11 |
| Spark SC M10 | auto / 1 | 200 | 194.91 | 194.29 | 1.03 |
| Spark SC M10 | auto / 2 | 100 | 50.32 | 48.84 | 2.05 |
| Spark SC M10 | Householder / 1 | 100 | 104.35 | 103.23 | 0.97 |
| Spark SC M10 | Householder / 2 | 100 | 56.32 | 54.95 | 1.82 |
| Spark BCC M7 | auto / 1 | 100 | 8.74 | 7.99 | 12.52 |
| Spark BCC M7 | auto / 2 | 100 | 6.04 | 4.67 | 21.40 |
| Spark BCC M7 | Householder / 2 | 100 | 15.31 | 13.91 | 7.19 |
| T4 SC M10 | auto / 1 | 100 | 113.85 | 118.32 | 0.85 |
| T4 SC M10 | auto / 2 | 100 | 71.39 | 68.89 | 1.45 |

- **Batch size matters:** Spark SC M10 batch 50 is ~1.5× faster per realization than 100 and ~1.65× faster than 200; compile time also drops. Benchmark per `(lattice, M, device)` before production and keep batch shape fixed. Pad a short final chunk in `llm_chaos_scan.py` to the production batch shape so the last chunk does not trigger another long XLA compile.
- **QR interval tradeoff:** `qr_interval=2` gives ~1.8× SC and ~1.7–1.9× BCC speedups on Spark, but changes `gamma_min` at the `1e-3` relative level in some SC/BCC tests and its M14 compile exceeded 2 h. Use it for pilots/bulk with matched full-QR repeats at final production points; benchmark compile feasibility at M11/13 before queuing long jobs. If numerical safety is the priority, Householder interval-2 is only ~12% slower than auto interval-2 for Spark SC M10 and far more accurate; for BCC M7 it is ~3× slower than auto interval-2, so test M11/13 before adopting.
- **Block-structured `T@Q`:** `T` is block triangular with identity/zero blocks; forming `T` and multiplying full `(2N,2N)` matrices does unnecessary dense work. Applying `T` as `[A Q0 - Q1; Q0]` with `A=V^{-1}(E-H_n)` (`N×N`) reduces the multiply from `8N³` to `2N³` scalar products (~4×), and avoids materializing `T`. This is exact and physics-preserving; implement behind a checksum/equivalence test using `benchmark_tmm.py` before production. Also avoid recomputing static matrices inside the loop and reuse the existing compilation cache.
- **Long runs:** keep per-point checkpoints/manifests (as in `llm_chaos_scan.py`), but fix the partial-batch compile and handle `--max-points` explicitly as a smoke mode rather than attempting final HDF5 assembly. Use deterministic `fold_in` point keys (already done in `llm_chaos_scan.py`) instead of sequential RNG state so resumed jobs reproduce uninterrupted streams.

## 6. Data sufficiency for paper figures and fits

### SC Anderson benchmark

- Available: archived `M=4,6,8,10`, 40 `W` values, `N=500`, `L=10000`; refit with VP and `y=2.8` gives `W_c≈16.48`, `ν≈1.573`, `χ²/dof≈2.65` (versus legacy `y=1.12`: `16.62`, `1.620`, `2.42`). This is adequate as a **benchmark/gate figure** after regenerating with the VP fitter and stating model spread, but not as a precision measurement: four widths spanning 2.5×, only one length, and model-dependent `W_c/ν` at the ~0.1–0.2 level. `analysis/plot_publication_corrected.py` must be replaced/updated to use the VP fit and frozen configuration.

### SC dilution (`E=3.1`)

- Current data are **not sufficient** for a paper threshold: archived `M=8,10,12`, `L=10000`, `N=500`, `V_abs=1e6`. VP `y=2.8` fits give `x_c≈0.514–0.517`, bootstrap 95% intervals excluding `0.50628`, `χ²/dof` up to `5.08` for order-2 (`1.48–1.51` for orders 3–4), and pairwise crossings `0.4822` (8–10), `0.4905` (8–12), `0.5022` (10–12). No asymptotic claim is justified.
- Planned `M=14` at `L=20000`, `N=500`, `V_abs=1e7` is the right next width, but **mixing it directly with archived M8/10/12 at L=10000/V_abs=1e6 is inconsistent** with the plan's own rule against mixing lengths/regulators without quantified systematics. Either regenerate at least the key archived widths at matched `L=20000, V_abs=1e7`, or measure and propagate the length/regulator shifts (a ~0.4% λ shift is comparable to the target `p_q` precision). Add a `V_abs=1e8` check at M14 and at the lower-`p` edge, and a length `L=50000` check at M14 near the crossing.
- Production grid should contain at least 11–13 fine points near the crossing plus 4–6 coarse points, with raw-realization bootstrap and y/order/window envelope. The currently noted M14 production list of 10 points from `0.48` to `0.54` is slightly below the plan's own minimum and should be expanded or justified. Add M16 only if the measured M14 drift remains larger than the statistical/systematic target.

### BCC Anderson benchmark

- Pilot `M=5,7,9`, `L=10000`, `N=100` is insufficient: VP order-2/3 fits give `W_c=20.65–20.66±0.10–0.11`, `ν=1.67–1.75±0.13–0.15`, `χ²/dof≈1.8`; `M=7–9` crossings are non-monotonic at `20.78`, `21.14`, `21.25`, and extrapolation error is `0.73`.
- Planned `M=7,9,11`, `L=20000`, `N=200` is a good start toward the `W_c≈20.85`, `ν≈1.6` benchmark, but three widths are minimal. Given the pilot's non-monotonicity, add `M=13` if resources allow (or commit to an explicit model/envelope statement), include a near-`W_c` `L=50000` length check, and use raw-realization bootstrap. No dilution regulator is relevant here (`p=1`).

### BCC dilution (`E=3.1` and `E=4.13`)

- Only pilots are queued; no production data exist. The planned elements—odd untwisted `M=9,11,13`, `L=20000`, `N=500`, `V_abs=1e7`, 11–13 near-crossing + 4–6 coarse `p` points, `L=50000` and `V_abs=1e8` repeats, full-QR repeats—are scientifically appropriate.
- **Gaps:** (i) `M=9,11,13` is only three widths; add `M=7` at production controls and regulator checks (or explain why three widths plus an external width-7 diagnostic suffices), otherwise correction exponent `y` and crossing drift cannot be separated robustly; (ii) both energies and the largest width `M=13` need explicit `L=50000`, `V_abs=1e8`, and full-QR checks, not just selected smaller widths; (iii) p-grid should be centered adaptively on the measured pilot crossing—N=50 M7/9 pilots may only locate it coarsely, so do not freeze the fine grid before inspecting the pilot crossings; (iv) monitor BCC short-width/long-bar QR residual and test `M=11/13` compile/runtime before committing large production queues.
- Existing length/regulator appendix data were generated with legacy settings (`V_abs=1e6`, `auto`, mixed/even widths, short-L BCC transient) and are not a substitute for these production repeats.

### Minimum decision rule before quoting final thresholds

1. At least four widths spanning a useful range, with pairwise crossing drift smaller than the quoted systematic and the largest width added without destroying fit stability.
2. Production `L` and `V_abs` systematics measured at the largest width (and lower-`p` edge for SC) with `1e8`/`L=50000` repeats; full-QR repeat at selected production points.
3. Raw-realization bootstrap plus y/order/window/model envelope reported separately; no mixing of `L`, `V_abs`, boundary condition, or lattice convention in one fit.
4. Figures generated from the exact stored fit configuration (VP fitter, fit window shown, raw and corrected curves labeled, all widths used in the fit shown in the collapse).

## 7. Priority actions

1. Apply patches P1–P6 (or equivalent fixes) and invalidate/recompute any `pair_residual` values from archived `vacancy_convergence` runs; standardize `V_abs=1e7` in production metadata and record it in every scan output.
2. Before launching the next production block, run targeted checks at the intended final widths: Householder vs `auto` QR at BCC M11/13 `L=20000`; `V_abs=1e7` vs `1e8` at SC M14 and BCC M13; `L=20000` vs `50000` at the largest widths; and Spark/T4 timing/compile tests for M11/13 and Householder interval-2.
3. Resolve the SC mixing issue: either regenerate matched `M=8,10,12` at `L=20000`, `V_abs=1e7`, or quantify and propagate the archived length/regulator shifts before combining with M14.
4. Add a fourth width to BCC dilution (and preferably BCC Anderson M13), expand/adapt the p grids to the stated minimum, and run the production checks for both BCC energies.
5. Replace legacy `fit_fss`/`y=1.12` usage in runners and publication plots with `fit_fss_vp` + raw-realization bootstrap, fix bootstrap convergence/start diagnostics, and remove stale `sc_dilution.h5`/`M=10,12`-only figure provenance.
