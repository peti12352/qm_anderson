# Independent physics & data-analysis review (review_hy4)

Date: 2026-12-28. Baseline: working tree at `2cd91b0` plus concurrent uncommitted campaign files.
Scope: numerical/physics correctness, archived-data support, publication-data sufficiency, high-value improvements. No GPU jobs started or killed; no shared production code or existing docs modified. Reproducible CPU-only checks are in `docs/audits/review_hy4/` (`regulator_test.py`, `archive_checks.py`, `make_patch.py`, `minimal_patches.diff`).

## Executive verdict

The solver and FSS machinery are fundamentally sound, and the production choices (odd untwisted BCC widths, `Vabs=1e7`, `qr_interval<=2`, variable-projection FSS with raw-realization bootstrap) are mostly well justified. Three issues matter for publication quality:

1. **The finite-V vacancy regulator is not converged for SC dilution at M=8 and M=10 at Vabs=1e7**, and the archived SC dilution data use `Vabs=1e6`, not `1e7`. Mixing archived and new SC dilution widths introduces a p-dependent ~0.3–0.7% bias in Λ_M, worth ~0.002–0.005 in p_q. BCC M>=9 is genuinely converged at `Vabs=1e7`.
2. **The BCC Anderson pilot cannot discriminate correction models with only three widths**: χ²/dof is ~1.8 for y=1.12, 2.8, 3.5 alike, while W_c moves 20.39 → 20.65 → 20.70. Calling `W_c=20.65±0.10` a "provisional pass" against 20.85 understates the model systematic (~0.15) and relies on choosing y=2.8. Planned M=7,9,11 at L=20000 is the minimum needed; M=13 is strongly recommended.
3. **Analysis bug**: `analysis/crossing_analysis.py` assumes equal realization counts and rectangular sample arrays, so crossing bootstraps on combined datasets with differing N (e.g. M=9 N=200 vs M=11 N=50) silently truncate or crash. Minimal patch supplied and verified.

Supporting strengths: odd-M BCC geometry is equivalent to the Eilmes–Fischer–Römer BCC lattice; twisted M=4k data are correctly excluded (they carry flux and break time reversal); classical GS QR agrees with Householder at production length and `Vabs=1e7`; `qr_interval=2` is accurate (~0.1%) while `>=3` overflows; raw-realization bootstrap in `src/fss_vp.py` reproduces the manuscript's SC Anderson errors exactly.

## 1. Physics and numerics

### 1.1 Transfer matrix, BCC geometry, boundary conditions
- SC: `T=[[(H-E)/t,-I],[I,0]]` with in-plane hopping among occupied sites; BCC: `T=[[V^{-1}(E-H),-I],[I,0]]`, `H` diagonal, `V_{ij}=-t` for `(dx,dy)=(±1,±1)`. Both are real symplectic (T^T J T = J) for untwisted widths, so Lyapunov exponents occur in ± pairs and the model is in the orthogonal class. Verified analytically and with independent NumPy transfer matrices.
- Odd-M BCC: our `V` eigenvalues are `{-4t cos(2πm/M) cos(2πn/M)}`; their magnitude multiset equals the Eilmes BCC interlayer coupling `4t|cos(πp/M)cos(πq/M)|` for odd M, and the clean band is `[-8t,8t]`. Production odd M is a valid single BCC bar with transverse period `M a` and `M²` sites/slice, matching the literature. Even M splits into four decoupled BCC sublattices in this convention (and Eilmes' connectivity is singular for all even M), so excluding even M is correct.
- Twisted widths `M ≡ 0 mod 4` use phase `exp(iπ(dx+dy)/(2M))` per bond, i.e. a transverse flux `Mφ=π/2` that is **not** gauge-removable. Such matrices are Hermitian-V but yield non-symmetric `V^{-1}(E-H)` and break time reversal (unitary class, ν≈1.43 vs 1.57). They must never be mixed with untwisted data; production avoids them.

### 1.2 Lyapunov estimator
`tmm.py:lambda_M` and `io_utils.save_run` store `Λ_M = <1/(M γ_min)>` over realizations, whereas the self-averaging theoretical localization length is `1/(M <γ_min>)`. Using raw archived gammas:

| Dataset | max relative difference | Effect on fit (order 3, y=2.8) |
|---|---:|---|
| `sc_benchmark.h5` | 0.13% (M=10) | W_c 16.47965 → 16.47532 (−0.0043), ν 1.57258 → 1.57333 |
| `bcc_anderson_pilot.h5` | 0.11% (M=9) | W_c 20.65343 → 20.64381 (−0.010), ν 1.7532 → 1.7478 |

The bias is small relative to current statistical/model errors but systematic and M-dependent, so it tilts FSS curves slightly. **Recommendation:** refit from stored raw gammas with `Λ_M = 1/(M <γ_min>)` (delta-method error `std(γ)/(√B M <γ>²)`), and state the estimator explicitly. This requires no new GPU time.

### 1.3 QR method and block optimization
- Independent NumPy classical-GS and Householder QR reproduce the archived production-length behavior (M=6, L=10000: identical γ_min to ~1e-5 at Vabs=1e5..1e8; M=8/10 agree similarly). Classical GS is safe at `Vabs=1e7`.
- `qr_interval=2` (multiply two transfer matrices before QR) reproduces full QR γ_min to 0.11% for M=6 at Vabs=1e7 and *improves* ± pairing (residual 0.0111 → 0.0036). `qr_interval=3` catastrophically overflows (`log(0)` in R diagonal) on the same case. The existing comment limiting intervals to 2 is correct; add an explicit runtime guard `if qr_interval > 2: raise ValueError` (currently only `<1` is checked in `make_tmm_fns`).
- Global Lyapunov pair symmetry is a useful accuracy monitor: archived BCC pilot γ_min pair residual ≈5e-5 (good), archived SC dilution ≈1e-3 to 4e-3, and at large Vabs the top of the spectrum loses pairing (`max|γ_i+γ_{2N-1-i}| ~ 1` at Vabs=1e8 for M=6/10) even when the γ_min pair remains ~5e-3.

### 1.4 Finite-V vacancy regulator (most important physics finding)
`eps = Vabs` on vacant sites, in-plane hopping to vacancies zeroed, but inter-layer `V` kept static. Thus a vacant site acts as a high-energy bridge giving residual second-order tunneling `~t²/Vabs`; `Vabs→∞` approaches hard site deletion.

Independent NumPy scans at **production length L=10000** with both CGS and Householder QR:

| Case | γ_min(Vabs=1e6) | γ_min(1e7) | γ_min(1e8) | drift per decade |
|---|---:|---:|---:|---:|
| SC M=6, p=0.505 | 0.347300 | 0.349155 | 0.351848 | +0.0018 (~0.5%) |
| SC M=8, p=0.480 | — | 0.306616 | 0.306863 | +0.00025 (~0.08%) |
| SC M=10, p=0.505 | 0.192603 | 0.193273 | 0.193962 | +0.00068 (~0.35%) |
| BCC M=9, p=0.45 (L=1500 paired) | 0.051228 | 0.052353 | 0.052382 | converged by 1e7 |

Key observations:
- SC M=6 drift is confirmed with Householder QR and persists at L=40000 (γ=0.33839 at 1e3 vs 0.34305 at 1e7): it is not a QR-method artifact; excluding M=4,6 is physically justified.
- **SC M=10 drifts more than M=8** (≈0.35% per decade in Λ at Vabs=1e7), so regulator convergence is non-monotonic in M and cannot be assumed from M=8 alone. The archived SC dilution files (`sc_dilution*.h5`) carry no `absent_energy` attribute and were produced by legacy `runs/sc_dilution.py`, which uses the `config.py` default `ABSENT_ENERGY=1e6`. New production scans use `1e7`. The resulting Λ_M offsets (~0.3–0.7% near the crossing; slope `d(Λ8−Λ10)/dp≈−0.6`) imply crossing shifts of order 0.002–0.005 in p — comparable to the target precision. **Do not combine archived M=8,10,12 with new M=14,16 in a single FSS fit without measuring or removing this offset.**
- For SC M=10, the pair residual grows linearly with log10 Vabs (2.8e-3 → 5.5e-3 from 1e4 to 1e8) in lockstep with γ_min drift; the symmetrized estimator `(γ_{N−1}−γ_N)/2` is nearly Vabs-independent (0.1906–0.1912). This suggests a substantial part of the M=10 drift is QR-induced pair-symmetry breaking at high condition number, not physical residual tunneling. For M=6 the symmetrized estimator still drifts, so both effects exist. A definitive test is an exact site-deletion reference (recursive Green's function transmission) at small M, or extended-precision / reorthogonalized QR scans at production L.
- BCC M=9 at `Vabs=1e7` is converged to <0.08% between 1e7 and 1e10, while `1e6` is off by up to 2.7% at p=0.45. The production `Vabs=1e7` choice is well calibrated for BCC M>=9.
- `scripts/convergence_scan.py` now accepts `--absent-energy` but defaults to `src.config.ABSENT_ENERGY = 1e6`; existing BCC/SC length-extrapolation JSONs (e.g. `results/conv_bcc_m7_long_x11.json`) used that default, not the production `1e7`. Pass `--absent-energy 1e7` explicitly in all production-length checks.

### 1.5 FSS variable projection and bootstrap
- `src/fss_vp.py` correctly profiles out polynomial and correction coefficients by weighted least squares, leaving `(x_c, ν[ , y])` nonlinear, with multistart and raw-realization bootstrap. Verified: raw bootstrap of `sc_benchmark.h5` at y=2.8 gives `W_c=16.47965±0.00958`, `ν=1.57258±0.00661`, matching the manuscript (±0.00944, ±0.00662).
- Caveats: (i) with `x_range` given, `x_c` is bounded to that window, which can bias fits if the critical point lies near an edge; widen the optimization bounds beyond the fit window. (ii) Bootstrap refits use one start and `max_nfev=300`, which can miss alternative minima and underestimate errors in multimodal problems. (iii) With <=3 widths, y is not identifiable: on the BCC Anderson pilot, χ²/dof ≈1.80–1.87 for y=1.12, 2.8, 3.5 (essentially indistinguishable), while W_c shifts 20.39 → 20.65 → 20.70. (iv) Legacy `src/fss.py` uses Gaussian noise on means and single-start Nelder-Mead; prefer `fss_vp` everywhere.
- The single-correction form `b·M^{-y}` with constant amplitude is a truncation of the Slevin–Ohtsuki expansion (`M^y F_1(u)` with w-dependent irrelevant field). With >=4 widths, fit y freely or compare multiple best-fit models and report the envelope, as in Eilmes et al.

### 1.6 Crossing analysis (clear bug, minimal patch provided)
`analysis/crossing_analysis.py:bootstrap_crossing` sets `n_real = s1.shape[1]` and uses it to resample **both** widths; combining files with unequal realization counts silently truncates the larger array (or raises IndexError). `find_crossings` also assumes rectangular `data["samples"]`, whereas `load_lambda_samples` returns a Python list of ragged arrays when realization counts differ across `(M,x)` points. `docs/audits/review_hy4/minimal_patches.diff` fixes both (applies cleanly with `git apply --check`; tested on synthetic ragged data with N=100 vs N=200). Note also that `find_crossings` requires identical x grids across widths, so combining separately-produced HDF5 files needs a common grid or interpolation.

## 2. Do existing data support the claims?

- **SC Anderson benchmark (`y=2.8`, W_c=16.47965, ν=1.57258)**: reproducible and consistent with literature at ~0.4% in W_c. But χ²/dof=2.65 (Q≈1e-10) and W_c varies 16.46–16.62 over y=1.12..3.5, so the error is model-dominated; the manuscript's "broad validation, not precision determination" wording is appropriate.
- **BCC Anderson pilot (W_c≈20.65±0.10, ν≈1.75±0.15)**: only 3 widths (5,7,9), 9 W values, N=100, L=10000. Raw crossings are non-monotone (5,7 at 21.14; 7,9 at 20.78, 21.14, 21.25), and y-choice alone moves W_c by 0.31, larger than the quoted ±0.10 statistical error. At y=1.12, W_c=20.39 (≈2.4σ below 20.85); at y=2.8, 20.65 (≈2σ below). The data are compatible with literature only within the model/systematic envelope, not at the quoted statistical precision. Describing this as a "provisional pass" is defensible only with the explicit y-model systematic attached.
- **SC dilution pilot**: confirmed prior findings (crossings 0.482239 for 8,10 and 0.502232 for 10,12; no asymptotic p_q or ν; archived Vabs=1e6 and L=10000). The current manuscript wording correctly withdraws `p_q=0.51670`.
- **BCC geometry/symmetry validation**: clean Bloch limits, band edges, real symplectic untwisted path, and smooth Λ(W) establish operational correctness; the Anderson benchmark is not yet a precision validation.

## 3. Data needed for publication-quality figures, and sufficiency of planned runs

Minimum requirements (consistent with `docs/audits/figure_data_plan.md`, with additions):

| Figure / result | Needed | Planned | Verdict |
|---|---|---|---|
| SC Anderson crossing/collapse | existing M=4,6,8,10, refit y=2.8 + model envelope | available | sufficient for validation figure |
| BCC Anderson benchmark | **≥4 odd widths M=7,9,11,13**, L=20000, N≥200, common W grid W=20.3..21.5 (13–17 points), multi-model/y-envelope | M=9 active, M=7 & M=11 queued; M=13 not planned | **insufficient**: 3 widths cannot constrain y; add M=13 or fix y from a documented multi-model analysis |
| BCC dilution E=3.1 & E=4.13 | **≥4 odd widths M=9,11,13,15**, Vabs=1e7, L=20000 (L=50000 at largest), N≥500, fine p grid (Δp≈0.005–0.01) bracketing measured crossing + coarse points; pilot first to locate crossing | pilots M=7,9 N=50 on coarse 0.04 grid; production M=9,11,13 N=500 L=20000 | **minimum but tight**: 3 widths again leave y unidentifiable; pilot grid too coarse to bracket a narrow crossing; add M=15 or fix y from BCC Anderson and widen p range around the pilot crossing |
| SC dilution size convergence | ≥4 widths at **consistent Vabs and L** (e.g. M=8,10,12,14,16 all Vabs=1e7, L=20000) | M=14 pilot (N=100) + M=14/16 production at Vabs=1e7; archived M=8,10,12 are Vabs=1e6, L=10000 | **insufficient as planned**: must re-run M=8,10,12 at production settings or quantify and correct the Vabs/L offset at overlapping p points |
| Appendix (L, QR, Vabs systematics) | L=20000 vs 50000 at largest width, full-QR repeats at ≥1 point per lattice/energy, Vabs=1e7 vs 1e8/1e9 at selected dilution points | partly available; repeats pending | pending; note existing length scans used Vabs=1e6 |

Note the long-GPU constraint: no new long GPU jobs should be started on x11 or spark now; the above additions should be queued only after active campaigns finish.

## 4. Concrete high-value improvements (prioritized)

**P0 — zero-GPU fixes (do before any new figure/fit):**
1. Switch all FSS and crossing analyses to the self-averaging estimator `Λ_M = 1/(M <γ_min>)` computed from stored raw gammas (delta-method errors), and document it consistently.
2. Apply `minimal_patches.diff` to `analysis/crossing_analysis.py`; enforce `qr_interval <= 2` in `src/tmm.py`; pass `--absent-energy 1e7` explicitly in all `convergence_scan.py` invocations.
3. Attach a y/model systematic to the BCC Anderson pilot statement (W_c = 20.39..20.70 across y=1.12..3.5) instead of relying on the ±0.10 statistical error.

**P1 — targeted short/numerical checks (CPU or short GPU, no long jobs):**
4. Regulator convergence at production L with Householder or reorthogonalized MGS for SC M=8,10,12 and BCC M=9 over Vabs=1e6..1e9, reporting both γ_min and symmetrized `(γ_{N−1}−γ_N)/2`; calibrate an exact-deletion recursive-Green's-function reference at M=4..6 to decide whether M=8/10 can be included and what Vabs is needed.
5. Add a cheap continuous diagnostic to production runs: fraction of realizations with `|γ_{N−1}+γ_N| > 5e-3` and `max|γ_i+γ_{2N−1−i}|`, so numerical conditioning is tracked automatically.

**P2 — statistical/model robustness:**
6. Use the Slevin–Ohtsuki-style expansion (w-dependent irrelevant field, several low-order models) and multi-model best-fit averaging rather than a single fixed y; report crossing drift and largest-width addition next to every threshold; widen `fss_vp` x_c bounds beyond the fit window and use multi-start in the bootstrap.
7. Use paired keys across L values (already in `scripts/convergence_scan.py`) for low-variance length convergence, and full-QR repeats at selected production points to bound the two-step-QR systematic (~0.1–0.17% in γ).

**P3 — optimization:**
8. For M=14,16 (dim=392,512) the two-step-QR kernel reportedly failed to compile within 2h; keep full QR with persistent XLA cache there, and benchmark Householder `jnp.linalg.qr` vs reorthogonalized MGS at the target batch size before committing long runs. The main parallelism is `vmap` over realizations (batch 50); no within-bar parallelism is possible.
