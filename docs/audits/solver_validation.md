# Solver and analysis validation

Date: 2026-12-27 (updated 2026-12-28 with the positive-mode solver optimization). This records the independent checks performed before new production simulations. The archived-data and manuscript audits are in `archived_data_audit.md` and `manuscript_physics_audit.md`.

## 1. What was checked

1. Clean-lattice Bloch limits for SC and BCC transfer matrices.
2. Identical-disorder comparisons against an independent NumPy Householder-QR implementation.
3. QR-method and bar-length convergence at the production length `L=10000`.
4. Raw archived Lyapunov statistics, crossings, and finite-size fits.
5. A new variable-projection FSS implementation against the legacy optimizer and synthetic data with known parameters.

Scripts:

```bash
python scripts/validate_solver.py
python scripts/validate_length.py --lengths 1000,3000,10000
python analysis/validate_fss_pipeline.py --bootstrap 200
python -m pytest tests/ -m 'not slow'
```

GPU runs were launched through an interpreter symlink named `LLM_chaos`; `nvidia-smi` reports the process as `LLM_chaos`. The independent-reference test suite passes all seven checks, including production-length QR agreement, two-step QR agreement, clean-lattice limits, and M=8 vacancy-regulator convergence.

## 2. Clean-lattice references

For SC, the clean band is `[-6t,6t]`. Outside the band, the smallest positive Lyapunov exponent is

\[
\gamma_{\min}=\operatorname{arcosh}\frac{|E|-4t}{2t}.
\]

For BCC, the clean band is `[-8t,8t]`, and outside the band

\[
\gamma_{\min}=\operatorname{arcosh}\frac{|E|}{8t\,c_{\max}},
\]

where `c_max=1` for untwisted boundaries and `c_max=max_k cos^2(k+pi/(2M))` for the twisted convention in `src/lattice.py`.

At `L=5000`, the observed errors were:

| Case | Calculated gamma | Analytic gamma | Absolute error |
|---|---:|---:|---:|
| SC, M=4, E=10 | 1.76303331 | 1.76274717 | 2.86e-4 |
| BCC, M=6, E=10 | 0.69344675 | 0.69314718 | 3.00e-4 |
| BCC twisted, M=4, E=10 | 0.93012587 | 0.92993892 | 1.87e-4 |

These checks validate the hopping normalization, bandwidth, transfer-matrix sign, and twisted-boundary dispersion.

## 3. QR and production-length validation

### Simple cubic

The archived implementation uses one-pass classical Gram-Schmidt. At `L=10000`, for the same dilution realization, its `gamma_min` agrees with Householder QR to:

| Case | Relative difference |
|---|---:|
| SC M=6, E=3.1, p=0.50 | 7.4e-9 |
| SC M=8, E=3.1, p=0.505 | 2.1e-9 |

The archived SC solver is therefore numerically validated for the tested production setup. Large +/- pair residuals at finite L are not by themselves a failure criterion for `gamma_min`; the direct QR comparison is the relevant test.

### Finite-length drift of the ensemble mean

QR-method agreement does not imply that `L=10000` is asymptotically long. Paired scans using identical disorder keys found:

| Case | Lambda(L=1000) | Lambda(L=3000) | Lambda(L=10000) | Change 3000 -> 10000 |
|---|---:|---:|---:|---:|
| SC M=10, E=3.1, p=0.505, N=100 | 0.502659 | 0.533759 | 0.542176 | 1.58% |
| BCC M=7, E=3.1, p=0.50, N=100 | 2.591241 | 2.787778 | 2.876911 | 3.20% |

The BCC extension to `L=20000,50000` gives `Lambda=2.899895` and `2.907818`, respectively. The 0.273% change is only about 1.1 paired standard errors, while `L=10000` is about 1.1% below `L=50000`. A five-length extrapolation gives `Lambda_inf=2.9099` for a fixed `1/L` correction and `2.9246` for a free power `L^-alpha` with `alpha=0.827`. Thus `L=20000` is a reasonable production candidate for BCC, with `L=50000` retained as a convergence check.

The paired mean differences are several standard errors, so this is a real finite-length effect. Extended `L=20000,50000` scans are required before choosing the production length. The archived data remain valid at their stated finite length, but their threshold fits must carry an L-convergence systematic.

As a reproducibility check, the new deterministic SC M=10 run at `p=0.505`, `L=10000`, N=100 gives `Lambda=0.542176 +/- 0.001482`; the archived N=500 value at the same point is `0.543220 +/- 0.000634`. The difference is about 0.6 combined standard errors.

For the Anderson benchmark at W=16.54, the new M=10 L=20000 run gives `Lambda=0.575362 +/- 0.000937`, compared with `0.576440` interpolated from the archived L=10000 data, a 0.19% decrease. This is small but measurable; the L=50000 point is running.

### Body-centered cubic

At short lengths, different valid QR algorithms can produce different finite-length estimates because the Lyapunov spectrum has not yet equilibrated. This was observed for complex BCC matrices and is not a physics discrepancy.

For the untwisted real BCC path at `L=10000`:

| Case | MGS/legacy gamma | Householder gamma | Relative difference |
|---|---:|---:|---:|
| BCC M=6, E=3.1, p=0.80 | 0.0353546110 | 0.0353541342 | 1.35e-5 |

The complex reorthogonalized MGS path also agreed with Householder QR for M=6 at `L=10000` to `4.5e-5` before the real-dtype optimization.

Twisted widths divisible by four show slow QR-transient convergence and are not used for production. Production BCC calculations will use odd, untwisted widths, matching the boundary-condition choice of Eilmes, Fischer, and Römer (2008). This also permits real `float64` arithmetic and the fast validated QR path.

### Vacancy-energy regulator

The finite onsite energy used for vacant sites is a numerical regulator and must be converged separately from QR and bar length. Exact deletion produces zero-transmission cuts at fixed width, so the finite-V calculation is a controlled binary-alloy regularization rather than an exact hard-deletion finite-strip spectrum. The physically relevant limit is obtained by increasing both transverse size and the regulator. Extended-precision and Householder checks show:

- M=4 is strongly regulator-dependent; M=6 changes by about 1.8% between `Vabs=1e6` and `1e8`.
- SC M=8 at p=0.505 is converged: `gamma_min` changes by less than `1e-7` relative over `Vabs=1e5..1e8`.
- SC M=8 at p=0.48 changes by about 0.43% from `Vabs=1e6` to `1e8`; at p=0.54 the change is about 0.09%.
- BCC M=9 at p=0.50 changes by about 0.17% from `Vabs=1e6` to `1e8`; BCC M=7 is less converged.

Production dilution runs therefore use `Vabs=1e7`. Precision SC fits use M>=8 and precision BCC fits use M>=9 unless a larger-regulator check is performed. Archived M=4,6 dilution data are retained as historical diagnostics but are not used for asymptotic thresholds. At `Vabs=1e7`, SC M=8 classical and Householder QR agree to about `1e-6` relative in `gamma_min`.

An independent review found that SC M=10 can drift by about 0.35% per decade in Vabs, more than M=8 at some points. This is treated as a first-class systematic: matched M=8,10,12 controls at L=20000/Vabs=1e7 and Vabs=1e8 repeats are queued, and archived Vabs=1e6 data will not be combined blindly with production data.

## 4. FSS analysis validation

`src/fss_vp.py` profiles out all linear polynomial and correction coefficients. Only `(x_c, nu)` and optionally `y` are optimized. Tests recover known synthetic parameters, including a freely fitted irrelevant exponent when the size range and signal make it identifiable.

On the archived SC Anderson data (`M=4,6,8,10`, `W in [15,18.5]`, quartic scaling function):

| Fixed y | W_c | nu | chi2/dof |
|---:|---:|---:|---:|
| 1.12 (legacy empirical) | 16.61738 | 1.62045 | 2.416 |
| 2.8 (literature-motivated) | 16.47965 | 1.57258 | 2.651 |

The literature-motivated correction exponent gives `nu=1.5726`, consistent with the modern SC Anderson benchmark `nu=1.572`, while the legacy `y=1.12` pushes the exponent high. The legacy value should therefore not be treated as a physically established correction exponent.

A 200-resample bootstrap of the stored realizations for the legacy central fit gives standard deviations `0.01596` in `W_c` and `0.00777` in `nu`. The new fitter reproduces the legacy central optimum but avoids its local-minimum failures.

For the archived SC dilution data, no stable asymptotic threshold emerges. With `M=8,10,12`, `p in [0.46,0.54]`, and `y=2.8`, the fit gives `p_q=0.51455`, `nu=1.5697`, `chi2/dof=1.485`. This is still above the published `0.50628` and must be treated as a finite-size pilot result. The two-width `p_q=0.51670` is not a controlled measurement.

## 5. Performance

On the DGX Spark, SC M=10, L=1000, N=100:

| QR method | QR interval | Time (s) | Relative gamma difference from default |
|---|---:|---:|---:|
| classical GS | 1 | 89.72 | - |
| classical GS | 2 | 48.84 | 3.5e-6 |
| Householder | 1 | 103.23 | <1e-12 |
| Householder | 2 | 54.95 | <1e-12 |

Two-step QR gives about a 1.8x speedup for SC. BCC M=7 also speeds up by about 1.7x, with a 0.095% change in the N=100 mean `gamma_min`. At the production regulator `Vabs=1e7`, an SC M=8 test changes `gamma_min` by 0.17%, so two-step QR is used for pilots and large scans while selected final points are repeated with full QR as a numerical systematic. The M=14 log initially remained at "compiling" during the first full point, which led to premature interruptions. With separate warmup logging, the M=14 two-step kernel completes warmup in 18.8 s; the long delay was first-point execution, not compilation. M=14 therefore uses two-step QR for bulk production, with full-QR controls queued for selected points. At the first M=14 point, 8 of 100 realizations developed an infinite most-negative exponent in the two-step product, while `gamma_min` remained finite in every realization; full-QR checks at p=0.48,0.50,0.54 will determine whether the bulk observable is unaffected. Batch size 50 has higher throughput than 100 or 200 for SC M=10, so production uses batch size 50 unless a larger-width benchmark shows otherwise.

The Tesla T4 is roughly 1.3-1.9x slower than the DGX Spark for the SC cases measured, depending on width. Both GPUs are useful; the Spark is preferred for the largest widths.

## 6. Positive-mode thin QR optimization (2026-12-28)

### Exact equivalence argument

The production QR paths (`auto`, `classical`, `mgs`) orthogonalize columns sequentially. For the full `2N`-column QR of `T @ Q`, column `j < N` only depends on columns `<= j`; the trailing negative-mode columns `N..2N-1` are never used to construct or update the first `N` columns. Therefore propagating only the first `N=M^2` columns from initial `Q_0=[I_N;0]` produces the same positive Lyapunov exponents and the same `gamma_min` as the full solver. The block action `T [Q_top; Q_bot] = [A Q_top - Q_bot; Q_top]` avoids materializing the full `2N x 2N` transfer matrix. This is an algebraic reduction, not a physics approximation.

### Validation and benchmark evidence

The integrated option is `make_tmm_fns(..., positive_modes=True)` and runner flag `--positive-modes`. On T4 with fixed keys and identical settings:

| Case | Full time (s) | Positive-mode thin time (s) | Speedup | Max positive-mode diff |
|---|---:|---:|---:|---:|
| SC M=10, E=3.1, p=0.505, L=1000, N=20, k=2 | 12.697 | 2.287 | 5.55x | 0.0 (bitwise) |
| BCC M=11, E=4.13, p=0.48, L=1000, N=20, k=2 | 21.332 | 5.123 | 4.16x | 0.0 (bitwise) |

The same exactness was found on BCC Anderson M=11 (E=0, W=20.9, p=1) at 4.16x. CPU fast tests verify bitwise/deterministic agreement of all positive modes and HDF5 round-trip for both SC and untwisted BCC. Positive-mode arrays are stored as `(N_real, N)`; `gamma_min` remains index `N-1`, and `lambda_M`, `save_run`, `load_lambda`, and `load_lambda_samples` support both `(N_real, N)` and `(N_real, 2N)` layouts. Run metadata includes `positive_modes` and `spectrum_columns`.

The explicitly requested `qr_method="householder"` thin comparison is not bitwise exact: Householder QR is not column-sequential, and the different rounding trajectory gives finite-L differences (about 3% in `gamma_min` at L=1000 on the SC test). Production uses the validated sequential `auto` path, where positivity-mode equivalence is exact. `positive_modes=True` should not be mixed with Householder QR for production.

Two additional QR accelerations were prototyped and rejected: blocked one-pass Gram-Schmidt was slightly slower and much less accurate on ill-conditioned dilution products (large per-realization deviations in `gamma_min`), and CholeskyQR2 produced non-finite results because the vacancy-regulator transfer products are too ill-conditioned for a Cholesky factorization. No unvalidated QR variant was retained in `src/tmm.py`.

### Additional SC convergence results (2026-12-28)

- SC Anderson M=10, W=16.54, N=100: `Lambda(L=20000)=0.57536192 +/- 0.00093729`; `Lambda(L=50000)=0.57553480 +/- 0.00061706`; relative change `+0.030%`, paired difference `0.000173 +/- 0.000724`. The bar-length drift at L=20000 is negligible for the Anderson check.
- SC M=14 dilution at E=3.1, p=0.50, L=20000, N=100: two-step QR `Lambda=0.50981520 +/- 0.00099893` versus full-QR control `Lambda=0.50796149 +/- 0.00105583` (nominal -0.36%, about 1.25 combined sigma). Keep this as a QR systematic and repeat selected points with full QR.
- Matched SC controls at L=20000/Vabs=1e7 are complete for M=8, M=10, and M=12 (p=0.50..0.515). M=12 values are `0.51203951` (p=0.50), `0.54760137` (p=0.505), `0.58786089` (p=0.51), and `0.62683442` (p=0.515), i.e. +0.16% to +0.62% relative to the archived L=10000 inputs. The matched M=10-M=12 crossing is 0.50107 versus 0.50209 for the archived pair.
- BCC Anderson M=7,9,11,13 production FSS (L=20000, N=200, y=2.8) gives `W_c=20.7631 +/- 0.0421`, `nu=1.5588 +/- 0.0523`, `chi2/dof=0.946` at quadratic order, with quartic `W_c=20.7554`, `nu=1.5381`; consistent with literature `W_c=20.85(1)`, `nu=1.61(1)` and stable against polynomial order. See `results/bcc_anderson_four_width_production.json`. M=13 used full-QR (`qr_interval=1`) positive-mode control.
- Preliminary size-convergence analysis combining archived M=8,10,12 (L=10000, N=500) with the M=14 pilot (L=20000, N=100, two-step QR) lowers the VP fixed-y=2.8 fits by about `0.003` (e.g. `x_c ~ 0.5115` versus `0.5145` for archived widths) and gives raw crossings `M8-M10=0.48224`, `M10-M12=0.50223`, `M12-M14=0.49873`. This mixed-length/mixed-QR pilot result is not a production threshold; M=14 production (L=20000, N=500) and matched M=12 controls are running. See `results/sc_size_convergence_with_M14_pilot.json`.

## 7. Additional exact and statistical optimizations (2026-12-29)

- Exact length-prefix reuse: `make_tmm_fns(..., record_lengths=(...))`
  propagates once to the largest requested length and returns exact Lyapunov
  prefixes. Temporary QR at non-QR boundaries reproduces separate-run arithmetic
  without altering the continuing schedule. CPU tests and SPARK GPU checks are
  bitwise identical for qr_interval=1 and 2. SPARK BCC M=11 (L=2000,5000,
  N=50) gave 1.21x speedup; SC M=10 gave 1.13x. `scripts/convergence_scan.py`
  now uses this path and supports `--positive-modes`.
- Sparse SC / FFT BCC transfer application: unit tests match the dense block to
  FP64 roundoff, but SPARK production-style benchmarks gave 0.986x (BCC M=11)
  and 1.005x (SC M=10). No speed benefit, so production remains dense.
- Common random fields: `--key-mode matched` draws fixed 32x32 fields and crops
  the leading MxM region, giving common random numbers across widths and points
  without changing marginal distributions. A BCC M=7,9,11 pilot at E=4.13,
  p=0.71, L=5000, N=100 showed variance ratios 1.94 (M7-M11) and 1.41
  (M9-M11), with no runtime penalty; M7-M9 was not improved. New BCC fine-grid
  production uses matched keys and paired bootstrap. Legacy paths and old
  checkpoint hashes are unchanged.
- Benchmark records: `results/optimization_benchmarks_spark/`.
- Critical 2026-12-30 finding: two-step QR is not reliable for BCC E=3.1 at
  larger widths. At M=15, p=0.60, N=50, full QR gives `Lambda~11.27` versus
  `~1.88` for two-step; at p=0.80 the two agree. M=9 full-QR controls are also
  systematically below the two-step pilot by roughly 10-20%. All BCC E=3.1
  production must therefore use `qr_interval=1`; the existing two-step E=3.1
  pilots are retained only as diagnostics. Full-QR all-width pilots and
  selected E=4.13 controls are queued.

## 8. Literature consistency (2026-12-29)

- BCC Anderson: Eilmes, Fischer, Roemer, PRB 77, 245117 (2008),
  DOI 10.1103/PhysRevB.77.245117, W_c=20.85(1), nu=1.61(1). Their individual
  acceptable fits span roughly W_c=20.75-20.95 and nu=1.51-1.70. Our four-width
  result W_c~20.76, nu~1.56 is broad consistency, not a precision discrepancy.
  The traditional Lambda_M estimator matches ours; it differs from the later
  Slevin-Ohtsuki Gamma observable by averaging order.
- SC quantum site percolation E=3.1: Ujfalusi-Varga, PRB 90, 174203 (2014),
  DOI 10.1103/PhysRevB.90.174203, p_q=0.50628 (95% [0.50606,0.50647]),
  nu=1.603. Their method uses exact deletion and largest-cluster
  diagonalization, so our small-M finite-Vabs TMM data should be compared as
  finite-size constraints, not forced into that narrow interval.
- BCC E=4.13: no verified primary p_q benchmark found. The energy is a
  reduced-energy match to SC E=3.1, not a literature prediction.

## 9. Consequences for production

- Preserve the archived SC data unchanged; they remain useful benchmark and pilot data.
- Do not quote the May SC dilution threshold or exponent as final results.
- Use literature-motivated correction exponents and multi-start/variable-projection fits; report model spread rather than a single local optimum.
- Validate BCC first with the Anderson benchmark `W_c ~ 20.85`, `nu ~ 1.6` at `E=0`.
- Use odd BCC widths with the same untwisted, time-reversal-preserving boundary conditions.
- Require at least four widths and empirical crossing stability before quoting a BCC quantum-percolation threshold.
- Store seeds, per-point configuration hashes, code commit, host, and timestamps for all new runs.
