# Audit of archived HDF5 Lyapunov data

Date: 2026-12-27. Audited repository HEAD: `6cc9425`. Scope: the five files in `data/*.h5`, their reachable git provenance, and the claims in `docs/next_steps.md` and `RUNBOOK.md`. No GPU or transfer-matrix simulations were run, no solver code was changed, and no data file was modified. The reusable read-only script is `analysis/audit_hdf5.py`.

## Executive findings

1. **`data/sc_dilution.h5` and `data/sc_dilution_E3p1.h5` are exact duplicates, not independent datasets or merely structurally similar files.** They have the same SHA-256, the same git blob, identical HDF5 object paths, 165/165 byte-identical `gammas` datasets, and 504/504 identical attributes. Both metadata records say `E=3.1`.
2. **The archive has no verifiable E=0 dilution dataset.** `RUNBOOK.md` says E=0 data live in `sc_dilution.h5`, but that file is the E=3.1 duplicate. The referenced `sc_dilution_E0.h5` and `mc_dilution_E3p1.h5` are absent.
3. **The stored arrays are complete and internally consistent.** All expected datasets, shapes, dtypes, parameter values, and 500 realizations per point are present. There are no NaNs/infs, no nonpositive selected `gamma_min`, no ordering/sign-boundary violations, and no literal duplicate realization rows within any unique file. Recomputing `Lambda_M` from raw gammas reproduces the stored means to `4.5e-16` and standard errors to `3.5e-18`.
4. **The raw E=3.1 crossing claims are confirmed, but the quoted two-width FSS threshold is not a unique or robust optimum.** The consecutive crossings are `0.482239` (M=8,10) and `0.502232` (M=10,12); M=4,6 and M=6,8 do not cross on `[0.40,0.62]`. The quoted `p_q=0.51670` is near a local stationary point of the stated model, but an independent global profile fit on the same stated window gives `p_q=0.524211`, `nu=1.412912`, and lower chi-squared. The difference is small in chi-squared but changes the exponent conclusion.
5. **The existing data support descriptive crossings and failure diagnostics, not an asymptotic BCC or SC threshold.** There is only one bar length, no M=14/16 data, no BCC file, and only three E=3.1 widths with two adjacent crossings. Finite-length convergence, realization independence, and the percolation-crossover interpretation cannot be proven from these archives alone.

## 1. Archive inventory and provenance

### 1.1 Files, grids, and completeness

All files have root attributes empty. The layout is `/metadata` plus `/data/M_{M}/x_{i:04d}/gammas`; each `gammas` dataset is gzip-compressed float64 with shape `(500, 2*M^2)`. Each x-group stores `x_value`, `lambda_mean`, and `lambda_stderr` attributes. The stored standard error uses population standard deviation (`ddof=0`) divided by `sqrt(500)`.

| File | Bytes | M values | Control grid | Datasets | Realization rows |
|---|---:|---|---|---:|---:|
| `sc_benchmark.h5` | 64,045,768 | 4, 6, 8, 10 | 40 W values, 13 to 20, uniform step 0.179487179 | 160 | 80,000 |
| `sc_dilution.h5` | 88,284,659 | 4, 6, 8, 10, 12 | 33 p values, 0.40 to 0.62 | 165 | 82,500 |
| `sc_dilution_E0p1.h5` | 62,860,529 | 4, 6, 8, 10 | 39 p values, 0.32 to 0.65 | 156 | 78,000 |
| `sc_dilution_E0p7.h5` | 52,957,495 | 4, 6, 8, 10 | 33 p values, 0.28 to 0.55 | 132 | 66,000 |
| `sc_dilution_E3p1.h5` | 88,284,659 | 4, 6, 8, 10, 12 | 33 p values, 0.40 to 0.62 | 165 | 82,500 |

The dilution grids are sorted unions of coarse and fine scans, not uniform grids. Their minimum/median/maximum steps are:

- E=3.1: `0.000588235 / 0.005000000 / 0.012941176`.
- E=0.1: `0.000526316 / 0.007368421 / 0.017368421`.
- E=0.7: `0.001176471 / 0.007857143 / 0.015882353`.

All metadata `M_list` and `x_values` entries match the actual groups and x-attributes exactly. There are no missing or extra datasets. The E=3.1 grid matches the current `P_LIST`, but its stored widths `[4,6,8,10,12]` do not match the current script default `[8,10,12,16]`; no M=16 data or checkpoint directory is present.

Metadata common to the dilution files is `lattice='sc'`, `t=1.0`, `L=10000`, `W=0.0`, `n_real=500`, and `run_type='quantum_percolation'`. Their E values are respectively 3.1, 0.1, 0.7, and 3.1, consistent with the E=0.1/E=0.7/E=3.1 filenames but inconsistent with using the generic name for E=0. The benchmark metadata has `E=0`, `t=1`, `L=10000`, `n_real=500`, and `run_type='benchmark'`; it does not embed `P=1`, a seed, a code version, a host, a run timestamp, or checkpoint provenance. No dilution file embeds a seed or per-realization identifier.

### 1.2 Hashes and git history

SHA-256 of the working files:

```text
56448b50aaeb8cda450abec9d2fe6f00e0d71b6563e9bdda4661ab8396ac1fe6  sc_benchmark.h5
03d5f0c347d4d84db7e06e3b9a3b70a1c9601e0ca82d13929ce901a79fffa981  sc_dilution.h5
b3f29dfbd3344dfc0dd67bb06c6cf2cdecda5af370c005ca4d66496a9aa362df  sc_dilution_E0p1.h5
fa4739f24618634b7a0d56e9e86b9d072577bd398cf1de94f0678b9ac132e0bb  sc_dilution_E0p7.h5
03d5f0c347d4d84db7e06e3b9a3b70a1c9601e0ca82d13929ce901a79fffa981  sc_dilution_E3p1.h5
```

The working files match the git blobs in HEAD:

```text
b23e67826d49fa42dba87a73b76431085c163f98  sc_benchmark.h5
672061bb3abd700347a0fa674890a591c3839017  sc_dilution.h5
646e55bbf250b1b67c2799ff2f96af6f17374672  sc_dilution_E0p1.h5
423143ebc96b30cd81cd2f33c4cd65136a418406  sc_dilution_E0p7.h5
672061bb3abd700347a0fa674890a591c3839017  sc_dilution_E3p1.h5
```

Reachable history contains only two data commits:

- `4d8c731` (2026-04-20 21:15:11 +02:00), "rerun M=8,10 bench plus refit", added `sc_benchmark.h5`.
- `324e56c` (2026-05-30 13:34:40 +02:00), "Force push data, plots, and compiled manuscript PDF", added all four dilution files. The two E=3.1 names were added with the same blob `672061bb...`.

The parent of `324e56c` contains none of those dilution files. The local reflog begins with the 2026-12-27 clone, so pre-force-push dilution history is not available here. The May 4/5/7/9 production dates in `RUNBOOK.md` therefore cannot be verified from reachable git history.

Filesystem creation and last-write times are 2026-12-27 11:03:26 to 11:03:29 UTC, matching the clone time (reflog: 12:03:25 +01:00), not simulation times. HDF5 metadata contains no run timestamp. Treat the filesystem dates as checkout dates only.

### 1.3 Exact duplicate checks

- `sc_dilution.h5` versus `sc_dilution_E3p1.h5`: file bytes equal; object paths equal; 165 common datasets, 165 byte-identical; 504 common attributes, 504 identical; metadata identical. This is a full-file duplicate.
- `sc_dilution_E0p1.h5` versus `sc_dilution_E0p7.h5`: file bytes differ; object paths differ (156 versus 132 datasets). Of 132 common dataset paths, **zero** are byte-identical. Of 405 common attributes, only 7 are identical; 398 differ (all 396 x-group attributes plus metadata `E` and `x_values`). These are distinct datasets with consistent E=0.1/E=0.7 metadata labels.
- Exact full-gamma-row overlaps between any other pair of files are zero. The only cross-file overlap is the expected 82,500 rows between the two identical E=3.1 files.

## 2. Numerical integrity and realizations

- Nonfinite gamma values: **0** in every file.
- All `gamma_min = gammas[:, M^2-1]` values are positive; the first M^2 exponents are positive and the remaining M^2 negative in every realization.
- All exponent rows are sorted in descending order.
- Maximum absolute error in stored `lambda_mean`: `4.441e-16`; in `lambda_stderr`: `3.469e-18`; in `x_value`: `0`.
- Maximum relative standard error of `Lambda_M` over all points is 0.161% (benchmark), 0.283% (E=3.1), 0.411% (E=0.1), and 0.394% (E=0.7). Thus the finite-N sampling errors are small, but they do not include numerical or model systematics.
- Within each unique file, all 80,000/82,500/78,000/66,000 full gamma rows and all selected `gamma_min` values are distinct. No row hash occurs in more than one `(M,x)` group within a file.

This rules out literal copied realizations in the stored outputs. It does **not** prove independence: the files contain no seeds, keys, disorder masks, or realization IDs, so reuse of the same random stream at different parameters cannot be tested from the archive.

### 2.1 Lyapunov-pair symmetry warning

For a symplectic simple-cubic transfer matrix, the spectrum should occur in +/- pairs. The archived benchmark approximately satisfies this, but the dilution spectra show a much larger numerical symmetry residual:

| File | max abs `gamma_i + gamma_(2N-1-i)` | median abs residual for the `gamma_min` pair | max residual for the `gamma_min` pair |
|---|---:|---:|---:|
| benchmark | 0.002052 | 1.19e-4 | 1.35e-3 |
| E=3.1 | 0.323366 | 1.36e-3 | 2.51e-2 |
| E=0.1 | 0.399059 | 1.50e-3 | 4.30e-2 |
| E=0.7 | 0.378338 | 3.45e-3 | 1.24e-1 |

As a sensitivity check, replacing positive `gamma_min` by the average of the positive and negative-pair magnitudes shifts mean `Lambda_M` by at most 0.008% (benchmark), 0.199% (E=3.1), 0.292% (E=0.1), and 1.69% (E=0.7). The main E=3.1 crossings move by only about `1e-4` to `2.3e-4` under this alternative estimator.

This is a **numerical/solver diagnostic**, not a statistical error. It does not by itself identify a bug or explain the crossing drift, but it is inconsistent with treating all digits as numerically exact. Targeted checks of MGS orthogonality, symplecticity, and L-convergence are warranted before precision claims.

## 3. Finite-length evidence

Every file has only `L=10000`. There are no repeated-L datasets and no per-slice histories, so actual L-convergence cannot be measured from these archives.

The stored values do show that the bars are long relative to the selected localization lengths. At the grid point nearest the nominal crossing, the minimum over realizations of `L*gamma_min` is:

| File / point | M=4 | M=6 | M=8 | M=10 | M=12 |
|---|---:|---:|---:|---:|---:|
| benchmark, W=16.589744 | 4119 | 2728 | 2053 | 1626 | - |
| E=3.1, p=0.505 | 6670 | 3138 | 2204 | 1716 | 1394 |

Even the global minima over all archived points exceed 100 (`721.8` benchmark, `321.3` E=3.1, `144.9` E=0.1, `214.7` E=0.7). This supports negligible *truncation* corrections if the gamma estimates are accurate, but it is not a convergence test and does not validate the QR numerics.

## 4. Raw pairwise crossings

Crossings below use linear interpolation of the stored means. The 95% intervals are from 1,000 nonparametric bootstrap resamples of the 500 realization rows independently in each bracketing `(M,x)` group. They quantify sampling uncertainty only; they do not include grid-interpolation error, numerical bias, or FSS-model systematics.

| File | Pair | Crossing | Bootstrap 95% interval |
|---|---|---:|---:|
| benchmark | M=4,6 | 16.230419 | 16.183453 to 16.323928 |
| benchmark | M=6,8 | 16.488344 | 16.442745 to 16.525682 |
| benchmark | M=8,10 | 16.410748 | 15.435130 to 18.258181 |
| E=0.1 | M=4,6 | 0.342234 | 0.341904 to 0.342538 |
| E=0.1 | M=6,8 | 0.350002 | 0.349419 to 0.350722 |
| E=0.1 | M=8,10 | 0.361467 | 0.360685 to 0.362291 |
| E=0.7 | M=4,6 | 0.316467 | 0.316190 to 0.316729 |
| E=0.7 | M=6,8 | 0.317785 | 0.317466 to 0.318121 |
| E=0.7 | M=8,10 | 0.319376 | 0.318910 to 0.319856 |
| E=3.1 | M=8,10 | 0.482239 | 0.481071 to 0.483540 |
| E=3.1 | M=10,12 | 0.502232 | 0.497254 to 0.508991 |

Additional observations:

- E=3.1 M=4,6 and M=6,8 have no crossing on `[0.40,0.62]`, as claimed. Nonconsecutive crossings also occur: M=6,12 at `0.453976` and M=8,12 at `0.490504`.
- The benchmark's raw crossings are not tightly coincident. The M=8,10 interpolation is especially unstable because the difference is nearly tangent to zero at W=16.410256 (`-3.26e-6`) and changes slope only slightly at the next point; hence the very wide bootstrap interval.
- The E=0.1 crossings rise from 0.342 to 0.361 rather than forming one tight crossing near 0.35. The E=0.7 crossings are tight but all lie well below the cited 0.384 threshold.
- `p=0.50628` is **not** a stored E=3.1 grid point. Linear interpolation between p=0.505 and 0.510 gives `Lambda_10=0.5519406762` and `Lambda_12=0.5552243951`, matching the values quoted in `docs/next_steps.md`. Those values are interpolated, not directly measured.

## 5. Independent finite-size-scaling diagnostics

The audit script fits the same polynomial-plus-correction model but profiles out all linear coefficients by weighted least squares and globally searches only `(x_c, nu)`. This avoids importing the solver or its optimizer. Statistical bootstraps resample the stored realization rows.

### 5.1 Anderson benchmark

For M=4,6,8,10, W in `[15.0,18.5]`, y=1.12, polynomial order 4, there are 76 data points and 68 degrees of freedom.

| Fit | W_c | nu | b | chi²/dof | Q |
|---|---:|---:|---:|---:|---:|
| central | 16.617380 | 1.620447 | 0.095789 | 2.421310 | 5.47e-10 |
| y=1.04 | 16.632171 | 1.625645 | 0.093903 | 2.401478 | 8.22e-10 |
| y=1.20 | 16.604060 | 1.615773 | 0.098414 | 2.439667 | 3.74e-10 |
| order 3 | 16.601578 | 1.622894 | 0.091825 | 2.638870 | 3.87e-12 |
| order 5 | 16.613714 | 1.618629 | 0.094518 | 2.406528 | 9.72e-10 |
| y=0, W in `[15.5,17.5]` | 16.336263 | 1.540434 | 0 | 8.232921 | 2.85e-48 |

The central values reproduce `docs/next_steps.md` and the benchmark part of `RUNBOOK.md`. A 500-resample raw-realization bootstrap gives standard deviations `0.01663` in W_c and `0.00825` in nu, close to the quoted `0.0156` and `0.0085`. The y shifts also reproduce the quoted systematic terms.

However, the benchmark HDF5 metadata embed `W_c=16.3181322839` and `nu=1.5237810877`, which are stale/different-fit values, not the documented y=1.12 result. They are close to, but not exactly, the y=0 refit. The central chi-squared is reproducible but has Q≈5e-10; it passes the project's broad gate, not a strict goodness-of-fit test. `docs/methodology.md` also says "80 data points" for this benchmark window; the actual count is 76.

### 5.2 E=3.1 two-width fit

For M=10,12, p in `[0.46,0.54]`, y=1.12, order 4, the archive supplies 42 points and 34 degrees of freedom.

| Fit | p_q | nu | b | chi²/dof | Q |
|---|---:|---:|---:|---:|---:|
| quoted point profiled at p_q=0.51670 | 0.516700 | 1.594000 | -0.848595 | 1.065872 | 0.364529 |
| independent global optimum | 0.524211 | 1.412912 | -1.399306 | 0.994222 | 0.477197 |
| window `[0.46,0.52]` | 0.516889 | 1.636300 | -0.817754 | 0.931512 | 0.5580 |
| window `[0.47,0.53]` | 0.526070 | 1.381578 | -1.546189 | 0.844458 | 0.7001 |
| window `[0.48,0.52]` | 0.517188 | 1.629921 | -0.836118 | 1.088761 | 0.3589 |
| M=8,10,12, `[0.46,0.54]` | 0.529040 | 1.270307 | -1.888413 | 1.427498 | 0.0204 |

The quoted `0.51670` is therefore not invented: it is close to a local stationary point of the current data and stated model. But it is not the global optimum. Its chi-squared is only `Delta chi²=2.436` above the global minimum, so both fits are statistically acceptable; the problem is that the selected optimum is not robust to optimizer path or fit window well enough to support the quoted precision or exponent conclusion. The global fit has `corr(p_q,nu)=-0.977`, and a 500-resample raw bootstrap gives standard deviations `0.00427` and `0.10352`, with 95% intervals `[0.51506,0.53233]` and `[1.22463,1.63781]`. The literature value 0.50628 lies below that conditional interval, but model/window systematics are larger than the sampling error and prevent a clean precision comparison.

For exactly two widths, changing y from 1.04 to 1.20 leaves the profiled p_q and nu unchanged to numerical precision; only b changes. The p-independent M-dependent correction can be reparametrized by b for any y. Thus the quoted y-induced "systematics" (`p_q` 0.00450, nu 0.1119) cannot be physical y systematics of a converged two-width fit; they reflect optimizer branch changes or another uncontrolled difference. This is consistent with `docs/next_steps.md` saying the two curves have merely been interpolated, but the report should not present those numbers as a measured y uncertainty.

Adding M=8 does not rescue the scaling claim: the global three-width fit gives nu=1.270 and Q=0.020. The full five-width fit over `[0.40,0.62]` has chi²/dof≈1539.7. These are qualitative model/finite-size failures, not evidence for an asymptotic threshold.

### 5.3 Older energies

| File/window | p_q | nu | b | chi²/dof |
|---|---:|---:|---:|---:|
| E=0.1, all M, `[0.41,0.50]` | 0.431676 | 0.860324 | -1.297900 | 883.27 |
| E=0.7, all M, `[0.28,0.34]` | 0.320615 | 0.917804 | -0.010678 | 52.67 |

The E=0.1 constrained fit reproduces the documented b≈-1.298 and confirms failure. The E=0.7 fit confirms a crossing-window failure near 0.32, but not the exact quoted chi²=40 or b=-0.027. The archived data support the qualitative failure diagnoses; they do not independently prove the proposed crossover mechanisms.

`RUNBOOK.md` also contains a y=0 log whose command says `--p-max 0.62` while the printed window says `[0.400,0.520]`; the quoted `p_q=0.49081`, `nu=2.1295`, `chi²/dof=28.194` are not reproduced by the independent fits on the current archive. Treat that log as historical/unreproducible rather than as a validated result.

## 6. What can and cannot be concluded

### Supported by the archived data

- The files are structurally complete, finite, and internally consistent at the level of stored Lambda statistics.
- The E=3.1 consecutive crossings and the absence of M=4,6 and M=6,8 crossings on the stated interval.
- The E=0.7 crossings near 0.316 to 0.319 and the E=0.1 crossings near 0.342 to 0.361.
- The benchmark y=1.12 central fit and its broad agreement with the literature gate.
- Failure of the current single-correction FSS ansatz for the older energies and for the full E=3.1 width set.

### Not supported

- An asymptotic SC `p_q` or `nu`, a converged M=10,12 threshold, or a BCC threshold. There is no BCC file and no M>=14 data.
- L-convergence or statistical independence of realizations. Only one L and no seeds/IDs are stored.
- A physical y systematic from the two-width E=3.1 fit; y is not identifiable there.
- The claim that `sc_dilution.h5` contains E=0 data, or that the two E=3.1 filenames are independent evidence.
- A precise comparison with the published SC interval `[0.50606,0.50647]`. The current point estimates are model/optimizer dependent, and the numerical pair-symmetry residual is not included in the quoted errors.
- A proven solver bug. The pair-symmetry residual is a warning that requires targeted numerical validation; archive mislabeling and stale metadata are definite data-management errors, not solver errors.

### Error classification

- **Statistical:** finite 500 realizations, bootstrap intervals, and crossing interpolation sampling error.
- **Systematic/model:** single L, small M, irrelevant-exponent choice, polynomial order, fit window, local minima, classical-percolation crossover, and comparison to a different numerical method.
- **Numerical/solver:** Lyapunov-pair symmetry residuals and unverified QR/L convergence.
- **Provenance/data management:** duplicate E=3.1 files under two names, missing E=0 archive, stale benchmark metadata, absent seeds/code versions/timestamps, and unreachable pre-force-push history.

## 7. Recommended corrections before new runs

1. Treat `sc_dilution.h5` as an E=3.1 duplicate/alias, not E=0. Recover a genuine E=0 file from independent provenance or mark it missing. Update `RUNBOOK.md`, `analysis/fss_analysis.py`, and plotting scripts that still treat the generic name as the old dataset.
2. Do not quote `p_q=0.51670` as a standalone measurement. Report the raw crossings, the local/global optimum ambiguity, the two-width y degeneracy, and the window sensitivity.
3. Add a manifest with SHA-256, seed, code commit, host, timestamps, checkpoint provenance, and realization IDs. Preserve per-realization seeds or keys if cross-parameter independence must be audited.
4. Before new GPU production, run small targeted checks of +/- Lyapunov pairing, MGS orthogonality, and L-convergence. Then collect at least a third, larger width (M=14 or 16) and more than one L; the present M=10,12 data cannot establish asymptotic scaling.
5. Keep the existing data unchanged as evidence; make corrections in documentation and analysis, not by rewriting archive bytes.

## 8. Reproduction

From the repository root, with Python, NumPy, SciPy, and h5py available:

```bash
python analysis/audit_hdf5.py --crossing-bootstrap 1000 --fss-bootstrap 500
```

Audit environment: Python 3.13, NumPy 2.4.2, SciPy 1.18.1, h5py 3.16.0. The script uses fixed bootstrap seeds and does not import JAX or `src/`.

Useful provenance commands (PowerShell):

```powershell
Get-ChildItem data\*.h5 | Sort-Object Name |
  Select-Object Name,Length,CreationTimeUtc,LastWriteTimeUtc
Get-ChildItem data\*.h5 | Get-FileHash -Algorithm SHA256
git ls-tree -r -l HEAD data
git log --all --full-history --raw --no-abbrev -- data
git reflog --all --date=iso-strict
```
