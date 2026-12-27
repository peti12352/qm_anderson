# Manuscript Physics Audit

**Date:** 27 December 2026  
**Scope:** Scientific validity of the manuscript and of the proposed BCC measurement. This is not a code-bug review. Code references below are used only to identify the estimator, configuration, or figure provenance behind a physics claim. This audit did not modify existing files.

**Audit baseline:** committed `HEAD` `6cc9425` and the data files present at the start of the review. Uncommitted working-tree changes appeared concurrently in several source/test files; they were not reviewed and are outside this assessment. Repository text citations below refer to the committed baseline unless stated otherwise.

## Executive verdict

The repository contains two useful but different assets:

1. **A credible simple-cubic Anderson sanity check.** The data support the statement that the TMM/FSS pipeline reproduces the broad location and exponent of the 3D orthogonal Anderson transition. They do not establish precision agreement with the literature.
2. **A useful simple-cubic dilution pilot data set.** The data show strong width dependence and two crossings at approximately \(0.4822\) and \(0.5022\). They do **not** yet determine the asymptotic simple-cubic quantum percolation threshold.

The May manuscript overstates the second result. In particular, \(p_q=0.51670\) is a local, initialization-dependent two-width fit, not a controlled measurement. The claims that \(M\geq10\) is “uncontaminated,” that \(M=8\) is “mathematically incapable” of 3D scaling, and that the collapse “confirms” the ansatz should be withdrawn.

No BCC data exist. A BCC site-dilution threshold would be a meaningful and plausibly novel lattice-specific result, but the proposed run is not ready for production. The BCC transfer-matrix geometry, boundary conditions, and time-reversal symmetry must first be validated. The current plan mixes widths that use different transverse boundary conditions and may mix symmetry classes.

**Bottom line:** do not submit the current manuscript as a quantitative quantum-percolation paper, and do not start the proposed BCC production run until the validation gates below are passed.

---

## 1. Evidence base and repository state

### 1.1 Data actually present

| File | Content | Scientific status |
|---|---|---|
| `data/sc_benchmark.h5` | SC Anderson disorder, \(E=0\), \(M=4,6,8,10\), \(L=10^4\), 500 realizations | Usable benchmark |
| `data/sc_dilution_E3p1.h5` | SC site dilution, \(E=3.1t\), \(M=4,6,8,10,12\), \(L=10^4\), 500 realizations | Usable pilot data |
| `data/sc_dilution_E0p7.h5` | SC site dilution, \(E=0.7t\), \(M=4,6,8,10\) | Failed/crossover data |
| `data/sc_dilution_E0p1.h5` | SC site dilution, \(E=0.1t\), \(M=4,6,8,10\) | Failed/crossover data |
| `data/sc_dilution.h5` | Metadata say \(E=3.1\); gamma arrays are identical to `sc_dilution_E3p1.h5` | Duplicate, not the \(E=0\) data claimed by `RUNBOOK.md:282` |
| `data/sc_dilution_E0.h5` | Not present | The numerical \(E=0\) result in `docs/methodology.md:143` and `RUNBOOK.md:140,267-282` is not reproducible from the current repository |
| `data/bcc_*.h5` | Not present | No BCC measurement exists |

The HDF5 files store \(2M^2\) Lyapunov exponents per realization, e.g. `data/M_12/x_0014/gammas` has shape `(500, 288)`. This conflicts with `docs/methodology.md:66`, which says \(N=M^2\), and with the appendix algorithm, which returns only \(M^2\) exponents (`docs/manuscript/sections/appendix.tex:21-25`). The manuscript itself correctly mentions a \(2M^2\) spectrum at `docs/manuscript/sections/methodology.tex:42`, so the methodological documentation needs consolidation.

### 1.2 Recent history

The latest scientific manuscript changes are from May–June 2026:

- `9531e03` merged the strong RG/percolation-crossover language into `docs/manuscript/sections/results_sc.tex`.
- `f6a66bd` changed figure/text formatting, not data.
- `baa28e5`, `8471ea0`, and `6cc9425` updated the notes in October 2026. Those notes explicitly say that the two-width \(p_q=0.517\) fit is not a measurement (`docs/next_steps.md:43,65-67`), but the manuscript was not corrected.
- `docs/manuscript/sections/results_bcc.tex:1` is intentionally blank, and `docs/manuscript/sections/results.tex:6` includes only the SC results.

Thus the current manuscript is a stale May draft, not a consensus summary of the October assessment.

---

## 2. Claim-by-claim physics assessment

Legend: **Established** = supported by theory or literature; **Data-supported** = directly visible in the current data; **Speculative** = plausible but not demonstrated; **Withdraw** = not justified at the stated strength.

| Claim | Location | Status | Assessment |
|---|---|---|---|
| SC Anderson benchmark gives \(W_c\simeq16.6\), \(\nu\simeq1.62\) with the chosen fit | `docs/manuscript/sections/results_sc.tex:13-17` | Data-supported, model-dependent | The fit is reproducible. It is a reasonable sanity check, but the quoted errors omit substantial model/systematic uncertainty. |
| The Anderson result validates the “correctness and numerical stability” of the solver | `docs/manuscript/sections/conclusions.tex:6-8` | Withdraw/qualify | One approximate benchmark cannot establish general correctness, especially for BCC geometry or dilution. |
| SC dilution yields \(p_q=0.51670\pm0.00456\text{ (stat)}\pm0.00450\text{ (syst)}\) | `docs/manuscript/sections/results_sc.tex:55` | Withdraw as a measurement | The number is a local two-width fit. Independent refits change \(p_q\) by much more than the quoted statistical error. |
| SC dilution gives \(\nu=1.5992\), confirming 3D AI universality | `docs/manuscript/sections/results_sc.tex:55`; `docs/manuscript/sections/conclusions.tex:10-12` | Withdraw as confirmation | The exponent is poorly constrained and tracks the initial guess. Consistency with \(1.6\) is not evidence of universality. |
| \(M=8\) is mathematically incapable of asymptotic 3D scaling | `docs/manuscript/sections/results_sc.tex:45` | Withdraw | Finite-size scaling always uses finite widths with corrections. No sharp mathematical cutoff at \(M=8\) has been derived. |
| \(M\geq10\) rigorously isolates the threshold without contamination | `docs/manuscript/sections/results_sc.tex:45,55,67` | Withdraw | The data do not establish a clean \(M=10,12\) scaling regime. At the literature threshold, \(M=12\) is only about \(2.9\) times the estimated classical length (`docs/next_steps.md:33`). |
| Classical percolation geometry causes the small-width failures | `docs/manuscript/sections/results_sc.tex:37-45` | Speculative, physically plausible | The correlation-length argument is a useful hypothesis, but the current data cannot separate it from ordinary irrelevant corrections, ansatz failure, or optimizer local minima. |
| \(D_B\simeq1.87<2\) implies \(\beta(g)<0\) unconditionally on the fractal cluster | `docs/manuscript/sections/results_sc.tex:39` | Speculative/overstated | Abrahams scaling theory supports the importance of dimension, but Porto et al. do not derive this quantum beta function for the backbone. Spectral dimension, loops, and interference matter; \(D_B\) alone is not a proof. |
| The “70% RG time” argument excludes \(M=8\) | `docs/manuscript/sections/results_sc.tex:43` | Withdraw | A logarithm-of-length count is not a controlled error bound for the localization-length observable. The numerical fraction is also not robust to the unknown amplitude of \(\xi_{\rm perc}\). |
| \(\chi^2/\mathrm{dof}=1.068\), \(Q=0.362\) demonstrates a robust fit | `docs/manuscript/sections/results_sc.tex:55` | Withdraw | Two widths and a fourth-order polynomial can interpolate the curves. Goodness of fit does not test identifiability or extrapolation. |
| The collapse confirms the scaling ansatz | `docs/manuscript/sections/results_sc.tex:29,67` | Withdraw/qualify | The plotted collapse subtracts the fitted correction and uses only two widths. It is not an independent validation. |
| \(y=1.12\) is a justified effective irrelevant exponent | `docs/methodology.md:201-234`; `RUNBOOK.md:46-68` | Empirical only | The repository correctly says it is not the Slevin–Ohtsuki value. Its physical origin is unknown, and the arbitrary \(\pm0.08\) range is not a systematic error budget. |
| Varying \(y\) by \(\pm0.08\) gives the quoted SC-dilution systematic | `docs/manuscript/sections/results_sc.tex:54-55` | Withdraw | For exactly two widths, \(y\) is mathematically unidentifiable in this ansatz. Any shift from varying \(y\) is an optimizer artifact, not a physical systematic. |
| \(L=10^4\) and \(N=500\) are proven sufficient | `docs/methodology.md:80-94,413-425` | Plausible, unvalidated | \(\gamma_{\min}L\gg1\) is reasonable, and the empirical standard errors are small. Neither \(L\)-convergence nor \(N\)-convergence was demonstrated for dilution or BCC. |
| \(E=0\) is chiral/anomalous and \(p_q\to1\) for SC | `docs/manuscript/sections/results_sc.tex:35` | Established qualitatively | Consistent with Ujfalusi–Varga and the quantum-percolation review. The specific repository values \(p_q=0.591\), \(\nu\simeq2.0\) are not backed by a current data file. |
| \(E=3.1t\) is “deep” in the AI regime because \(\xi_{\rm cross}\ll1\) | `runs/sc_dilution.py:28-34`; `runs/bcc_dilution.py:28-38` | Speculative | Literature supports ordinary AI behavior at SC \(E=3.1\), but no calculation of the crossover exponent or length is provided. The same assertion for BCC is untested. |
| BCC should use \(E=3.1t\) for the same percolation-length reason as SC | `RUNBOOK.md:409-411`; `docs/next_steps.md:55` | Not yet justified | BCC \(p_q\) is unknown. The same absolute energy is a different reduced energy, and the BCC threshold may still be close to the classical threshold. |
| BCC \(p_q\) should be about \(0.358\) by scaling the SC ratio | `RUNBOOK.md:429-434` | Withdraw | \(p_q/p_c\) is energy-dependent and non-universal. The SC ratio is about 1.46 at \(E=0.1\), 1.23 at \(E=0.7\), and 1.62 at \(E=3.1\); it cannot be transferred to BCC. |
| Same universality class implies similar \(p_q/p_c\) | `runs/bcc_dilution.py:21-23` | Incorrect | Universality fixes critical exponents, not the critical coupling or its ratio to a lattice-dependent classical threshold. |
| Harris criterion \(3\nu>2\) is a BCC success check | `RUNBOOK.md:437` | Misapplied | The Harris/Chayes bound is not a validation gate for this measurement. It is automatically satisfied by the expected exponent and does not establish that the run is in the correct scaling regime. |
| BCC \(p_q\) would be a meaningful publishable result | `docs/next_steps.md:3-7` | Yes in principle, not yet demonstrated | It is lattice-dependent and no direct BCC site-dilution threshold was found in the audit search. A single poorly controlled number would not be publishable; a validated threshold with honest uncertainty could be. |

---

## 3. Independent checks on the current data

### 3.1 Crossings

Recomputing linear crossings directly from `data/sc_dilution_E3p1.h5` gives:

| Width pair | Crossing in \(p\in[0.40,0.62]\) |
|---|---:|
| \(4,6\) | none |
| \(6,8\) | none |
| \(8,10\) | \(0.482239\) |
| \(10,12\) | \(0.502232\) |

These agree with `docs/next_steps.md:26-30`. At the Ujfalusi–Varga value \(p=0.50628\), interpolation gives

\[
\Lambda_{10}=0.551941,\qquad \Lambda_{12}=0.555224.
\]

The widest pair has therefore crossed below the literature threshold. This is consistent with finite-size drift, but two crossings do not determine the direction or value of the asymptote. A power-law extrapolation based on the two pair midpoints is extremely sensitive to the assumed correction exponent and can lie well above \(0.50628\).

### 3.2 The two-width fit is not identifiable

For the model

\[
\Lambda_M(p)=F\!\left(M^{1/\nu}\frac{p-p_q}{p_q}\right)+bM^{-y},
\]

fix \(M_1=10\), \(M_2=12\). For any \(y>0\), the two functions \(1\) and \(M^{-y}\) span the same two-dimensional space of width-dependent constants. Equivalently, for any desired pair of intercepts \(A_1,A_2\), one can choose

\[
b_y=\frac{A_2-A_1}{M_2^{-y}-M_1^{-y}},\qquad
a_{0,y}=A_1-b_yM_1^{-y}.
\]

Thus changing \(y\) leaves the best-fit \(p_q\), \(\nu\), and nonconstant scaling coefficients unchanged. The two-width data cannot determine \(y\), and a “\(y\pm0.08\)” systematic cannot be physically meaningful for this fit.

Using the exact quoted parameters \(p_q=0.51670\), \(\nu=1.5992\), \(y=1.12\), the linear coefficients refit to the HDF5 data give

\[
b=-0.84474,\qquad \chi^2/\mathrm{dof}=1.06707,\qquad Q=0.36275.
\]

So the manuscript's numbers are reproducible, but only after fixing essentially the desired exponent. The associated correction amplitude is large and negative. This is the same diagnostic that the runbook treats as failure when it is even larger (`RUNBOOK.md:157,361,376-391`), yet it is omitted from the final result.

Independent fits on the same \(M=10,12\), \(p\in[0.46,0.54]\) data give:

| Fit | \(p_q\) | \(\nu\) | \(b\) | \(\chi^2/\mathrm{dof}\) |
|---|---:|---:|---:|---:|
| Quoted local solution | 0.51670 | 1.5992 | -0.8447 | 1.067 |
| Current local optimizer started at 0.502 | 0.51939 | 1.5306 | -1.0288 | 1.026 |
| Global search over \(0.44<p_q<0.56\), \(0.7<\nu<3.2\), linear least squares for coefficients | 0.52421 | 1.4129 | -1.3993 | 0.994 |
| No correction, quartic | 0.50046 | 1.9996 | 0 | 1.451 |
| Correction with \(\nu\) fixed to 1.60 | 0.51678 | 1.6000 | -0.8480 | 1.037 |

A profile over \(p_q\) shows a broad, nearly flat valley: for example, \(p_q=0.515\) favors \(\nu\simeq1.64\), while \(p_q=0.525\) favors \(\nu\simeq1.39\), with \(\chi^2/\mathrm{dof}\) changing only from about 1.10 to 0.995. Multiple initial guesses produce similarly acceptable but physically different solutions.

**Conclusion:** the current SC-dilution data support a crossover region and a rough critical neighborhood, not a precise \(p_q\) or \(\nu\). The bootstrap error around one local minimum is not the dominant uncertainty.

### 3.3 The Anderson benchmark also depends on the correction exponent

Refitting `data/sc_benchmark.h5` over \(W\in[15,18.5]\) with a quartic scaling function gives:

| Fixed \(y\) | \(W_c\) | \(\nu\) | \(\chi^2/\mathrm{dof}\) |
|---:|---:|---:|---:|
| 1.12 | 16.6174 | 1.6204 | 2.421 |
| 2.8 | 16.4797 | 1.5726 | 2.657 |

The literature-motivated value \(y\simeq2.8\) actually gives a closer exponent and a slightly worse but still moderate goodness of fit. This does not prove \(y=2.8\) is correct, but it shows that \(y=1.12\) is not physically privileged. The benchmark remains useful as a broad check; its \(\chi^2/\mathrm{dof}=2.4\) is evidence of residual model/systematic error, not a “physical floor” that justifies relaxing goodness-of-fit criteria.

### 3.4 Statistical errors and estimator consistency

The HDF5 standard errors near the SC-dilution crossing are approximately \(4\times10^{-4}\) to \(1.5\times10^{-3}\), not \(10^{-4}\) as stated in `docs/methodology.md:84,292`. For example, at \(M=12,p=0.50\), the stored standard error is about \(6.55\times10^{-4}\). The relative errors are indeed below 1%, but the absolute error scale matters for the \(\chi^2\) argument.

There is also an estimator mismatch:

- The manuscript defines \(\Lambda_M=1/(M\langle\gamma_{\min}\rangle)\) (`docs/manuscript/sections/methodology.tex:44-48`).
- The stored `lambda_mean` values are \(\langle 1/(M\gamma_{\min})\rangle\), as implemented in `src/tmm.py:208-217`.

The difference is small for the present samples, about 0.05–0.11% at representative points, but it is not zero at the quoted precision. The manuscript must state the actual estimator and use it consistently in the theory and uncertainty discussion.

The per-realization \(\Lambda_M\) distributions inspected in the HDF5 files are approximately Gaussian, with modest skewness and kurtosis. A Gaussian parametric bootstrap is therefore not obviously unreasonable for the current SC data. Nevertheless, the manuscript says it bootstraps “over the disorder realizations” (`docs/manuscript/sections/methodology.tex:78`), while `src/fss.py:247-274` perturbs means with Gaussian noise. The description should match the analysis, and the final BCC analysis should preferably resample the stored realizations directly.

### 3.5 Figure provenance

The publication figures are not generated from the exact fit stated in the manuscript:

- `analysis/plot_publication_corrected.py:169-180` loads `sc_dilution.h5`, fits \(M=8,10,12\) over \(0.48\leq p\leq0.52\) with polynomial order 3.
- `analysis/plot_publication_corrected.py:193-194` then plots only \(M=10,12\), but over all stored \(p\) values.
- `analysis/plot_publication_corrected.py:103-109` subtracts the fitted \(bM^{-y}\) before plotting the collapse.

The manuscript instead states an \(M=10,12\), order-4 fit over \(0.46\leq p\leq0.54\) (`docs/manuscript/sections/results_sc.tex:49-55`). The figures must be regenerated from a single frozen configuration, with raw and corrected data clearly distinguished and with the fit window shown.

---

## 4. Physical interpretation of the SC dilution data

### 4.1 What is established

- SC is bipartite, so \(E=0\) has chiral symmetry and anomalous localization. Moving away from \(E=0\) is physically necessary if the goal is the ordinary orthogonal transition.
- Ujfalusi and Varga establish the SC mobility edge and its energy dependence. At \(E=3.1t\), their Table II gives \(p_q=0.50628\) with interval \(0.50606\)–\(0.50647\), \(\nu=1.603\) with interval \(1.515\)–\(1.695\), and \(L_{\min}=20\).
- Their averaged exponent is \(1.622\) with interval \(1.587\)–\(1.658\).
- The current SC data show a genuine width dependence and no crossings for the smallest widths.

### 4.2 What is not established

The data do not establish that the failure of the small-width fits is specifically caused by classical percolation geometry. Several effects are entangled:

1. ordinary quantum irrelevant corrections;
2. corrections from the classical percolation crossover;
3. truncation of the scaling function and scaling fields;
4. too few widths;
5. local minima in a nonlinear fit.

The argument in `docs/manuscript/sections/results_sc.tex:37-45` is a reasonable motivation for larger widths, but it is not a derivation of a sharp \(M=8\)/\(M=10\) boundary. In particular:

- \(\xi_{\rm perc}=A(p-p_c)^{-\nu_{\rm perc}}\) has a nonuniversal amplitude \(A\). Setting \(A=1\) gives useful order-of-magnitude estimates, not precise contamination thresholds.
- The classical backbone dimension \(D_B\simeq1.87\) does not by itself determine the quantum beta function.
- “RG time” spent below \(\xi_{\rm perc}\) is not a controlled estimator of the error in \(\Lambda_M\).
- \(M/\xi_{\rm perc}\simeq2.9\) at \(M=12\) is not “overwhelmingly” asymptotic.

A defensible statement is: **the small-width SC data are not in a controlled asymptotic scaling regime; larger widths and a broader size range are required.**

---

## 5. Are the current parameter choices physically justified?

### 5.1 Energy \(E=3.1t\)

**SC:** reasonable as a benchmark energy because it coincides with a published mobility-edge point and puts \(p_q\) far enough above \(p_c\) to make the classical length shorter than at \(E=0.7t\). It is not a universal or uniquely optimal energy.

**BCC:** not yet justified.

- BCC has half-bandwidth \(8t\), so \(E=3.1t\) is \(0.3875\) of the half-bandwidth, whereas SC \(E=3.1t\) is \(0.5167\).
- If the scientific aim is a lattice comparison, a matched reduced energy such as \(E/(zt)\) or \(E/E_{\rm half}\) is more principled. Matching \(E/(zt)\) would give \(E\simeq4.13t\) for BCC.
- More importantly, BCC \(p_q\) is unknown. If \(p_q-p_c\) is small, \(\xi_{\rm perc}(p_q)\) may be comparable to or larger than the available widths, reproducing the SC \(E=0.7\) failure.
- The BCC density of states has a strong singularity at \(E=0\); \(E=3.1t\) is away from it, but a diluted-lattice DOS check is still absent.

**Recommendation:** treat \(E=3.1t\) as one candidate, not a settled choice. Run a coarse BCC energy/size pilot, estimate \(p_q-p_c\), and select the final energy using the measured percolation length.

### 5.2 Widths \(M\)

The present SC widths \(M\leq12\) are insufficient for a precision threshold. The final fit uses only two widths, which cannot test the correction structure.

A minimum credible SC size set should contain at least four widths spanning roughly a factor of two, for example \(M=8,12,16,20\) or \(10,12,16,20\), with larger sizes added if crossings continue to drift. For BCC, use at least four or five widths with the same boundary conditions and symmetry class.

The practical target should not be a purported theorem that \(M\gg\xi_{\rm perc}\). It should be an empirical convergence gate: the extracted \(p_q\) and the crossing drift should stabilize as the largest width is added.

### 5.3 Length \(L=10^4\)

This is plausible but not proven. Near the SC crossing,

\[
\gamma_{\min}L \sim \frac{L}{M\Lambda_M}\sim10^3,
\]

so finite-length effects should be small. However, increasing the number of realizations does not remove a finite-\(L\) bias. Required checks:

- compare \(L=5{,}000,10{,}000,20{,}000\) at the critical point for the largest width;
- require the change in \(\Lambda_M\) to be below the target threshold uncertainty;
- repeat at one point on each side of the crossing and at the highest \(p\) used in the fit.

### 5.4 Realizations \(N=500\)

The current SC standard errors are small enough for pilot work. They are not the limiting uncertainty. For the final BCC result:

- use at least 500 independent realizations per point, preferably 1000–2000 at the points that dominate the threshold;
- use independent seeds to check reproducibility;
- resample the actual realizations rather than only perturbing means;
- report heavy-tail diagnostics and effective sample size.

### 5.5 Scaling ansatz

The leading form

\[
\Lambda_M(p)=F\!\left(M^{1/\nu}\frac{p-p_q}{p_q}\right)+bM^{-y}
\]

is a standard hypothesis, not an established description of these dilution data. Limitations:

- With two widths, \(y\) is unidentifiable.
- A constant \(bM^{-y}\) is only the lowest truncation of an irrelevant correction. Slevin–Ohtsuki write \(M^yF_1(u)\), allowing the correction to depend on the relevant scaling variable.
- If classical percolation geometry contributes, its correction is likely \(p\)-dependent through \(\xi_{\rm perc}(p)/M\), not a constant amplitude times \(M^{-y}\).
- A fourth-order polynomial is not automatically adequate because it lowers \(\chi^2\) in one benchmark. Model order must be tested on the dilution data themselves.

A more honest workflow is to compare several ansaetze and report their spread:

1. pairwise-crossing extrapolation \(p^*(M)=p_q+cM^{-\omega}\);
2. one-parameter FSS with \(\nu\) fixed to the literature value, to obtain a less biased \(p_q\);
3. FSS with \(\nu\) free but with a wide literature prior;
4. optional two-correction or \(p\)-dependent percolation-correction models only if enough widths exist.

---

## 6. BCC measurement: meaning, novelty, and stop conditions

### 6.1 Why it could be publishable

A BCC site-dilution threshold \(p_q(E)\) is a non-universal, lattice-specific quantity. The audit literature search did not find a direct BCC quantum site-percolation threshold. Eilmes, Fischer, and Römer (2008) studied the BCC **Anderson model with diagonal disorder**, not site dilution, and therefore do not supply the desired number.

A publishable result would be:

- a validated BCC \(p_q(E)\) at a clearly specified energy;
- an uncertainty that includes size, length, statistics, boundary conditions, and fitting-model systematics;
- evidence that the run is in the orthogonal class;
- preferably a second energy or an SC/BCC comparison at matched reduced energy.

A new measurement of \(\nu\) is not the main contribution. The exponent is expected to be universal; it is a validation check.

### 6.2 BCC-specific stop conditions

**1. The published and repository BCC constructions disagree.**

Eilmes et al., *Phys. Rev. B* **77**, 245117 (2008), Sec. II.2, state that the BCC transverse connectivity matrix is singular for all even \(M\) and use odd widths \(M=3,5,\ldots,15\). The repository instead says only multiples of four are singular (`src/lattice.py:25-33,104-106`) and proposes \(M=4,6,8,10\) (`runs/bcc_dilution.py:64-67`).

This audit does not adjudicate the implementation. The discrepancy must be resolved by an independent clean-lattice and connectivity validation before any BCC dilution data are interpreted.

**2. The proposed widths mix boundary conditions.**

The current BCC plan uses twisted boundary conditions for \(M=4,8\) and untwisted conditions for \(M=6,10\). Those data should not be combined in one FSS fit unless equivalence is demonstrated.

**3. A generic complex twist can break time reversal.**

An arbitrary transverse phase is not automatically a harmless numerical device. If it corresponds to a nonzero flux through the transverse torus, the model is in the unitary class, whose 3D exponent is about \(1.43\), not the orthogonal value about \(1.57\). Slevin and Ohtsuki (2014), Table 5, gives \(\nu_{\rm AI}=1.571\) and \(\nu_{\rm A}=1.43\).

Use untwisted, time-reversal-preserving widths, or a demonstrably gauge-equivalent construction, or use open/antiperiodic boundaries with explicit boundary corrections. Do not mix unitary and orthogonal data.

**4. The BCC solver has no independent benchmark.**

Before dilution, reproduce the BCC Anderson benchmark of Eilmes et al.: \(W_c\simeq20.85\) at \(E=0\), \(\nu\simeq1.6\), using validated widths. This tests geometry, bandwidth, boundary conditions, transfer matrices, and FSS in one experiment.

**5. The energy and size range have not been piloted.**

The runbook's expected \(p_q\simeq0.358\) is not a prediction; it is an unjustified ratio transfer. A coarse scan must first locate the BCC crossing region and estimate \(p_q-p_c\).

### 6.3 Publishability verdict

- **Current proposed production run:** not publishable as a precision measurement.
- **Coarse BCC pilot:** useful and necessary, but should be reported as a pilot.
- **Validated BCC \(p_q(E)\) with \(\sim0.005\)–\(0.01\) uncertainty:** likely publishable as a focused numerical result, especially with a second energy or matched-energy SC comparison.
- **Full BCC mobility edge:** stronger contribution, but substantially more compute.

---

## 7. Claims that must be withdrawn or revalidated

### Withdraw now

1. \(p_q=0.51670\) as an SC measurement.
2. \(\nu=1.5992\) as confirmation of orthogonal universality.
3. “\(M=8\) is mathematically incapable” and “\(M\geq10\) is uncontaminated.”
4. “The collapse confirms the scaling ansatz.”
5. “\(\chi^2/\mathrm{dof}=1.068\) demonstrates robustness.”
6. The \(y\pm0.08\) systematic for the two-width SC fit.
7. The BCC prediction \(p_q\simeq0.358\) from ratio scaling.
8. The Harris criterion as a BCC success gate.
9. The specific \(E=0\) numerical values as repository-supported results.
10. The abstract/conclusion wording that the SC threshold and exponent have been “resolved” (`docs/manuscript/main.tex:59`; `docs/manuscript/sections/conclusions.tex:10-12`).

### Revalidate before use

1. The mechanism of small-width failure: percolation crossover versus ordinary finite-size corrections.
2. The quantitative \(\xi_{\rm perc}\) estimates, including the amplitude.
3. The claim that \(E=3.1t\) is safely in the AI regime for BCC.
4. The BCC connectivity, singular-width rule, and boundary conditions.
5. \(L=10^4\) and \(N=500\) for dilution and BCC.
6. The polynomial order and correction form for dilution.
7. All figure captions and numerical provenance.

---

## 8. Prioritized physics plan

### P0 — Immediate manuscript and documentation correction

**No new compute required.**

- Reframe the SC dilution result as pilot evidence for width-dependent crossover.
- Remove the precise \(p_q\), the universality confirmation, and the sharp \(M=8\)/\(M=10\) claims.
- Correct the data inventory, estimator definition, Lyapunov-spectrum dimension, bootstrap description, and figure provenance.
- State explicitly that BCC has not been run.
- Remove the Harris criterion and ratio-transfer prediction from the BCC plan.

**Gate 0:** every numerical claim in the manuscript traces to a named data file and a frozen analysis configuration; no claim exceeds what the fit-identifiability analysis supports.

### P1 — Reanalyze all existing SC data without new TMM runs

- Perform true bootstrap resampling of the 500 stored realizations.
- Use multi-start or global variable-projection fits; do not report a single local minimum.
- Profile \(p_q\) and \(\nu\); report the full confidence region.
- Scan polynomial orders, fit windows, width subsets, \(y\) values including literature-motivated values, and correction forms.
- Compare pairwise-crossing extrapolation with FSS.
- Quantify the spread across reasonable models and use it as a systematic uncertainty.

**Gate 1:** either a stable SC constraint emerges, or the manuscript explicitly labels the SC result as non-quantitative. Do not force a precise value from the current two-width fit.

### P2 — Establish SC size convergence

- Add \(M=14\) or \(16\) first, as proposed in `docs/next_steps.md:45-51`.
- Add \(M=20\) and, if needed, \(24\) until crossing drift and extrapolated \(p_q\) stabilize.
- Concentrate the fine \(p\) grid near \(0.48\)–\(0.54\); retain a coarse grid to detect spurious crossings.
- Keep energy, boundary conditions, and estimator fixed.

**Gate 2:** at least four widths; monotonic and interpretable crossings; adding the largest width changes the extrapolated \(p_q\) by less than about \(0.005\); the result is compatible with the SC literature value at the \(0.01\) level, not at the \(0.0004\) level.

### P3 — Validate the BCC model independently

- Reconcile the BCC connectivity and singular-width rule with Eilmes et al.
- Verify the clean dispersion \(\epsilon(\mathbf k)=-8t\cos(k_xa/2)\cos(k_ya/2)\cos(k_za/2)\) and half-bandwidth \(8t\).
- Reproduce the BCC Anderson benchmark \(W_c\simeq20.85\), \(\nu\simeq1.6\).
- Test periodic, antiperiodic, and open transverse boundaries.
- Ensure every width used in the final fit has the same time-reversal class.

**Gate 3:** BCC Anderson \(W_c\) within a pre-agreed tolerance of the published value, exponent consistent with AI, and no significant boundary-condition or symmetry-class drift.

### P4 — BCC energy and size pilot

- Run coarse scans at \(E=3.1t\) and at least one comparison energy, preferably matched by \(E/(zt)\) or \(E/E_{\rm half}\).
- Use moderate \(L\) and \(N\) for exploration.
- Locate the crossing region and estimate \(p_q-p_c\).
- Compute \(\xi_{\rm perc}(p_q)\) with a realistic amplitude and choose widths accordingly.

**Gate 4:** a coherent crossing region is found; no evidence of chiral, band-edge, or percolation-dominated artifacts; the largest width is several times the estimated classical length across the intended fit window.

### P5 — BCC production measurement

- Use at least four or five validated, time-reversal-preserving widths spanning roughly a factor of two.
- Use \(L=10^4\) only after the \(L\)-convergence test; otherwise increase it.
- Use at least 500 realizations per point, with more at the points dominating \(p_q\).
- Apply the P1 multi-model analysis and raw bootstrap.
- Report \(p_q\), not a claimed new \(\nu\). Treat \(\nu\) as a consistency check.

**Gate 5:** stable \(p_q\) under size, \(L\), \(N\), boundary, window, polynomial-order, and correction-model changes; held-out widths/points are predicted within errors; the final uncertainty is dominated by quantified systematics, not optimizer behavior.

### P6 — Write the BCC paper around the validated observable

- Lead with \(p_q(E)\) and its uncertainty.
- Compare with SC only at matched reduced energy or with a clear explanation of the energy choice.
- Treat \(p_q/p_c\) as a descriptive material parameter, not a universal ratio.
- Include the BCC Anderson benchmark and boundary-condition tests as validation.
- Release the raw realizations and exact fit configuration.

---

## 9. Validation gates

| Gate | Requirement | Failure action |
|---|---|---|
| Data provenance | One data file and frozen configuration per reported number; no duplicate/mislabeled files | Stop publication; rebuild provenance table |
| SC benchmark | Broadly reproduce \(W_c\simeq16.5\), \(\nu\simeq1.57\); report model spread | Diagnose before any dilution claim |
| Fit identifiability | Multi-start/global fit and profile likelihood; no single local minimum | Label result as pilot only |
| \(L\)-convergence | Doubling \(L\) changes \(\Lambda_M\) by \(<0.2\%\) and \(p_q\) by \(<0.001\) at the largest width | Increase \(L\) or inflate systematic |
| \(N\)-convergence | Independent seeds and \(N\) variation change \(p_q\) by \(<0.001\) | Increase statistics |
| Size convergence | At least four widths; largest-width addition changes extrapolated \(p_q\) by \(<0.005\) | Add widths or report only a bound |
| Crossing coherence | Crossings are monotonic/interpretable; no spurious multiple crossings | Revisit energy, window, and symmetry |
| BCC geometry | Clean dispersion, bandwidth, connectivity, and Anderson benchmark validated | Do not run production BCC dilution |
| BCC symmetry | All fitted widths are time-reversal preserving and in the same class | Separate datasets; never mix AI and A |
| Boundary conditions | Periodic/antiperiodic/open differences are quantified and below target uncertainty | Add boundary systematic or change geometry |
| FSS robustness | \(p_q\) envelope over order, window, \(y\), correction form, and initialization is below target uncertainty | Do not quote a precise \(p_q\) |
| Goodness of fit | \(Q>0.1\) or a justified error model with \(\chi^2/\mathrm{dof}\) near 1 | Improve model/errors; do not relax threshold to 3 |
| Held-out prediction | Fit excluding largest width or part of the \(p\) window predicts omitted data | Reject ansatz |
| Literature comparison | SC agreement claimed only at the precision supported by the data | Weaken or withdraw comparison |

---

## 10. Literature used

1. **L. Ujfalusi and I. Varga**, *Phys. Rev. B* **90**, 174203 (2014), [arXiv:1405.1985](https://arxiv.org/abs/1405.1985). Table II supplies the SC values \(p_q(3.1)=0.50628\), \(p_q(0.7)=0.38402\), \(p_q(0.1)=0.45384\), the corresponding exponent intervals, and \(L_{\min}=20\) at \(E=3.1\). The paper also documents chiral/anomalous localization near \(E=0\).

2. **K. Slevin and T. Ohtsuki**, *Phys. Rev. Lett.* **82**, 382 (1999), [arXiv:cond-mat/9812065](https://arxiv.org/abs/cond-mat/9812065). Basis for corrections-to-scaling FSS, the \(Q>0.1\) criterion, and fitted irrelevant exponents of magnitude roughly 2.8–3.9 for the \(\Lambda\) observable.

3. **K. Slevin and T. Ohtsuki**, *New J. Phys.* **16**, 015012 (2014), [DOI:10.1088/1367-2630/16/1/015012](https://doi.org/10.1088/1367-2630/16/1/015012). Gives \(\nu_{\rm AI}=1.571\) and, in Table 5, \(\nu_{\rm A}=1.43\); important for assessing complex-twist/time-reversal issues in BCC.

4. **A. Rodriguez, L. J. Vasquez, K. Slevin, and R. A. Römer**, *Phys. Rev. B* **84**, 134209 (2011), [arXiv:1107.5736](https://arxiv.org/abs/1107.5736). Multifractal FSS, treatment of correlations, and stability under changing expansion orders. Their \(\nu=1.590\) is for a different observable and should not be conflated with the TMM \(\Lambda_M\) exponent.

5. **A. Eilmes, A. M. Fischer, and R. A. Römer**, *Phys. Rev. B* **77**, 245117 (2008), [arXiv:0801.3338](https://arxiv.org/abs/0801.3338). BCC/FCC Anderson TMM benchmark. Sec. II.2 states that the BCC connectivity is singular for all even \(M\) and uses odd widths; the BCC benchmark is \(W_c\simeq20.85\), \(\nu\simeq1.6\).

6. **M. Porto, A. Bunde, S. Havlin, and H. E. Roman**, *Phys. Rev. E* **56**, 1667 (1997), [DOI:10.1103/PhysRevE.56.1667](https://doi.org/10.1103/PhysRevE.56.1667). Gives the 3D backbone fractal dimension \(D_B=1.87\pm0.03\) and walk dimension \(d_w^B=3.09\pm0.03\). It does not derive the quantum beta function used in the manuscript.

7. **E. Abrahams, P. W. Anderson, D. C. Licciardello, and T. V. Ramakrishnan**, *Phys. Rev. Lett.* **42**, 673 (1979), [DOI:10.1103/PhysRevLett.42.673](https://doi.org/10.1103/PhysRevLett.42.673). Scaling theory of localization and the absence of a metal below two dimensions in the orthogonal class.

8. **C. D. Lorenz and R. M. Ziff**, *J. Phys. A* **31**, 8147 (1998), [arXiv:cond-mat/9806224](https://arxiv.org/abs/cond-mat/9806224). Precise BCC site-percolation threshold \(p_c=0.2459615(10)\).

9. **G. Schubert and H. Fehske**, [arXiv:0905.2537](https://arxiv.org/abs/0905.2537). Review of quantum percolation, including anomalous localization at the band center and the distinction between classical connectivity and quantum transport.

10. **J. T. Chayes et al.**, *Phys. Rev. Lett.* **57**, 2999 (1986). Origin of the Harris/Chayes bound \(\nu\geq2/d\). The bound is not a validation criterion for the proposed BCC measurement.

11. **Electron Spectrum Topology and Giant Density-of-States Singularities in Cubic Lattices**, [arXiv:2202.02133](https://arxiv.org/abs/2202.02133). Gives the nearest-neighbour BCC dispersion and the strong band-centre DOS singularity, relevant to energy selection.

---

## Final assessment

The project has a sound physical question and a useful computational starting point. The SC Anderson data are sufficient for a sanity check, and the SC dilution data are sufficient to demonstrate that small widths are problematic. They are not sufficient to quote a precise SC threshold or to declare a clean asymptotic regime.

The proposed BCC threshold is worth pursuing because it is lattice-specific and apparently unmeasured. It becomes scientifically meaningful only after the BCC solver is benchmarked, the boundary conditions preserve the intended symmetry class, and the threshold is shown to be stable against size, length, statistics, and fitting-model changes. Until then, the correct status is: **SC dilution pilot complete; BCC measurement not yet started; manuscript claims require substantial withdrawal and revalidation.**
