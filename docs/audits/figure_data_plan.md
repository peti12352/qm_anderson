# Publication data and figure plan

The goal is a compact paper with validated SC benchmarks, a BCC Anderson benchmark, and the new BCC quantum-percolation threshold at two energies. The following data are needed for credible figures and fits.

## Figure-ready datasets

| Figure | Required data | Status |
|---|---|---|
| SC Anderson crossing and collapse | Archived M=4,6,8,10, 40 W points, N=500, L=10000; refit with y=2.8 | Available; figures must be regenerated |
| SC dilution size convergence | M=8,10,12 archived plus M=14 at L=20000, N=500, fine p grid; M=16 only if drift persists | M=14 N=100 pilot running; production pending pilot |
| BCC Anderson crossing and collapse | M=7,9,11,13 at L=20000, N=200, W=20.3..21.5 | M=9 and M=7 complete; M=11 and M=13 queued on Spark |
| BCC dilution E=4.13 crossing and collapse | Precision widths M=9,11,13,15 at L=20000; N=500 for M=9,11,13 and N=200 for M=15; fine p grid 0.45-0.55. M=7 is a regulator diagnostic only. | Pilot complete; M=9,11,13 production queued on T4; M=15 queued on Spark |
| BCC dilution E=3.1 crossing and collapse | M=9,11,13 at L=20000, N=500, p=0.28-0.40; secondary energy with percolation-crossover diagnostics | Pilot complete; production queued |
| BCC p_q(E) and SC comparison | BCC thresholds at both energies plus SC literature/validation values | Pending BCC production |
| Length/regulator appendix | Existing SC/BCC L=1000..50000 and Vabs scans | Available; selected production-point repeats pending |
| Model robustness | y/order/window envelope and raw bootstrap for every reported threshold | Analysis scripts ready |

## Minimum production grid

For each final dilution width:

- 11-13 p points spanning approximately `p_q-0.03` to `p_q+0.03`, step 0.005-0.01.
- 4-6 coarse points farther from the crossing to exclude spurious branches.
- N=500 independent realizations per point; increase only if the bootstrap error limits the threshold.
- L=20000, with L=50000 repeats at the largest width and one point on each side.
- Vabs=1e7, with Vabs=1e8 repeats at selected points.
- Full-QR repeats at one point per lattice/energy to bound the two-step-QR optimization.

## Fit and plot rules

- Plot raw Lambda_M(p) with error bars and the fitted critical line.
- Show collapse both with and without the fitted correction; never present only a corrected collapse.
- Show the fit window and all widths used.
- Report crossing drift and the largest-width addition, not only a single fitted number.
- Use raw-realization bootstrap intervals and a separate model/systematic envelope.
- Do not mix L, boundary conditions, or symmetry classes in one fit without a quantified systematic.
