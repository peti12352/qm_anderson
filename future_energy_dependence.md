# Future BCC energy-dependence study

## Goal and recommended scope

For a focused paper, measure the BCC quantum site-percolation mobility edge
`p_q(E)` at two energies first:

- `E=4.13t`: primary, matched reduced energy to SC `E=3.1t`;
- `E=3.1t`: second BCC energy, closer to the band center.

Add a third BCC energy later only if the first two show interesting structure or
if a full `p_q(E)` curve is the central claim.

## Method choice

| Goal | Recommended method | Reason |
|---|---|---|
| 2-3 precise BCC thresholds | Transfer matrix method (TMM) | Existing validated code, direct localization length, good physics per GPU-hour |
| ~10 energies with Ujfalusi-Varga-like breadth | Exact-deletion diagonalization + finite-size/multifractal analysis on HPC | Embarrassingly parallel, natural for broad phase diagrams |
| ~10 threshold-only energies on the current two GPUs | TMM is feasible but expensive | Likely a multi-week campaign; still narrower than a full diagonalization study |

BCC exact deletion is possible: build the BCC graph, keep the largest cluster,
and diagonalize its sparse Hamiltonian. It is not a drop-in replacement for the
current solver and is not obviously faster on GPUs. Sparse eigensolvers are much
less GPU-efficient than the TMM/QR kernel, and BCC's higher coordination increases
cluster-matrix cost.

## Why the methods differ

- Ujfalusi-Varga use physical cube size `L=20..140` as a finite-size scaling
  variable and measure eigenfunction multifractal exponents.
- TMM uses transverse width `M` as the finite-size scaling variable and a long
  propagation length `L` to converge `gamma_min`, hence `xi_M=1/gamma_min` and
  `Lambda_M=xi_M/M`.
- Their 45 million eigenfunctions support many energies, sizes, occupations,
  and multifractal observables. That count is not required for a TMM threshold.
- The full Lyapunov spectrum is audit data; the publishable TMM quantities are
  `Lambda_M`, crossing drift, `p_q(E)`, and `nu`.

## Physical conventions

- Use odd, untwisted BCC widths with periodic transverse boundaries.
- Production `Vabs=1e7`, with selected `Vabs=1e8` checks only when needed.
- `L=20000` is the production propagation length; repeat selected points at
  `L=50000` only if length drift threatens the target uncertainty.
- Use raw-realization bootstrap and matched random fields across widths/points.
- Report `p_q(E)` and `nu` with statistical and systematic uncertainties kept
  separate.

## Practical next step

Finish BCC `E=4.13` and SC `E=3.1`, then run a larger-width BCC `E=3.1` coarse
pilot to locate the crossing before committing to a fine production grid. A
third BCC energy should be chosen after seeing the first two thresholds and the
available compute budget.
