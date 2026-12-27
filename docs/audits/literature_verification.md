# Literature verification for validation choices

Checked 27 December 2026 against accessible full texts where available.

## Simple-cubic quantum site percolation

Ujfalusi and Varga, Phys. Rev. B **90**, 174203 (2014), arXiv:1405.1985:

| E/t | p_c^Q | 95% interval | nu | smallest cube |
|---:|---:|---|---:|---:|
| 0.1 | 0.45384 | [0.45365,0.45402] | 1.591 | 20 |
| 0.7 | 0.38402 | [0.38387,0.38418] | 1.645 | 20 |
| 3.1 | 0.50628 | [0.50606,0.50647] | 1.603 | 20 |
| 4.1 | 0.63827 | [0.63806,0.63845] | 1.584 | 20 |

The inverse-variance average over eight reliable energies is `nu=1.622 [1.587,1.658]`. The Hamiltonian has hopping matrix element -1, zero onsite energy on occupied sites, and only the largest connected cluster is diagonalized. E=0 is not a precision benchmark because of molecular states, chiral anomaly, and poor scaling convergence.

## Anderson benchmarks

- Slevin and Ohtsuki, J. Phys. Soc. Jpn. **87**, 094703 (2018), arXiv:1805.11781: SC box disorder at E=0, `W_c=16.543 [16.541,16.545]`, `nu=1.572 [1.566,1.577]`, `Gamma_c=1.7372 [1.7359,1.7384]`.
- Slevin and Ohtsuki, PRL **82**, 382 (1999): box `W_c=16.54`, `nu=1.57`, fitted irrelevant exponent magnitude about 2.8 for the Lambda observable.
- Eilmes, Fischer, and Römer, PRB **77**, 245117 (2008), arXiv:0801.3338: BCC box disorder at E=0, `W_c=20.85(1)`, `nu=1.61(1)`; FCC `W_c=26.72(1)`, `nu=1.53(1)`. These are standard errors and broad sanity benchmarks. Their BCC TMM uses odd M because of the transverse connectivity convention.

## BCC quantum percolation

No verified primary BCC quantum site- or bond-percolation threshold was found through 27 December 2026. Classical BCC thresholds and the BCC Anderson critical disorder are not quantum-percolation thresholds.

## Consequences for this project

- Use SC E=3.1 as the primary dilution validation point.
- Use y=2.8 as a literature-motivated correction exponent, not y=1.12.
- Validate BCC first with the E=0 Anderson benchmark.
- For a lattice comparison, match reduced energy `E/(zt)` or `E/E_half`; BCC E=4.13t matches SC E=3.1t in `E/(zt)`.
- Report p_q(E), not an energy-independent p_q.
