# Results directory

This directory contains lightweight, git-tracked numerical summaries and validation outputs. Raw HDF5 files remain in `data/` and on the GPU servers.

- `*length_extrapolation.json`: paired bar-length convergence fits.
- `vacancy_*.json`: finite-vacancy-regulator and QR checks. Pair residuals were corrected to `gamma_min + gamma_max_negative` on 2026-12-27; `gamma_min` values were always correct.
- `optimization_benchmarks_*/`: warmed GPU throughput and gamma checksums.
- `*pilot*.json`: provisional benchmark/pilot analyses; not asymptotic thresholds.
- `sc_size_convergence_archived.json`: archived M=8,10,12 FSS model/window envelope.

Every production HDF5 file has a companion checkpoint manifest containing the code commit, host, timestamp, JAX version, seed, grid, and per-point configuration hash.
