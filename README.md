# qm_anderson

Transfer-matrix calculation of the 3D Anderson transition and quantum site percolation on cubic lattices.

The sample is a bar with cross section M by M and length L. A QR-stabilized product of slice transfer matrices gives the Lyapunov spectrum. The observable is

\[
\Lambda_M = \left\langle \frac{1}{M\,\gamma_{\min}}\right\rangle ,
\]

where `gamma_min` is the smallest positive Lyapunov exponent and the average is over independent disorder realizations.

Anderson disorder means every site is occupied and the onsite energy is uniform on `[-W/2,W/2]`. Quantum percolation means no onsite disorder: each site is present with probability `p`, and the energy `E` is fixed.

## Status

27 December 2026:

- The SC solver is validated against clean-lattice Bloch limits and independent Householder QR at `L=10000`.
- The archived SC Anderson data reproduce the literature benchmark when the literature-motivated correction exponent `y=2.8` is used: `W_c=16.47965`, `nu=1.57258`.
- The archived SC dilution data are pilot data. They do not establish an asymptotic threshold; the May two-width result `p_q=0.51670` is withdrawn as a measurement.
- `data/sc_dilution.h5` is an exact duplicate of the E=3.1 file, not an E=0 dataset.
- BCC Anderson pilot (M=5,7,9, L=10000, N=100) provisionally reproduces `W_c=20.65 +/- 0.10`, `nu=1.75 +/- 0.15`; larger-width L=20000 production checks are running.
- No BCC dilution result exists yet. BCC production will use odd, untwisted widths and must first pass the BCC Anderson benchmark `W_c ~ 20.85`.
- The finite vacancy energy is a regulated binary-alloy approximation. Production uses `Vabs=1e7`; precision SC fits use M>=8 and BCC fits use M>=9, with regulator and length systematics tracked explicitly.

See `docs/next_steps.md` and `docs/audits/` for the full assessment.

## Run

Linux with CUDA 12 and pixi:

```bash
pixi install
pixi run test
```

Independent solver references:

```bash
python scripts/validate_solver.py
python scripts/validate_length.py --lengths 1000,3000,10000
```

Production scans use deterministic keys and per-point checkpoints:

```bash
python runs/llm_chaos_scan.py \
  --lattice sc --mode dilution --M 16 --E 3.1 \
  --L 10000 --n-real 500 --batch-size 100 \
  --minimum 0.48 --maximum 0.54 --n-values 13 \
  --output data/sc_dilution_E3p1_M16.h5 \
  --checkpoint-dir data/checkpoints/sc_dilution_E3p1_M16
```

On the GPU servers, launch Python through the `LLM_chaos` interpreter symlink so the process appears with the requested neutral name.

## Files

```text
src/          transfer matrix, FSS, variable-projection FSS, HDF5 I/O
runs/         legacy benchmark/dilution scripts and llm_chaos_scan.py
scripts/      independent solver validation and benchmarks
analysis/     archived-data audit and FSS pipeline validation
tests/        unit, synthetic-recovery, and production-length QR tests
docs/audits/  data, manuscript, literature, and solver assessments
```
