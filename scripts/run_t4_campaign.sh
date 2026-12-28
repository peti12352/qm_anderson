#!/bin/bash
# T4 campaign after the BCC Anderson production benchmark.
set -euo pipefail
PY="${PY:-/home/grego/LLM_chaos_lab/x11/.pixi/envs/default/bin/LLM_chaos}"
cd "$(dirname "$0")/.."

"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode anderson --M 7 --E 0 \
  --L 20000 --n-real 200 --batch-size 50 --qr-interval 2 --absent-energy 1e7 \
  --values 20.3,20.45,20.6,20.75,20.9,21.05,21.2,21.35,21.5 \
  --output data/bcc_anderson_M7_L20000.h5 \
  --checkpoint-dir data/checkpoints/bcc_anderson_M7_L20000

"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 7,9 --E 3.1 \
  --L 10000 --n-real 50 --batch-size 50 --qr-interval 2 --absent-energy 1e7 \
  --values 0.28,0.32,0.36,0.40,0.44,0.48,0.52 \
  --output data/bcc_dilution_E3p1_pilot.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3p1_pilot

"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 7,9 --E 4.13 \
  --L 10000 --n-real 50 --batch-size 50 --qr-interval 2 --absent-energy 1e7 \
  --values 0.36,0.40,0.44,0.48,0.52,0.56,0.60 \
  --output data/bcc_dilution_E4p13_pilot.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E4p13_pilot

"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 7 --E 3.1 \
  --L 10000 --n-real 50 --batch-size 50 --qr-interval 1 --absent-energy 1e8 \
  --values 0.45 --output data/bcc_regulator_M7_E3p1_V1e8.h5 \
  --checkpoint-dir data/checkpoints/bcc_regulator_M7_E3p1_V1e8

"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 7 --E 4.13 \
  --L 10000 --n-real 50 --batch-size 50 --qr-interval 1 --absent-energy 1e8 \
  --values 0.50 --output data/bcc_regulator_M7_E4p13_V1e8.h5 \
  --checkpoint-dir data/checkpoints/bcc_regulator_M7_E4p13_V1e8

"$PY" scripts/convergence_scan.py \
  --lattice sc --M 10 --E 0 --W 16.54 --p 1.0 \
  --lengths 20000,50000 --n-real 100 --batch-size 50 --absent-energy 1e7 \
  --output results/conv_sc_anderson_m10_x11.json

"$PY" scripts/vacancy_convergence.py \
  --lattice sc --M 10 --L 10000 --E 3.1 --p 0.505 \
  --n-real 50 --batch-size 50 --vacancies 1e6,1e7,1e8 \
  --qr-methods auto,householder \
  --output results/vacancy_convergence_sc_m10_production_controls.json

"$PY" runs/llm_chaos_scan.py \
  --lattice sc --mode dilution --M 14 --E 3.1 \
  --L 20000 --n-real 100 --batch-size 50 --qr-interval 1 --absent-energy 1e7 \
  --values 0.48,0.50,0.54 \
  --output data/sc_dilution_E3p1_M14_fullqr_check.h5 \
  --checkpoint-dir data/checkpoints/sc_dilution_E3p1_M14_fullqr_check

for M in 8 10 12; do
  "$PY" runs/llm_chaos_scan.py \
    --lattice sc --mode dilution --M "$M" --E 3.1 \
    --L 20000 --n-real 100 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
    --values 0.50,0.505,0.51,0.515 \
    --output "data/sc_dilution_M${M}_matched_controls.h5" \
    --checkpoint-dir "data/checkpoints/sc_dilution_M${M}_matched_controls"
done

bash scripts/run_bcc_dilution_production.sh

E=3.1 M_LIST=9,11,13 \
P_VALUES=0.28,0.29,0.30,0.31,0.32,0.33,0.34,0.35,0.36,0.37,0.38,0.39,0.40 \
  bash scripts/run_bcc_dilution_production.sh
