#!/bin/bash
set -euo pipefail
PY="${1:?usage: run_benchmark_suite.sh /path/to/LLM_chaos [output_dir]}"
OUT="${2:-results/benchmarks}"
mkdir -p "$OUT"

run_case() {
    lattice=$1; M=$2; E=$3; W=$4; p=$5; L=$6; n=$7; qr=$8
    name="${lattice}_M${M}_L${L}_N${n}_${qr}"
    echo "BENCHMARK $name"
    "$PY" scripts/benchmark_tmm.py \
        --lattice "$lattice" --M "$M" --E "$E" --W "$W" --p "$p" \
        --L "$L" --n-real "$n" --qr-method "$qr" --repeats 3 \
        --output "$OUT/${name}.json"
}

run_case sc 8  3.1 0.0 0.505 1000 100 auto
run_case sc 10 3.1 0.0 0.505 1000 100 auto
run_case sc 12 3.1 0.0 0.505 1000 50  auto
run_case bcc 5 3.1 0.0 0.50  1000 100 auto
run_case bcc 7 3.1 0.0 0.50  1000 100 auto
run_case bcc 9 3.1 0.0 0.50  1000 50  auto
