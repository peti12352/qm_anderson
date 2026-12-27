#!/bin/bash
# Optimization benchmarks.  Run through nohup for long compilations.
set -euo pipefail
PY="${1:?usage: run_optimization_benchmarks.sh /path/to/LLM_chaos [output_dir]}"
OUT="${2:-results/optimization_benchmarks}"
mkdir -p "$OUT"

run_case() {
    name=$1; shift
    echo "BENCHMARK $name"
    "$PY" scripts/benchmark_tmm.py --lattice sc --M 10 --E 3.1 --p 0.505 \
        --L 1000 --repeats 3 --output "$OUT/${name}.json" "$@"
}

run_case auto_n100 --n-real 100 --qr-method auto --qr-interval 1
run_case interval2_n100 --n-real 100 --qr-method auto --qr-interval 2
run_case householder_n100 --n-real 100 --qr-method householder --qr-interval 1
run_case householder_interval2_n100 --n-real 100 --qr-method householder --qr-interval 2
run_case auto_n50 --n-real 50 --qr-method auto --qr-interval 1
run_case auto_n200 --n-real 200 --qr-method auto --qr-interval 1

run_bcc() {
    name=$1; shift
    echo "BENCHMARK $name"
    "$PY" scripts/benchmark_tmm.py --lattice bcc --M 7 --E 3.1 --p 0.50 \
        --L 1000 --repeats 3 --output "$OUT/${name}.json" "$@"
}
run_bcc bcc_auto_n100 --n-real 100 --qr-method auto --qr-interval 1
run_bcc bcc_interval2_n100 --n-real 100 --qr-method auto --qr-interval 2
run_bcc bcc_householder_interval2_n100 --n-real 100 --qr-method householder --qr-interval 2
