#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd "$(dirname "$0")/.." && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT

if [[ $(uname -sm) != 'Linux x86_64' ]]; then
    echo 'Linux x86-64 with AVX2 is required' >&2
    exit 1
fi

cmake -S "$source_dir" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -march=x86-64 -ffp-contract=off' >&2
cmake --build "$build" --target cml_dispatch_test -j 2 >&2
CML_BACKEND=avx2 "$build/cml_dispatch_test" avx2

# Resolve GSL's CBLAS calls against OpenBLAS.
cc -std=c11 -O3 -DNDEBUG -march=x86-64 -ffp-contract=off -Wall -Wextra -Wpedantic \
    -I"$source_dir/include" "$source_dir/benchmarks/compare_native.c" "$build/libcml.a" \
    -Wl,--no-as-needed -lopenblas -lgsl -llinear -lvl -lm -o "$build/compare_native"

cpu_list=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
cpu=${cpu_list%%[-,]*}
echo "Pinned CPU: $cpu" >&2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c "$cpu" "$build/compare_native"
