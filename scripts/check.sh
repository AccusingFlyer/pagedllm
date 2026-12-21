#!/usr/bin/env bash
# Everything that can be checked without a GPU. Run before every push.
set -euo pipefail
cd "$(dirname "$0")/.."
flags=()
if command -v nvcc >/dev/null; then
  flags+=(-DPAGEDLLM_CUDA=ON)
  # Ubuntu's nvcc 12.0 does not support g++ 13.
  command -v g++-12 >/dev/null && flags+=(-DCMAKE_CUDA_HOST_COMPILER="$(command -v g++-12)")
else
  echo "nvcc not found: skipping the CUDA compile check (see scripts/setup_cloud.sh)"
fi
cmake -S . -B build "${flags[@]}"
cmake --build build -j "$(nproc)"
ctest --test-dir build --output-on-failure
bash tests/test_kaggle_harness.sh
