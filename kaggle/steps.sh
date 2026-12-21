# What the next Kaggle run does. Sourced by entry.sh, cheapest checks first.
# Change this file and push to main to change the run; the notebook stays the same.
# Benchmark JSON goes in $RES, build output in $BUILD.

export PAGEDLLM_REQUIRE_GPU=1   # a GPU test that skips itself is a failure here

check_gpu() {
  nvidia-smi || { echo "No GPU. Kaggle: Settings > Accelerator > GPU T4 x2. Colab: Runtime > Change runtime type > T4 GPU."; return 1; }
  nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | grep -q "T4" ||
    { echo "Expected a Tesla T4: results on another GPU are not comparable."; return 1; }
}

ensure_tools() {
  if ! command -v cmake; then pip install -q cmake || return 1; fi
  if ! command -v nvcc; then
    echo "nvcc missing from the Kaggle image, installing it"
    apt-get update -qq && apt-get install -y -qq --no-install-recommends nvidia-cuda-toolkit || return 1
  fi
  nvcc --version && cmake --version && g++ --version
}

build() {
  cmake -S "$REPO" -B "$BUILD" -DPAGEDLLM_CUDA=ON && cmake --build "$BUILD" -j "$(nproc)" --verbose
}

export -f check_gpu ensure_tools build
export REPO RES BUILD

gpu=0 built=0
step check_gpu 60 bash -c check_gpu && gpu=1
step tools 300 bash -c ensure_tools && step build 300 bash -c build && built=1

if [ "$built" = 1 ]; then
  step test_cpu 120 ctest --test-dir "$BUILD" -L cpu --output-on-failure --no-tests=error
else
  skip test_cpu "build failed"
fi

if [ "$built" = 1 ] && [ "$gpu" = 1 ]; then
  if step test_gpu 120 ctest --test-dir "$BUILD" -L gpu -V --no-tests=error; then
    step bench_bandwidth 120 "$BUILD/bench_bandwidth" "$RES/bandwidth.json"
  else
    skip bench_bandwidth "GPU tests failed"
  fi
else
  skip test_gpu "no T4 or build failed"
  skip bench_bandwidth "no T4 or build failed"
fi
