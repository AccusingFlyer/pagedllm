# Shared by the step files: checks, build and downloads.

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
  cmake -S "$REPO" -B "$BUILD" -DPAGEDLLM_CUDA=ON -DPAGEDLLM_SERVER=ON && cmake --build "$BUILD" -j "$(nproc)" --verbose
}

MODELS=/tmp/models
SMALL="$MODELS/Qwen2.5-0.5B-Instruct" LARGE="$MODELS/Qwen2.5-1.5B-Instruct"

download() {
  python3 -c "import torch, transformers, safetensors, pyarrow" || pip install -q torch transformers safetensors pyarrow || return 1
  for dir in "$SMALL" "$LARGE"; do
    mkdir -p "$dir"
    for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
      [ -s "$dir/$f" ] || curl -fsSL --retry 3 -o "$dir/$f" "https://huggingface.co/Qwen/$(basename "$dir")/resolve/main/$f" || return 1
    done
    sha256sum "$dir/model.safetensors"
  done
}

export -f check_gpu ensure_tools build download
export REPO RES BUILD MODELS SMALL LARGE

# pagedllm options chosen from measurements, used in final benchmarks.
TUNED=(--tensor-core-rows 8 --grouped-attention)

# Runs the checks and the build. Succeeds if GPU steps can follow.
ready_to_run() {
  local gpu=0 built=0
  step check_gpu 60 bash -c check_gpu && gpu=1
  step tools 300 bash -c ensure_tools && step build 400 bash -c build && built=1
  if [ "$built" = 1 ]; then
    step test_cpu 120 ctest --test-dir "$BUILD" -L cpu --output-on-failure --no-tests=error
  else
    skip test_cpu "build failed"
  fi
  if [ "$built" = 0 ] || [ "$gpu" = 0 ]; then
    skip gpu_steps "no T4 or build failed"
    return 1
  fi
  step test_gpu 180 ctest --test-dir "$BUILD" -L gpu -V --no-tests=error
  return 0
}
