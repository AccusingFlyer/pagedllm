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

gpu=0 built=0 data=0 bw=0
step check_gpu 60 bash -c check_gpu && gpu=1
step tools 300 bash -c ensure_tools && step build 400 bash -c build && built=1

if [ "$built" = 1 ]; then
  step test_cpu 120 ctest --test-dir "$BUILD" -L cpu --output-on-failure --no-tests=error
else
  skip test_cpu "build failed"
fi

if [ "$built" = 1 ] && [ "$gpu" = 1 ]; then
  step test_gpu 180 ctest --test-dir "$BUILD" -L gpu -V --no-tests=error
  step bench_bandwidth 60 "$BUILD/bench_bandwidth" "$RES/bandwidth.json" &&
    bw="$(python3 -c "import json; print(json.load(open('$RES/bandwidth.json'))['results']['device_read']['max'])")"
  step bench_kernels 180 "$BUILD/bench_kernels" "$RES/kernels.json"
  step download 300 bash -c download && data=1
else
  skip gpu_steps "no T4 or build failed"
fi

if [ "$data" = 1 ]; then
  step tokenizer 120 python3 "$REPO/tools/check_tokenizer.py" "$BUILD/test_tokenizer" "$SMALL"
  # Real weights against Hugging Face.
  if step make_reference 300 python3 "$REPO/tools/make_reference.py" "$SMALL" /tmp/ref.safetensors; then
    step reference_fp16 180 "$BUILD/test_reference" cuda "$SMALL" /tmp/ref.safetensors 0.5 "$RES/reference_fp16.json"
    step reference_tensor_core 180 "$BUILD/test_reference" cuda-tensor-core "$SMALL" /tmp/ref.safetensors 0.5 "$RES/reference_tensor_core.json"
  fi

  engine() {  # engine NAME MODEL PRECISION TENSOR_CORE_ROWS
    step "engine_$1" 240 "$BUILD/bench_engine" --model "$2" --precision "$3" --tensor-core-rows "$4" \
      --concurrency 1,8,32 --prompt 128 --output 128 --runs 3 --bandwidth "$bw" --profile --out "$RES/engine_$1.json"
  }
  engine 1.5b_fp16 "$LARGE" fp16 0
  engine 1.5b_fp16_tc "$LARGE" fp16 8
  engine 1.5b_int4 "$LARGE" int4 0
  engine 1.5b_int4all_tc "$LARGE" int4-all 8

  if step make_tokens 120 python3 "$REPO/tools/make_tokens.py" "$SMALL" /tmp/tokens.safetensors; then
    for p in fp16 int4 int4-all; do
      step "ppl_0.5b_$p" 180 "$BUILD/eval_perplexity" "$SMALL" /tmp/tokens.safetensors "$p" 64 "$RES/ppl_0.5b_$p.json" 8
      step "ppl_1.5b_$p" 240 "$BUILD/eval_perplexity" "$LARGE" /tmp/tokens.safetensors "$p" 64 "$RES/ppl_1.5b_$p.json" 8
    done
  fi
fi
