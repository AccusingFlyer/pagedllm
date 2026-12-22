# What the next Kaggle run does. Sourced by entry.sh, cheapest checks first.
# Change this file and push to main to change the run; the notebook stays the same.
# Benchmark JSON goes in $RES, build output in $BUILD.

source "$REPO/kaggle/steps_common.sh"

if ready_to_run; then
  bw=0
  step bench_bandwidth 60 "$BUILD/bench_bandwidth" "$RES/bandwidth.json" &&
    bw="$(python3 -c "import json; print(json.load(open('$RES/bandwidth.json'))['results']['device_read']['max'])")"
  step bench_kernels 240 "$BUILD/bench_kernels" "$RES/kernels.json"
fi

if [ -n "${bw:-}" ] && step download 300 bash -c download; then
  step tokenizer 120 python3 "$REPO/tools/check_tokenizer.py" "$BUILD/test_tokenizer" "$SMALL"
  # Real weights against Hugging Face.
  if step make_reference 300 python3 "$REPO/tools/make_reference.py" "$SMALL" /tmp/ref.safetensors; then
    step reference_fp16 180 "$BUILD/test_reference" cuda "$SMALL" /tmp/ref.safetensors 0.5 "$RES/reference_fp16.json"
    step reference_tensor_core 180 "$BUILD/test_reference" cuda-tensor-core "$SMALL" /tmp/ref.safetensors 0.5 "$RES/reference_tensor_core.json"
  fi

  engine() {  # engine NAME MODEL PRECISION TENSOR_CORE_ROWS [EXTRA OPTIONS]
    local name="$1" model="$2" precision="$3" rows="$4"; shift 4
    step "engine_$name" 300 "$BUILD/bench_engine" --model "$model" --precision "$precision" --tensor-core-rows "$rows" \
      --prompt 64 --output 64 --runs 3 --bandwidth "$bw" --profile --out "$RES/engine_$name.json" "$@"
  }
  # Same settings as the earlier runs in results/, for before and after.
  engine 1.5b_fp16 "$LARGE" fp16 4 --concurrency 1,8,32
  engine 1.5b_int4all "$LARGE" int4-all 4 --concurrency 1,8,32
  # The server's default step size, which shortens the pauses that prompts cause.
  engine 1.5b_fp16_rows128 "$LARGE" fp16 4 --concurrency 8,32 --max-rows 128
  engine 1.5b_int4all_rows128 "$LARGE" int4-all 4 --concurrency 8,32 --max-rows 128
fi

# Rehearse the comparison with vLLM. Its numbers do not depend on our kernels.
if [ -n "${bw:-}" ]; then
  source "$REPO/kaggle/compare_common.sh"
  compare_pagedllm
  compare_vllm
fi
