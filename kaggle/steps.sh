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
      --concurrency 1,8,32 --prompt 64 --output 64 --runs 3 --bandwidth "$bw" --profile --out "$RES/engine_$name.json" "$@"
  }
  engine 1.5b_fp16 "$LARGE" fp16 0
  engine 1.5b_fp16_tc "$LARGE" fp16 8
  engine 1.5b_fp16_tc_grouped "$LARGE" fp16 8 --grouped-attention
  engine 1.5b_int4 "$LARGE" int4 0
  engine 1.5b_int4all_tc "$LARGE" int4-all 8 --grouped-attention

  ppl() {  # ppl NAME MODEL PRECISION
    step "ppl_$1" 180 "$BUILD/eval_perplexity" "$2" /tmp/test.safetensors "$3" 64 "$RES/ppl_$1.json" 8
  }
  rm -f "$SMALL/importance.safetensors" "$LARGE/importance.safetensors"
  if step make_tokens 240 bash -c 'for s in test train; do python3 "$REPO/tools/make_tokens.py" "$SMALL" /tmp/$s.safetensors $s || exit 1; done'; then
    ppl 0.5b_fp16 "$SMALL" fp16
    ppl 1.5b_fp16 "$LARGE" fp16
    ppl 0.5b_int4_uncalibrated "$SMALL" int4
    ppl 1.5b_int4_uncalibrated "$LARGE" int4
    for size in 0.5b 1.5b; do
      [ "$size" = 0.5b ] && dir="$SMALL" || dir="$LARGE"
      step "calibrate_$size" 180 "$BUILD/pagedllm_calibrate" "$dir" /tmp/train.safetensors 64 || continue
      ppl "${size}_int4" "$dir" int4
      ppl "${size}_int4-all" "$dir" int4-all
    done
  fi
fi
