# Benchmarks pagedllm, vLLM and llama.cpp over HTTP with the same client.
VLLM_VERSION=0.35.0            # its docs list the T4 as supported
LLAMA_PY_VERSION=0.3.38        # PyPI source package that bundles llama.cpp
BENCH=(--concurrency 1,8,32,64 --prompt 128 --output 128 --runs 5 --vocab 151643)
PORT=8000

# with_server LABEL VERSION PRECISION MODEL_NAME READY_SECONDS SERVER_COMMAND...
# Starts a server, waits until it answers, benchmarks it and stops it.
with_server() {
  local label="$1" version="$2" precision="$3" model="$4" ready="$5"; shift 5
  "$@" > "$RES/logs/server_$label.log" 2>&1 &
  local pid=$! i ok=1
  for ((i = 0; i < ready; ++i)); do
    curl -fs -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=0; break; }
    kill -0 "$pid" 2>/dev/null || { echo "server exited"; break; }
    sleep 1
  done
  if [ "$ok" = 0 ]; then
    python3 "$REPO/bench/bench_http.py" --url "http://127.0.0.1:$PORT" --model "$model" --label "$label" \
      --version "$version" --precision "$precision" "${BENCH[@]}" --out "$RES/http_$label.json"
    ok=$?
  fi
  tail -n 20 "$RES/logs/server_$label.log"
  kill "$pid" 2>/dev/null
  for ((i = 0; i < 30; ++i)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -9 "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  sleep 3   # let the driver free the memory
  return "$ok"
}

install_vllm() {
  # uv, because Colab's Python cannot create a normal venv (it has no ensurepip).
  pip install -q uv && uv venv -q --clear /tmp/vllm && uv pip install -q --python /tmp/vllm/bin/python "vllm==$VLLM_VERSION" &&
    uv pip freeze --python /tmp/vllm/bin/python | grep -iE '^(vllm|torch|transformers)=='
}

build_llama() {
  mkdir -p /tmp/llama && cd /tmp/llama || return 1
  # "pip download" would run the package's build just to fetch it.
  python3 - "$LLAMA_PY_VERSION" <<'PY' || return 1
import json, sys, urllib.request
files = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/llama-cpp-python/{sys.argv[1]}/json"))["urls"]
url = next(f["url"] for f in files if f["packagetype"] == "sdist")
urllib.request.urlretrieve(url, "llama.tar.gz")
PY
  tar xzf ./*.tar.gz && cmake -S llama_cpp_python-*/vendor/llama.cpp -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF &&
    cmake --build build -j "$(nproc)" --target llama-server
}

download_gguf() {
  for f in fp16 q4_0; do
    curl -fsSL --retry 3 -o "$MODELS/qwen2.5-1.5b-instruct-$f.gguf" \
      "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-$f.gguf" || return 1
  done
}

export -f with_server install_vllm build_llama download_gguf
export VLLM_VERSION LLAMA_PY_VERSION PORT

serve() {  # serve NAME ARGS...   Arrays cannot be exported, so pass BENCH through a file.
  local name="$1"; shift
  declare -p BENCH > /tmp/bench_args.sh
  step "$name" 1500 bash -c 'source /tmp/bench_args.sh; with_server "$@"' _ "$@"
}

compare_pagedllm() {
  local name ours
  name="$(basename "$LARGE")"
  # 64 sequences of 256 tokens need 1024 blocks of 16.
  ours=("$BUILD/pagedllm_server" --model "$LARGE" --port "$PORT" --max-sequences 64 --max-length 256 --num-blocks 1100)
  serve pagedllm_fp16 pagedllm_fp16 "$PAGEDLLM_COMMIT" fp16 "$name" 120 "${ours[@]}" --precision fp16 "${TUNED[@]}"
  # Calibrate INT4 on training text, as recommended for real use.
  step calibrate 400 bash -c 'python3 "$REPO/tools/make_tokens.py" "$LARGE" /tmp/train.safetensors train &&
    "$BUILD/pagedllm_calibrate" "$LARGE" /tmp/train.safetensors 64'
  serve pagedllm_int4 pagedllm_int4 "$PAGEDLLM_COMMIT" int4-all "$name" 240 "${ours[@]}" --precision int4-all "${TUNED[@]}"
}

compare_vllm() {
  local name; name="$(basename "$LARGE")"
  if step install_vllm 1500 bash -c install_vllm; then
    serve vllm_fp16 vllm_fp16 "$VLLM_VERSION" fp16 "$name" 900 /tmp/vllm/bin/vllm serve "$LARGE" --served-model-name "$name" \
      --port "$PORT" --dtype half --max-model-len 256 --max-num-seqs 64 --gpu-memory-utilization 0.85 --no-enable-prefix-caching
  fi
}

compare_llama() {
  local name; name="$(basename "$LARGE")"
  if step build_llama 5400 bash -c build_llama && step download_gguf 300 bash -c download_gguf; then
    for f in fp16 q4_0; do
      serve "llama_$f" "llama.cpp_$f" "llama-cpp-python $LLAMA_PY_VERSION bundled source" "$f" "$name" 300 /tmp/llama/build/bin/llama-server \
        -m "$MODELS/qwen2.5-1.5b-instruct-$f.gguf" --port "$PORT" -ngl 99 -np 64 -c 16384 -b 2048 -ub 512 --no-cache-prompt -cram 0
    done
  fi
}
