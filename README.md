# pagedllm

[![CI](https://github.com/AccusingFlyer/pagedllm/actions/workflows/ci.yml/badge.svg)](https://github.com/AccusingFlyer/pagedllm/actions/workflows/ci.yml)

An LLM inference engine in C++ and CUDA, written from scratch: hand-written kernels, a paged KV cache, continuous batching and INT4 weights. Target models are Qwen2.5-0.5B and 1.5B Instruct on a single Tesla T4.

**In development.** The CPU and CUDA engines work and match Hugging Face. Performance tuning is under way and the comparison with vLLM and llama.cpp has not been run, so there are no headline numbers here yet. Raw measurements so far are in [results](results). See [STATUS.md](STATUS.md).

## What is inside

```mermaid
flowchart LR
  A[HTTP server] --> B[Tokenizer]
  B --> C[Scheduler<br/>continuous batching]
  C <--> D[Block manager<br/>paged KV cache]
  C -->|rows to compute| E[CUDA model]
  E --> F[Kernels<br/>matmul, attention, sampling]
  E -->|next tokens| C
```

- **CUDA kernels** for FP16 and INT4 matmul, tensor core matmul, paged grouped-query attention, rotary embeddings, RMSNorm, SwiGLU and sampling. Weights and cache are FP16 or INT4; arithmetic is FP32.
- **Paged KV cache** in 16-token blocks with reference counting and prefix sharing.
- **Continuous batching** with chunked prompts, a token budget per step, and preemption when blocks run out.
- **INT4 weights**: 5 bits per weight, with a scale and base per 32 weights. Optional calibration on sample text keeps precision where inputs are large.
- **OpenAI-style HTTP server** with streaming.
- **No inference library.** The engine uses no PyTorch and no ggml. The tokenizer, safetensors and JSON readers are written here too. The server uses [cpp-httplib](https://github.com/yhirose/cpp-httplib).

New to GPU programming? [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md) explains the whole system from the start.

## Build and test

You need CMake 3.18+ and a C++17 compiler. Without a GPU, `PAGEDLLM_EMULATE` runs the real kernel source on the CPU:

```bash
cmake -S . -B build -DPAGEDLLM_EMULATE=ON && cmake --build build -j && ctest --test-dir build --output-on-failure
```

With an NVIDIA GPU and the CUDA toolkit:

```bash
cmake -S . -B build -DPAGEDLLM_CUDA=ON -DPAGEDLLM_SERVER=ON && cmake --build build -j && ctest --test-dir build --output-on-failure
```

## Run a model

Download `config.json`, `tokenizer.json` and `model.safetensors` for [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) into a folder. On the CPU:

```bash
./build/pagedllm path/to/Qwen2.5-0.5B-Instruct "What is the capital of France?"
```

On a GPU, start the server:

```bash
./build/pagedllm_server --model path/to/Qwen2.5-0.5B-Instruct --precision int4
```

Then send it a request:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

For better INT4 quality, calibrate once per model folder. INT4 then picks the result up by itself:

```bash
pip install torch transformers safetensors pyarrow
python tools/make_tokens.py path/to/Qwen2.5-0.5B-Instruct train.safetensors train
./build/pagedllm_calibrate path/to/Qwen2.5-0.5B-Instruct train.safetensors
```

## Check against Hugging Face

```bash
pip install torch transformers safetensors
python tools/make_reference.py path/to/Qwen2.5-0.5B-Instruct ref.safetensors
./build/test_reference cpu path/to/Qwen2.5-0.5B-Instruct ref.safetensors 1e-3
```

This compares every logit at every position for 8 fixed prompts plus their greedy continuations, both in one pass and through the KV cache. The tolerance is an absolute logit error of 0.001, with both sides in FP32. CI runs the same test on tiny random models. Results are in [`results/2026-12-21-cpu-reference`](results/2026-12-21-cpu-reference).

## GPU runs

GPU tests and benchmarks run on a free Tesla T4, through [`kaggle/run.ipynb`](kaggle/run.ipynb) on Kaggle or [`kaggle/colab.ipynb`](kaggle/colab.ipynb) on Colab. Both run [`kaggle/entry.sh`](kaggle/entry.sh) from `main` and save logs, results, commit and hardware details to `results.zip`. CI has no GPU: it compiles the CUDA code and runs it in emulation, which checks logic but not speed.

## Limitations

- One GPU, and only the Qwen2 architecture.
- Sampling supports temperature and seed. There is no top-p, top-k or stop strings; the server rejects them.
- The tokenizer assumes text is already in Unicode NFC form.

## License

MIT
