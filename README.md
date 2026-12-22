# pagedllm

[![CI](https://github.com/AccusingFlyer/pagedllm/actions/workflows/ci.yml/badge.svg)](https://github.com/AccusingFlyer/pagedllm/actions/workflows/ci.yml)

An LLM inference engine in C++ and CUDA, written from scratch: hand-written kernels, a paged KV cache, continuous batching and INT4 weights. No PyTorch, no ggml. On one free Tesla T4 it serves Qwen2.5-1.5B at **763 tokens per second to 64 users in FP16: 55% of vLLM and 21% faster than llama.cpp**.

![Throughput of pagedllm, vLLM and llama.cpp against the number of concurrent requests](docs/img/throughput.png)

| Output tokens per second | 1 user | 8 users | 32 users | 64 users | GPU memory |
|---|---|---|---|---|---|
| **pagedllm**, FP16 | 66.4 | 275 | 636 | 763 | 3.8 GiB |
| vLLM 0.35.0, FP16 | 60.8 | 432 | 960 | 1378 | 12.3 GiB* |
| llama.cpp, FP16 | 63.0 | 339 | 487 | 629 | 4.0 GiB |
| **pagedllm**, INT4 | 89.5 | 295 | 684 | 791 | 1.8 GiB |
| llama.cpp, Q4_0 | 131.0 | 364 | 597 | 650 | 1.9 GiB |

*vLLM reserves a share of the card up front, so its memory figure is a setting and not a need.

| Latency in ms | First token, 1 user | First token, 64 users | Between tokens p50, 64 users | Between tokens p99, 64 users |
|---|---|---|---|---|
| **pagedllm**, FP16 | 76 | 1019 | 54 | 106 |
| vLLM 0.35.0, FP16 | 39 | 956 | 34 | 348 |
| llama.cpp, FP16 | 34 | 561 | 80 | 521 |
| **pagedllm**, INT4 | 73 | 1009 | 51 | 104 |
| llama.cpp, Q4_0 | 37 | 562 | 76 | 493 |

**What this shows**

- **vLLM is clearly faster under load**, by 1.5 to 1.8 times from 8 users up. Matmuls take about 90% of this engine's GPU time, so most of the gap is likely there: at 512 rows the best kernel here reaches 8.9 TFLOP/s, and the T4 is rated at 65 for FP16.
- **For one user in FP16, all three are close**, because reading the weights from memory is the limit. Without HTTP, pagedllm decodes at 84% of that limit.
- **Against llama.cpp it depends on the load.** llama.cpp wins at 8 users, and at 1 user with 4-bit weights (131 against 90 tokens per second). pagedllm wins at 32 and 64 users in both formats.
- **With 64 users its output is the steadiest**: 99% of gaps between tokens are under 107 ms in FP16, against 348 for vLLM. Prompts are processed in small pieces so that they do not hold up running requests. At 8 and 32 users vLLM is steadier.

All servers ran one after the other on the same GPU with the same client: 128 random prompt tokens, exactly 128 output tokens, greedy, median of 5 runs after a warm-up. The 4-bit formats differ (5 bits per weight with calibration here, Q4_0 for llama.cpp), and vLLM was measured in FP16 only. Raw data, versions and settings: [`results/2026-12-22-final-comparison`](results/2026-12-22-final-comparison).

### INT4 quality

| | Weights, 1.5B | Perplexity, 1.5B | Weights, 0.5B | Perplexity, 0.5B |
|---|---|---|---|---|
| FP16 | 3.09 GB | 10.84 | 0.99 GB | 16.31 |
| INT4, layers only | 1.29 GB | 11.24 (+3.7%) | 0.50 GB | 17.48 (+7.2%) |
| INT4, everything | 0.97 GB | 11.35 (+4.7%) | 0.31 GB | 17.64 (+8.2%) |

Perplexity on 65,472 tokens of WikiText-2, lower is better. INT4 is calibrated on separate training text. [Raw data](results/2026-12-22-t4-first-engine-run).

### Finding the bottleneck

![Speed of the FP16 matmul against the number of rows, for three kernel versions](docs/img/matmul.png)

At 32 users the first version managed 125 tokens per second without HTTP. The final one reaches 740. Profiling showed the matmul running out of arithmetic, then tensor cores starved by scattered memory reads. The [study guide](docs/STUDY_GUIDE.md#5-the-bottleneck-story) tells the whole story, including two changes that made things worse.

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
- **Self-tuning**: at startup it times every matmul kernel on each matrix size and row count, and uses the fastest.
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

GPU tests and benchmarks run on a free Tesla T4, through [`kaggle/run.ipynb`](kaggle/run.ipynb) on Kaggle or [`kaggle/colab.ipynb`](kaggle/colab.ipynb) on Colab. Both run [`kaggle/entry.sh`](kaggle/entry.sh) from `main` and save logs, results, commit and hardware details to zip files. [`kaggle/steps.sh`](kaggle/steps.sh) currently repeats the comparison above, which takes about two and a half hours, mostly compiling llama.cpp. CI has no GPU: it compiles the CUDA code and runs it in emulation, which checks logic but not speed.

## Limitations

- One GPU, and only the Qwen2 architecture. Tested on a Tesla T4 only.
- With self-tuning on, output can differ slightly with the number of users, because kernels round differently. `--tensor-core-rows 0` gives identical output at much lower speed.
- INT4 weights are quantized at load, which takes about 85 seconds for the 1.5B model on Colab's two CPU cores.
- Sampling supports temperature and seed. There is no top-p, top-k or stop strings; the server rejects them.
- The tokenizer assumes text is already in Unicode NFC form.

## License

MIT
