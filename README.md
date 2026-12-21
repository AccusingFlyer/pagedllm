# pagedllm

[![CI](https://github.com/AccusingFlyer/pagedllm/actions/workflows/ci.yml/badge.svg)](https://github.com/AccusingFlyer/pagedllm/actions/workflows/ci.yml)

An LLM inference engine in C++ and CUDA, written from scratch: hand-written kernels, a paged KV cache, continuous batching and INT4 weights. Target models are Qwen2.5-0.5B and 1.5B Instruct on a single Tesla T4.

**In development.** The CPU reference engine runs Qwen2.5 and matches Hugging Face. The CUDA engine is next, so there are no speed results yet. See [STATUS.md](STATUS.md).

## Build

CPU only (CMake 3.18+ and a C++17 compiler):

```bash
cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
```

With CUDA, add `-DPAGEDLLM_CUDA=ON`. GPU tests skip themselves when there is no GPU.

## Run a model

Download `config.json` and `model.safetensors` for [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) into a folder. There is no tokenizer yet, so prompts and output are token IDs:

```bash
./build/pagedllm path/to/Qwen2.5-0.5B-Instruct 785,6722,315,9625,374 32
```

## Check against Hugging Face

```bash
pip install torch transformers safetensors
python tools/make_reference.py path/to/Qwen2.5-0.5B-Instruct ref.safetensors
./build/test_reference path/to/Qwen2.5-0.5B-Instruct ref.safetensors 1e-3
```

This compares every logit at every position for 8 fixed prompts plus their greedy continuations, both in one pass and through the KV cache. The tolerance is an absolute logit error of 0.001, with both sides in FP32. CI runs the same test on tiny random models. Results are in [`results/2026-12-21-cpu-reference`](results/2026-12-21-cpu-reference).

## GPU runs

GPU tests and benchmarks run on Kaggle's free T4 through [`kaggle/run.ipynb`](kaggle/run.ipynb), which runs [`kaggle/entry.sh`](kaggle/entry.sh) from `main` and saves logs, results, commit and hardware details to `results.zip`. CI has no GPU, so it only checks that the CUDA code compiles.

## License

MIT
