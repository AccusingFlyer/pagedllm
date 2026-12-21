# pagedllm

[![CI](https://github.com/AccusingFlyer/pagedllm/actions/workflows/ci.yml/badge.svg)](https://github.com/AccusingFlyer/pagedllm/actions/workflows/ci.yml)

An LLM inference engine in C++ and CUDA, written from scratch: hand-written kernels, a paged KV cache, continuous batching and INT4 weights. Target models are Qwen2.5-0.5B and 1.5B Instruct on a single Tesla T4.

**Early development.** Today the repo holds the build, tests and GPU test loop. There is no model support and there are no benchmark results yet. See [STATUS.md](STATUS.md).

## Build

CPU only (CMake 3.18+ and a C++17 compiler):

```bash
cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
```

With CUDA, add `-DPAGEDLLM_CUDA=ON`. GPU tests skip themselves when there is no GPU.

## GPU runs

GPU tests and benchmarks run on Kaggle's free T4 through [`kaggle/run.ipynb`](kaggle/run.ipynb), which runs [`kaggle/entry.sh`](kaggle/entry.sh) from `main` and saves logs, results, commit and hardware details to `results.zip`. CI has no GPU, so it only checks that the CUDA code compiles.

## License

MIT
