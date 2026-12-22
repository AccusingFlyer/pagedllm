# Status

| # | Milestone | State |
|---|---|---|
| 0 | Repo, CI, GPU loop | Done. First T4 run passed: `results/2026-12-21-t4-bandwidth/` |
| 1 | CPU reference engine | Done. Matches Hugging Face: `results/2026-12-21-cpu-reference/` |
| 2 | CUDA FP16 engine | Written, passes in emulation. **Needs a GPU run** |
| 3 | Paged KV cache, continuous batching | Written, passes in emulation. **Needs a GPU run** |
| 4 | INT4 kernels | Written, passes in emulation. **Needs a GPU run** for memory, speed and perplexity |
| 5 | Profile and optimize | Tools and a tensor core matmul are written. Needs GPU timings to find the real bottleneck |

"Emulation" means the real kernel source compiled for the CPU by `tests/emu`. It checks logic and memory access. It says nothing about speed, and cannot prove the code works on a GPU.

## Works
- CPU engine (`src/cpu_model.cpp`), matching Hugging Face on 0.5B and 1.5B.
- Scheduler and block manager: 3,000 randomized runs with preemption, prefix sharing and cancellation, no leaked blocks.
- GPU loop on Colab (`kaggle/colab.ipynb`).
- Measured T4 read bandwidth: 269.4 GB/s median. This is the ceiling for decode speed.

## Next
1. Read `results.zip` from the next run: `test_gpu`, the two `reference_*` steps, `kernels.json`, `engine_*.json`, `ppl_*.json`.
2. Tighten the 0.5 logit tolerance in `kaggle/steps.sh` to what was measured.
3. Pick `tensor_core_rows` from `kernels.json`, and the milestone 5 bottleneck from the `kernel_ms` profiles.

## Waiting on the owner
- One Colab run (same link as before, **Runtime > Run all**), then `results.zip`.

## Known problems
- Kaggle refuses to run notebooks for the owner's new account ("Your account is too new"). Colab is the fallback. Retry Kaggle before the long benchmarks.

## Notes
- The owner's cloud environment allows huggingface.co and us.aws.cdn.hf.co (the weight file server). If a download is refused, a new CDN host is the likely cause.
- Cloud nvcc is 12.0 and needs g++-12 as host compiler; `scripts/check.sh` handles that. Colab had nvcc 13.0.
- To repeat the Hugging Face comparison, see "Check against Hugging Face" in the README. Tiny random models under `tests/data/` give CI the same check without a download.
