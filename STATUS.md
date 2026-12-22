# Status

| # | Milestone | State |
|---|---|---|
| 0 | Repo, CI, GPU loop | Done. First T4 run passed: `results/2026-12-21-t4-bandwidth/` |
| 1 | CPU reference engine | Done. Matches Hugging Face: `results/2026-12-21-cpu-reference/` |
| 2 | CUDA FP16 engine | Written, passes in emulation. **Needs a GPU run** |
| 3 | Paged KV cache, continuous batching | Written, passes in emulation. **Needs a GPU run** |
| 4 | INT4 kernels | Written, passes in emulation. **Needs a GPU run** for memory, speed and perplexity |
| 5 | Profile and optimize | Tools and a tensor core matmul are written. Needs GPU timings to find the real bottleneck |

| 6 | Comparison with vLLM and llama.cpp | Scripts written: `bench/bench_http.py`, `kaggle/steps_compare.sh`. Not run |
| 7 | README, study guide, resume bullets | Drafted. Numbers, section 5 of the guide and the resume bullets wait for GPU results |

"Emulation" means the real kernel source compiled for the CPU by `tests/emu`. It checks logic and memory access. It says nothing about speed, and cannot prove the code works on a GPU.

## Works
- CPU engine (`src/cpu_model.cpp`), matching Hugging Face on 0.5B and 1.5B.
- Scheduler and block manager: 3,000 randomized runs with preemption, prefix sharing and cancellation, no leaked blocks.
- Tokenizer: identical to Hugging Face on 20,005 random Unicode texts.
- INT4 with calibration. A CPU experiment on 0.5B put the perplexity increase at 7.5%, down from 16.4% for the first format.
- FP16 kernels on real 0.5B weights in emulation: logits within 0.03 of Hugging Face, same greedy tokens, on two short prompts.
- HTTP server, on the emulator with a tiny model.
- GPU loop on Colab (`kaggle/colab.ipynb`).
- Measured T4 read bandwidth: 269.4 GB/s median. This is the ceiling for decode speed.

## Next
1. Read `results.zip` from the next run: `test_gpu`, the two `reference_*` steps, `kernels.json`, `engine_*.json`, `ppl_*.json`.
2. Tighten the 0.5 logit tolerance in `kaggle/steps.sh` to what was measured.
3. Pick `tensor_core_rows` and grouped or plain attention from `kernels.json`, update `TUNED` in `kaggle/steps_common.sh`, and find the milestone 5 bottleneck in the `kernel_ms` profiles.
4. For milestone 6, point `kaggle/steps.sh` at `steps_compare.sh` for one run of up to three hours.

## Waiting on the owner
- One Colab run (same link as before, **Runtime > Run all**), then `results.zip`.

## Known problems
- Kaggle refuses to run notebooks for the owner's new account ("Your account is too new"). Colab is the fallback. Retry Kaggle before the long benchmarks.

## Notes
- The owner's cloud environment allows huggingface.co and us.aws.cdn.hf.co (the weight file server). If a download is refused, a new CDN host is the likely cause.
- Cloud nvcc is 12.0 and needs g++-12 as host compiler; `scripts/check.sh` handles that. Colab had nvcc 13.0.
- To repeat the Hugging Face comparison, see "Check against Hugging Face" in the README. Tiny random models under `tests/data/` give CI the same check without a download.
