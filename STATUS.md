# Status

| # | Milestone | State |
|---|---|---|
| 0 | Repo, CI, GPU loop | Done. First T4 run passed: `results/2026-12-21-t4-bandwidth/` |
| 1 | CPU reference engine | Done. Matches Hugging Face: `results/2026-12-21-cpu-reference/` |
| 2 | CUDA FP16 engine | Done. Kernels match the CPU; real 0.5B weights match Hugging Face on 8 of 8 prompts, logits within 0.18 |
| 3 | Paged KV cache, continuous batching | Done. Batched output identical to single requests on the T4, no leaked blocks |
| 4 | INT4 kernels | Done. Memory, speed and perplexity measured |
| 5 | Profile and optimize | Three measured rounds, see section 5 of the study guide. FP16 at 32 users: 125, 533, 625, then 477 after a change that has been reverted. The engine now picks its own kernels at startup; that needs a GPU run |
| 6 | Comparison with vLLM and llama.cpp | Our server ran end to end. vLLM installs but did not start, because our calibration file looked like model weights. Fixed. **The next run is the full comparison** |
| 7 | README, study guide, resume bullets | Drafted. Final numbers wait for milestone 6 |

Results are in `results/2026-12-22-t4-first-engine-run/`, `results/2026-12-22-t4-staged-weights/` and `results/2026-12-22-t4-third-engine-run/`. Perplexity on WikiText-2 (65,472 tokens): 1.5B FP16 10.84, INT4 calibrated 11.24, INT4-all calibrated 11.35. Weights: 3.09, 1.29 and 0.97 GB.

`tests/emu` runs the real kernel source on the CPU. It checks logic and memory access, not speed. So far everything that passed there also passed on the T4.

## Works
- CPU engine (`src/cpu_model.cpp`), matching Hugging Face on 0.5B and 1.5B.
- Scheduler and block manager: 3,000 randomized runs with preemption, prefix sharing and cancellation, no leaked blocks.
- Tokenizer: identical to Hugging Face on 20,005 random Unicode texts.
- INT4 with calibration. A CPU experiment on 0.5B put the perplexity increase at 7.5%, down from 16.4% for the first format.
- HTTP server, on the emulator with a tiny model.
- GPU loop on Colab (`kaggle/colab.ipynb`).
- Measured T4 read bandwidth: 269.4 GB/s median. This is the ceiling for decode speed.

## Next
1. Read `results.zip` (tests, engine, pagedllm and vLLM over HTTP) and `results_llama.zip` from the next run.
2. If all three servers have results: draw the charts with `tools/plot_results.py`, fill in the README and resume bullets, finish section 5 of the study guide.
3. If vLLM fails again, its log is in `logs/server_vllm_fp16.log`.

## Waiting on the owner
- One Colab run of about two hours (same link, **Runtime > Run all**), then both zip files.

## Known problems
- Kaggle refuses to run notebooks for the owner's new account ("Your account is too new"). Colab is the fallback. Retry Kaggle before the long benchmarks.

## Notes
- The owner's cloud environment allows huggingface.co and us.aws.cdn.hf.co (the weight file server). If a download is refused, a new CDN host is the likely cause.
- Cloud nvcc is 12.0 and needs g++-12 as host compiler; `scripts/check.sh` handles that. Colab had nvcc 13.0.
- To repeat the Hugging Face comparison, see "Check against Hugging Face" in the README. Tiny random models under `tests/data/` give CI the same check without a download.
