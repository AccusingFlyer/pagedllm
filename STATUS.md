# Status

| # | Milestone | State |
|---|---|---|
| 0 | Repo, CI, GPU loop | Done. First T4 run passed: `results/2026-12-21-t4-bandwidth/` |
| 1 | CPU reference engine | Done. Matches Hugging Face: `results/2026-12-21-cpu-reference/` |
| 2 | CUDA FP16 engine | **Next** |

## Works
- CPU engine (`src/cpu_model.cpp`): safetensors loading, Qwen2 forward pass, KV cache, greedy decoding. Token IDs in and out; no tokenizer yet.
- GPU loop on Colab (`kaggle/colab.ipynb`). `results.zip` comes back even when steps fail.
- Measured T4 read bandwidth: 269.4 GB/s median (official figure: 320). This is the ceiling for decode speed.

## Next
Milestone 2: a CUDA kernel for each function in `include/pagedllm/cpu_ops.h`, each unit tested against the CPU version, then the full model in FP16 with NaN and infinity checks. Then replace `kernels/axpy.cu`, which only exists to test the GPU loop.

## Waiting on the owner
Nothing. The next GPU run comes when the milestone 2 kernels are ready.

## Known problems
- Kaggle refuses to run notebooks for the owner's new account ("Your account is too new"). Colab is the fallback. Retry Kaggle before the long benchmarks.

## Notes
- The owner's cloud environment allows huggingface.co and us.aws.cdn.hf.co (the weight file server). If a download is refused, a new CDN host is the likely cause.
- Cloud nvcc is 12.0 and needs g++-12 as host compiler; `scripts/check.sh` handles that. Colab had nvcc 13.0.
- To repeat the Hugging Face comparison, see "Check against Hugging Face" in the README. Tiny random models under `tests/data/` give CI the same check without a download.
