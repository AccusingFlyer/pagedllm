The final comparison: pagedllm, vLLM and llama.cpp, one after the other on the same Tesla T4 on Google Colab. Commit, driver and times are in `manifest.json`.

- `http_*.json`: `bench/bench_http.py` against each server. Qwen2.5-1.5B-Instruct, 128 random prompt tokens, exactly 128 output tokens, greedy, one warm-up and 5 timed runs per level, 1 to 64 requests in flight.
- Server commands are in `kaggle/compare_common.sh`. vLLM 0.35.0 with default settings except FP16, a 256-token limit and no prefix cache. llama.cpp 1.0.0 as bundled with llama-cpp-python 0.3.38, all layers on the GPU, 64 slots, no prompt cache.
- INT4 formats differ. pagedllm: 5 bits per weight, all matrices, calibrated. llama.cpp: Q4_0 from the official Qwen GGUF. vLLM was measured in FP16 only.
- GPU memory is as reported by `nvidia-smi`. vLLM reserves a fixed share of the card (85% was allowed), so its figure is a setting and not a need.
- `llama_repeat/`: the same llama.cpp benchmark run again about 20 minutes later on the same GPU. All medians were within 10% of the first.
- `engine_*.json` and `kernels.json`: the engine without HTTP, and single kernels, for comparison with the earlier runs.
