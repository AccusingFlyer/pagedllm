First run of the CUDA engine on a real GPU: Tesla T4 on Google Colab, commit and driver in `manifest.json`.

- Every test passed, including all kernels against the CPU version (`test_gpu.txt`) and real 0.5B weights against Hugging Face (`reference_*.txt`).
- `engine_*` files: 64 prompt and 64 output tokens, 3 runs. `tc` = tensor cores for steps with 8 or more rows, `grouped` = grouped attention. These are exploratory, not the final benchmark.
- `engine_1.5b_int4` (no tensor cores) hit its 300 second limit and has no numbers. Quantizing at load took most of it.
