Third engine run: INT4 weights unpacked in FP16 pairs, and x staged in shared memory for steps of up to 32 rows. Same T4 type as the earlier runs.

- Staging x made steps of up to 32 rows slower (`kernels.json`, `*_tensor_core_0` and `_1`), so FP16 throughput at 32 users fell from 625 to 477 tokens per second. It was removed again afterwards.
- The new unpacking made INT4 faster for shapes that did not change otherwise, for example shape 2 at 64 rows: 479 to 392 us.
- `http_pagedllm_*.json` is the first complete HTTP benchmark of our server.
- vLLM did not start. It read our calibration file in the model folder, `importance.safetensors`, as model weights (`vllm_error.txt`).
