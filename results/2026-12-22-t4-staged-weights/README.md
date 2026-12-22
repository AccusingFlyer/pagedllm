Second engine run, after staging weights in shared memory for the tensor cores and merging small kernels. Same T4 type and settings as `2026-12-22-t4-first-engine-run`. `fp16_rows128` limits a step to 128 rows; the others use 512.

- FP16 got faster and INT4 got slower. The study guide, section 5, explains why.
- `kernels.json` times six ways of dividing the work, `*_tensor_core_0` to `_5`, as defined in `kernels/tensor_core.cu` at this commit.
- The HTTP benchmark failed: the server sent bytes that are not valid UTF-8. vLLM could not be installed because Colab's Python has no `ensurepip`.
