# Status

**Milestone 0 (repo, CI, Kaggle loop): waiting for the first Kaggle run.**

## Works
- CPU build and tests.
- Kaggle harness: `results.zip` is produced when steps pass, fail, hang, exceed the time budget or are cancelled (tested without a GPU).

## Compiles, not yet run on a GPU
- `kernels/axpy.cu`, the trivial first kernel, and its test against the CPU version.
- `bench/bench_bandwidth.cu`, the T4 memory bandwidth measurement.

## Waiting on the owner
- First GPU run and `results.zip` back in the chat. Kaggle refused with "Your account is too new to run notebooks", so this run uses the Colab backup, `kaggle/colab.ipynb`. The Kaggle notebook is imported; retry it later.

## Next
1. Check `results.zip`; save the bandwidth result under `results/`; close milestone 0.
2. Milestone 1: safetensors loader, `config.json` parsing, CPU reference engine, logits compared with Hugging Face.

## Notes
- The owner's cloud environment allows huggingface.co and us.aws.cdn.hf.co (the weight file server). If a download is refused, a new CDN host is the likely cause.
- Cloud nvcc is 12.0 and needs g++-12 as host compiler; `scripts/check.sh` handles that.
