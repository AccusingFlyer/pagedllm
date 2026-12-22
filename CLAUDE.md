# pagedllm: rules for Claude

LLM inference engine in C++ and CUDA. Read `STATUS.md` first.

## Working with the owner
- They use only a web browser: no terminal, Git, or CUDA knowledge. Do everything yourself except sign-ins and Kaggle clicks.
- Give steps one click per numbered line: full URL, exact button name, what success looks like, what to do otherwise. Batch them.
- No technical questions: choose, and say so in one line. Never ask for passwords or tokens.
- Zero dollars. Never propose anything that costs money.

## Engineering
- The engine uses no PyTorch, ggml or inference library. Those are for reference outputs and comparisons only.
- The CPU backend is the correctness baseline. Every CUDA kernel gets a unit test against it.
- Target is Tesla T4: `sm_75`, FP16 (no BF16), one GPU. Test for NaN and infinity.
- Read model dimensions from `config.json`. Never commit weights.
- Finish milestones in order. Each ends with passing tests, a push, and an updated `STATUS.md`.

## Commands
- `bash scripts/setup_cloud.sh`: install nvcc in a fresh cloud session.
- `bash scripts/check.sh`: build, CPU tests, CUDA compile check, Kaggle harness test. Run before every push.

## Kaggle loop
- `kaggle/run.ipynb` was imported once and must never need to change. It runs `kaggle/entry.sh` from `main`.
- Edit `kaggle/steps.sh` to choose what the next run does. Cheapest first, normally under 20 minutes in total.
- Never print environment variables there: Kaggle keeps tokens in them.
- GPU code is not "working" until a Kaggle `results.zip` shows it.

## Results
- Never invent, estimate or round up a number. Every published number traces to a file in `results/` with commit, GPU, driver, model, precision, batch size, lengths and run count.
- Warm up, synchronize before reading timers, at least five runs, report median and spread.
- Single-stream decode tokens/s cannot exceed measured bandwidth / bytes read per token. If it does, the benchmark is broken.

## Git
- Small, honest commits, pushed often. Work reaches `main` through a pull request that Claude opens and merges once CI is green.
- Never open upstream pull requests (vLLM, SGLang, FlashInfer) on your own. Find three candidate issues, check for duplicates, and teach the owner one well enough to explain it. They review every changed line, run the tests and submit it.
- Before that, reread the project's current contribution rules. As of December 2026, vLLM bans pure agent pull requests, requires AI-generated code to be disclosed, and requires a `Signed-off-by` line.
