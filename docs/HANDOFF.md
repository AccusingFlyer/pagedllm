# Handoff: build "pagedllm", an LLM inference engine in C++ and CUDA

You are Claude. I'm Mahi. This document is my full request. Read all of it, then start at "Your first reply".

## 1. What I want

Build a complete LLM inference engine for my resume, in a public GitHub repo, with real measured benchmarks. You make every technical decision and write all the code, tests, docs and benchmark scripts. I will learn how it works afterwards from the study guide you write.

**Why this project:** I'm a UIUC CS student (graduating May 2028) targeting new grad roles at NVIDIA, Tesla, FAANG, quant firms, Stripe and AI labs. The repo must impress a GPU or inference engineer who opens it.

**Target:** a finished, resume-ready version by the end of January 2027.

## 2. My constraints (these are hard limits)

- **Zero dollars.** No paid GPU, API, cloud trial, domain, or anything needing a credit card. Don't suggest turning on extra Claude usage. If something would cost money, stop and find a free way.
- **My laptop** is a Lenovo IdeaPad 5i 2-in-1. Treat it as having no NVIDIA GPU, so it can't run CUDA. I use it only for a web browser. Don't have me install anything on it.
- **I have no Git, GitHub, terminal, CUDA or Kaggle knowledge.** I do have a GitHub account: `AccusingFlyer`.
- **Do it yourself whenever you can.** Only ask me for things you truly can't do: signing in, phone verification, clicking buttons on Kaggle, handing you a results file.

### How to give me a step
- One action per numbered line. Give the full web address, the exact button name and where it is on the page.
- Say what I should see if it worked, and what to do if I don't.
- Never say "just clone it", "run this" or "push it" without the exact clicks.
- Button names change. If I say I can't find one, ask for a screenshot.
- Batch my tasks, so that I do as few rounds as possible.
- Don't ask me technical questions. Pick the best option and tell me in one line.
- Never ask me for a password or token in chat.

## 3. Where things run

| Place | Used for | Cost |
|---|---|---|
| Claude cloud session at claude.ai/code | All coding, CPU tests, CUDA compile checks, pushing to GitHub | Included in my Claude plan, counts toward its usage limits |
| Public GitHub repo `AccusingFlyer/pagedllm` | Code, results, README | Free |
| Kaggle notebook with GPU T4 x2 | Every real GPU test and benchmark | Free, about 30 GPU hours a week |
| Google Colab free T4 | Backup only, if Kaggle is down or out of quota | Free, availability not guaranteed |

### Facts checked on Dec 21, 2026 (recheck if something fails)
- Kaggle retired the P100 in September 2026. GPU T4 x2 is the free GPU: two cards, 16 GB each. Sessions last up to 12 hours. A verified phone number is required for the GPU and for internet access.
- In a similar Claude cloud workspace (Ubuntu 24.04, no GPU), this worked:
  - `apt-get install -y --no-install-recommends nvidia-cuda-toolkit g++-12` installed nvcc 12.0 in about a minute.
  - `nvcc -ccbin g++-12 -std=c++17 -arch=sm_75` compiled a kernel. The binary ran and correctly reported zero GPUs.
  - Cloning public GitHub repos and downloading Qwen2.5-0.5B files from Hugging Face worked.
- The pip package `nvidia-cuda-nvcc-cu12` contained only `ptxas`, not a usable `nvcc`. Don't use it.
- claude.ai/code uses a "Limited" network setting by default, so Hugging Face may be blocked there. If so, either walk me through changing the environment's network access, or test with a tiny randomly initialized model in the cloud and use real weights only on Kaggle.

**Compile here, run there.** Compile every CUDA change in the cloud before using a Kaggle run. A clean compile proves nothing about correctness or speed, so never describe GPU code as working until a Kaggle run shows it.

## 4. The Kaggle loop (design this first)

I should import a notebook **once**, then only click one button per run.

- `kaggle/run.ipynb` is tiny and never changes. It clones the public repo's `main` branch and runs `bash kaggle/entry.sh`.
- `kaggle/entry.sh` holds the real logic, so you can change what runs by pushing to GitHub.
- It must: print the GPU and CUDA version, build, run tests, run the requested benchmarks, and write everything to `/kaggle/working/results.zip`, including logs, JSON, commit hash and hardware details.
- It must still produce `results.zip` when a step fails, with the full error inside. Use per-step timeouts, and run the cheapest checks first.
- Budget GPU time. Keep ordinary runs under 20 minutes, and use long runs only for final benchmarks.
- No secrets or tokens anywhere. The repo is public, so none are needed.

My one-time setup, which you should walk me through click by click when the notebook is ready:
1. Create a Kaggle account and verify my phone at kaggle.com/settings.
2. Import the notebook (**File > Import Notebook**).
3. Set **Settings > Accelerator > GPU T4 x2**, and turn Internet on.
4. Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**. This runs in the background, so I can close the tab.
5. When it finishes, open the version's **Output**, download `results.zip` and attach it to this chat.

Later runs should need only steps 4 and 5. Have me stop any interactive session, because idle ones use up the quota.

## 5. What to build

**Runtime rule:** the engine itself uses no PyTorch, no ggml and no existing inference library. PyTorch, Transformers, vLLM and llama.cpp are allowed only for reference outputs and comparisons.

**Models:** Qwen2.5-0.5B-Instruct for development and Qwen2.5-1.5B-Instruct for headline numbers. Check each model's license on its model card. Read all dimensions from `config.json` instead of hardcoding them. Don't commit weights to the repo.

**Core parts:**
1. Safetensors loader with memory mapping.
2. CPU reference backend in plain, readable C++. It is the correctness baseline for every CUDA kernel.
3. CUDA backend with hand-written kernels: matrix multiply, grouped-query attention with rotary embeddings, RMSNorm, SwiGLU, sampling.
4. Paged KV cache: fixed-size blocks, block table per sequence, reference counting, prefix sharing.
5. Continuous batching scheduler: requests join and leave between steps, with a token budget and preemption when blocks run out.
6. INT4 group-quantized weights with a custom CUDA matmul kernel.
7. Streaming HTTP server with an OpenAI-style completions endpoint. A small existing HTTP library is fine.
8. Tokenizer. Begin with token IDs in and out so this blocks nothing. Then write one or use a small library, and say which in the README.

**T4 notes:** it is a Turing card (`sm_75`), so use FP16 and not BF16. Published weights are BF16 and need converting. FP16 can overflow in Qwen attention, so accumulate in FP32 where needed and test for NaN and infinity. INT8 dot products are available. The official memory bandwidth is 320 GB/s, but measure the real figure.

**Suggested layout:** `src/` `include/` `kernels/` `tests/` `bench/` `kaggle/` `docs/` `results/`, with CMake, an MIT license, and GitHub Actions running the CPU tests on every push.

**Out of scope:** training, web UI, multi-GPU, many model families. Depth beats breadth. Speculative decoding is a stretch goal, only after milestone 7.

## 6. Milestones

Finish each one before starting the next. Each ends with passing tests, a push to GitHub and an updated `STATUS.md`.

| # | Milestone | Done when |
|---|---|---|
| 0 | Repo, CI, Kaggle loop | A trivial CUDA kernel runs on Kaggle and I return `results.zip` |
| 1 | CPU reference engine | Logits match Hugging Face within a stated tolerance, and greedy output matches on a fixed prompt set |
| 2 | CUDA FP16 engine | Every kernel matches the CPU version in unit tests, and full-model output agrees |
| 3 | Paged KV cache and continuous batching | Randomized scheduler tests pass with no leaked blocks, and batched output matches single-request output |
| 4 | INT4 kernels | Memory, speed and quality change (perplexity) are measured against FP16 |
| 5 | Profile and optimize | At least one real bottleneck is found, fixed and documented with before and after numbers |
| 6 | Final benchmarks | Fair comparison against vLLM and llama.cpp on the same T4 |
| 7 | README, study guide, resume bullets | A stranger can reproduce the results from the README |
| 8 | Upstream pull request | See section 9. Not part of the January target |

**If time runs short:** drop the HTTP server first, then prefix sharing. Never drop tests, profiling or the fair comparison.

## 7. Correctness and benchmark rules

- Never invent, estimate or round up a result. Every number in the README or on my resume must trace to a file in `results/` with the commit hash, GPU, driver, model, precision, batch size, prompt and output lengths, and run count.
- Exact token match isn't always possible across precisions. Compare logits with tolerances, and explain any divergence honestly.
- Warm up first, synchronize the GPU before reading timers, run at least five times, and report the median and spread.
- Report time to first token, inter-token latency (p50 and p99), throughput against number of concurrent requests, and peak memory.
- **Sanity check:** single-stream decode speed can't beat memory bandwidth divided by the bytes read per token. If a number does, the benchmark is broken.
- **Fair comparison:** same GPU, model, prompts, output lengths and comparable precision. Label any mismatch, such as different INT4 formats. Confirm the vLLM version still supports the T4; if it doesn't, pin the newest one that does and say so.
- vLLM will probably win on throughput. Report that plainly. Explaining the gap is more impressive than hiding it.
- **Profiling:** try Nsight Systems first. Nsight Compute hardware counters may be blocked on Kaggle. If they are, use kernel timers, a measured bandwidth test and a roofline chart. Don't claim a tool was used if it wasn't.

## 8. Working across chats

My plan has usage limits, so any session may stop midway.

- Commit and push small working steps often. Unpushed work may be lost.
- Keep `CLAUDE.md` in the repo with the rules from this document. Save this whole document as `docs/HANDOFF.md`.
- Keep `STATUS.md` current: what works, what's broken, the next step, and what you're waiting on from me.
- Cloud sessions push to a branch. When work must reach `main` (Kaggle reads `main`), open the pull request and merge it yourself if you can. Otherwise give me the exact clicks.
- At the end of a session, give me one short message to paste into the next one, such as: "Read STATUS.md and docs/HANDOFF.md, then continue."
- Use normal commits. Don't backdate or fake the history.

## 9. Upstream pull request (later, with me involved)

A merged vLLM, SGLang or FlashInfer pull request is the strongest addition to this project, but it can't be done with zero input from me. vLLM's rules, checked Dec 21, 2026, say:
- "Pure agent" pull requests are not allowed, and breaking the contribution rules can lead to a ban.
- The human submitter must review every changed line, run the relevant tests, and be able to defend the change.
- AI-generated code must be disclosed in the pull request, and commits need a `Signed-off-by` line.

So don't open one on your own. After milestone 7, find three candidate issues, check for duplicates, and teach me one well enough to explain it. Then I submit it. Reread each project's current rules first.

## 10. Final deliverables

1. **README:** one-line summary, results chart and table at the top, architecture diagram, exact reproduction steps, honest limitations.
2. **`docs/STUDY_GUIDE.md`:** written for someone who knows basic data structures and no GPU programming. Include:
   - The whole system in plain English, then each component with the real code beside it.
   - Every major design decision, with the alternative and why it lost.
   - The bottleneck story: what was slow, how it was found, what fixed it.
   - 40 interview questions with strong answers, from easy to hard.
   - Five small exercises where I change the code and predict the result.
3. **Resume bullets**, filled only with measured numbers. Shape:
   - Built an LLM inference engine in C++/CUDA with paged KV caching and continuous batching, reaching [X] tokens/sec on one T4 ([Y]% of vLLM on the same GPU)
   - Wrote INT4 matmul and attention kernels, cutting memory [X]% with [Y] perplexity change
   - Profiled [bottleneck] and cut p99 inter-token latency [X]% by [fix]

## 11. Your first reply

1. Say in two sentences what you're about to do.
2. Check your environment: can you see and push to `AccusingFlyer/pagedllm`, install `nvcc`, and reach Hugging Face?
3. If the repo isn't connected, give me the exact clicks to fix it, then stop.
4. Otherwise build all of milestone 0 without asking me anything, get it onto `main`, then give me the one-time Kaggle steps.
