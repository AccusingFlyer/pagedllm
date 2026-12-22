# Study guide

This explains how pagedllm works, for someone who knows arrays, maps and queues but has never programmed a GPU. Read it with the code open. Every section names the file it describes.

Contents: [1. The big picture](#1-the-big-picture) · [2. GPU basics](#2-gpu-basics-in-ten-minutes) · [3. Components](#3-components) · [4. Design decisions](#4-design-decisions) · [5. The bottleneck story](#5-the-bottleneck-story) · [6. Interview questions](#6-interview-questions) · [7. Exercises](#7-exercises)

---

## 1. The big picture

A language model is a function. It takes a list of tokens (numbers standing for pieces of words) and gives a score, called a **logit**, for every token in its vocabulary. The next token is picked from those scores, added to the list, and the function runs again. That is all generation is.

An **inference engine** runs that loop fast, for many users at once. Three facts shape everything in this project:

1. **Most of the time goes into matrix multiplication.** So the matmul kernels get the most care.
2. **Without a cache, each new token would redo all earlier work.** The KV cache stores that work. It is large, so managing its memory matters.
3. **A GPU is wasted on one user.** Producing a token for 32 users costs far less than 32 times the cost for one, because they share the weights read from memory. So the scheduler tries to keep many requests running together.

One step through the system:

```mermaid
flowchart LR
  A[HTTP server<br/>src/server.cpp] --> B[Tokenizer<br/>src/tokenizer.cpp]
  B --> C[Service thread<br/>src/service.cpp]
  C --> D[Scheduler<br/>src/scheduler.cpp]
  D <--> E[Block manager<br/>src/block_manager.cpp]
  D -->|StepInput| F[CudaModel<br/>src/cuda_model.cu]
  F --> G[Kernels<br/>kernels/*.cu]
  F -->|next tokens| D
```

The scheduler decides which tokens to process. The model processes them and returns new tokens. The interface between the two is one small struct, `StepInput` in `include/pagedllm/step.h`. The scheduler knows nothing about GPUs, and the model knows nothing about requests. That is why each can be tested alone.

---

## 2. GPU basics in ten minutes

A CPU has a few fast cores. A Tesla T4 has 2,560 slow ones. It wins when the same operation applies to lots of data.

**Kernel.** A function that runs on the GPU. You launch it with a number of threads, and every thread runs the same code on different data. Here is a complete one from `kernels/elementwise.cu`:

```cpp
__global__ void axpy_kernel(float a, const float* x, float* y, std::size_t n) {
  const std::size_t i = element_index();   // this thread's own index
  if (i < n) y[i] = a * x[i] + y[i];
}
```

There is no loop. If `n` is a million, a million threads each do one element.

**Blocks and warps.** Threads are grouped into **blocks** (here usually 128 or 256 threads). Threads in one block can share a small fast memory and wait for each other. Inside a block, every 32 threads form a **warp**. A warp executes one instruction for all 32 threads at the same moment. Each thread in a warp is called a **lane**.

**Memory.** This is where speed is won or lost.

| Memory | Size | Speed | Who sees it |
|---|---|---|---|
| Registers | about 256 KB per SM | instant | one thread |
| Shared memory | up to 64 KB per SM | very fast | one block |
| Global memory (GDDR6) | 16 GB | 269 GB/s measured on our T4 | everyone |

(An SM, streaming multiprocessor, is one of the T4's 40 processing units.)

**Memory-bound or compute-bound.** A kernel is limited by one of two things: how fast it can read data, or how fast it can calculate. Making the maths faster does nothing for a kernel that is waiting for memory. Always ask which one you have.

**Coalescing.** Memory is fetched in chunks, not single values. When the 32 lanes of a warp read neighbouring addresses, one fetch serves all of them. When they read scattered addresses, each fetch is mostly wasted.

**Barrier.** `__syncthreads()` makes every thread in a block wait until all have arrived. You need it whenever one thread reads what another wrote to shared memory.

**FP32, FP16, INT4.** Ways to store a number, in 32, 16 or 4 bits. Fewer bits mean less memory to read, and less precision.

---

## 3. Components

### 3.1 Reading the model: `src/safetensors.cpp`, `src/config.cpp`, `src/json.cpp`

A `.safetensors` file is 8 bytes giving the header length, a JSON header listing each tensor's type, shape and position, then the raw numbers.

The file is **memory-mapped**: `mmap` makes it look like an array, and the operating system loads pages from disk only when they are touched. There is no need to read a 3 GB file into a buffer first.

The header comes from a downloaded file, so it is not trusted. Offsets, sizes and overflow are all checked before use:

```cpp
if (begin < 0 || end < begin || static_cast<std::size_t>(end) > data_size)
  fail(name + " is outside the file");
if (static_cast<std::size_t>(end - begin) != bytes) fail(name + " size does not match its shape");
```

Qwen's weights are published in BF16, a 16-bit format the T4 cannot compute with. They are converted to FP16 when loading. BF16 has a bigger range and fewer digits; FP16 is the reverse. More than 99.97% of the weights in both models convert exactly, and the loader throws an error if one is too large.

### 3.2 The model itself: `src/cpu_model.cpp`

Read this file first. It is the whole of Qwen2 in about 60 lines of plain C++. Each token becomes a vector `x` of 896 numbers (1,536 for the 1.5B model). Then each layer does two things:

```
x = x + attention(normalize(x))      tokens look at earlier tokens
x = x + feed_forward(normalize(x))   each token is processed alone
```

After the last layer, `x` is multiplied by the vocabulary matrix to get the logits.

The pieces, all in `src/cpu_ops.cpp`:

- **RMSNorm** divides a vector by its root mean square, so numbers stay a sensible size.
- **SwiGLU** is the feed-forward part: `down(silu(gate(x)) * up(x))`. Most of the weights are here.
- **Rotary embeddings (RoPE)** tell the model where each token is. Pairs of numbers in the query and key are rotated by an angle that depends on the position. When a query meets a key, only the *difference* of their angles matters, so the model sees relative distance.
- **Attention** is how tokens exchange information. Each token produces a **query** (what am I looking for?), a **key** (what do I have?) and a **value** (what do I say?). A token compares its query with the keys of all earlier tokens, turns the scores into percentages with softmax, and takes that weighted average of the values.
- **Grouped-query attention** lets several query heads share one key/value head. The 0.5B model has 14 query heads and 2 key/value heads, so its cache is 7 times smaller than it would otherwise be.

This backend is slow on purpose. It is the **correctness baseline**: it was checked against Hugging Face, and every GPU kernel is checked against it.

### 3.3 The KV cache

Keys and values of old tokens never change. So they are computed once and kept. With the cache, producing a token means processing *one* token instead of the whole text again.

The cost is memory. Per token it takes

```
layers × 2 (key and value) × kv_heads × head_dim × 2 bytes
```

For the 1.5B model that is 28 × 2 × 2 × 128 × 2 = 28,672 bytes, or 28 KB per token.

### 3.4 Paging: `src/block_manager.cpp`

The simple way to store the cache is one large array per request, big enough for the longest possible answer. Most answers are short, so most of that memory is reserved and never used. Fewer requests fit.

pagedllm does what operating systems do with memory. The cache is a pool of **blocks** of 16 positions each. A request gets blocks as it grows, and they can be anywhere in the pool. A **block table** records which ones:

```
position p of a sequence  →  block_table[p / 16] * 16 + p % 16
```

At most 15 positions per request are wasted. The attention kernel does this lookup itself:

```cpp
const int s = table[p / kv.block_size] * kv.block_size + p % kv.block_size;
```

**Prefix sharing.** If two requests start with the same text (say, the same system prompt), their first blocks have identical contents. The second request can point at the first one's blocks and skip that work. Each block has a **reference count**, and is only free when nobody points at it.

Two details make this safe:

- Only *full* blocks are shared, and full blocks are never written again. So nobody can change data someone else is reading, and nothing needs copying.
- A block's contents depend on *everything before it*, not just its own tokens. So blocks are looked up by (identity of the previous block, exact tokens). Using exact tokens and not a hash means two different texts can never be confused.

Blocks nobody uses any more are kept, in least-recently-used order, in case the same text returns. They are given away when memory is needed.

### 3.5 Continuous batching: `src/scheduler.cpp`

With simple (static) batching, 8 requests start together and the batch ends when the *longest* finishes. Seven users' slots sit idle while one long answer completes, and new users wait.

Here the batch is rebuilt at **every step**. A finished request leaves at once and a waiting one takes its place. `plan_step()` works in this order:

1. Every request that is generating gets one row. This keeps text flowing for everyone.
2. Leftover budget goes to prompts, **in chunks**. A 10,000-token prompt is spread over many steps, so it cannot freeze everyone else.
3. New requests are admitted if there is a free slot and enough blocks.

All chosen tokens go into the model as one flat list of rows. Matmuls do not care which request a row belongs to. Only RoPE and attention look at the row's position and sequence. That is why prompts and generating requests mix freely in one step.

**Preemption.** Blocks are handed out as needed, so the pool can run out mid-answer. Then the newest request is paused: its blocks are taken, and it goes back to the front of the queue. When it returns, its text so far is processed again as if it were a prompt. That costs time, but never changes the answer. The random seed for each token depends only on the request and how many tokens it has produced, so even sampled text comes out the same.

A request that could not fit even with the whole pool to itself is refused at the start. This guarantees that the oldest request can always make progress, so the system cannot get stuck.

### 3.6 The FP16 matmul: `kernels/linear.cu`

This computes `y = x · Wᵀ`. Each output number is a dot product of a row of `x` with a row of `W`.

- One **warp** computes one output column. Its 32 lanes read 128 neighbouring weights together, which is perfectly coalesced.
- The warp does this for up to 8 rows of `x` at once, so each weight is **loaded once and used 8 times**. That matters because weights come from slow global memory.
- At the end the 32 partial sums are added with five **shuffles**, in which lanes swap values directly without touching memory.

```cpp
for (int mask = 16; mask; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
```

With one row, reading the weights is the whole cost. That gives a hard limit you can work out by hand:

```
tokens per second  ≤  memory bandwidth / bytes of weights
```

If a benchmark beats that, the benchmark is wrong. `bench/bench_engine.cpp` checks it automatically.

**Why sums are FP32.** FP16 cannot hold anything above 65,504, and attention scores and squared values in Qwen can go beyond that. So weights and the cache are stored in FP16, and all arithmetic is in FP32.

### 3.7 Attention: `kernels/attention.cu`

One block computes one head for one row, walking over the visible positions 128 at a time:

1. Each of 128 threads scores one position (query · key).
2. The threads agree on the largest score so far, and turn scores into weights with `exp(score - largest)`.
3. The threads change roles. Now each one owns one *output dimension* and adds up `weight × value` over the 128 positions.

The softmax needs the largest score of the *whole* sequence, which is not known until the end. The trick: keep a running maximum and running totals. When a bigger score shows up, multiply the old totals by `exp(old max - new max)`. This gives the exact softmax in one pass, with a fixed amount of shared memory for any length. Subtracting the maximum also stops `exp` from overflowing.

`attention_grouped` is the same algorithm for all the query heads that share one key/value head. Each key and value is then loaded once instead of 6 or 7 times. Measured on a T4, it is almost 3 times faster with 64 rows of length 512, but 2 times *slower* with one row, because then there are only two blocks and most of the GPU has nothing to do. So `attention()` picks one by the number of rows.

### 3.8 INT4 weights: `src/quantize.cpp`, `kernels/linear_int4.cu`

Each run of 32 weights shares two FP16 numbers, a **base** and a **scale**. Each weight becomes a 4-bit code from 0 to 15:

```
weight ≈ base + scale × code / 16
size   = (32 × 4 bits + 2 × 16 bits) / 32 = 5 bits per weight, against 16 for FP16
```

Think of drawing 16 evenly spaced marks between the smallest and largest weight of the group, and writing down which mark each weight is nearest to.

Choosing the marks well is most of the work, and three ideas help:

- **Clipping.** Marks that reach the largest weight exactly are spread wide, which is coarse for the other 31. So the quantizer tries 12 slightly narrower ranges.
- **Refitting.** Once each weight has a code, the best base and scale for those codes come from fitting a straight line through the points (code, weight).
- **Importance.** An error in a weight only matters as much as the input it multiplies. `pagedllm_calibrate` runs sample text through the model and records how large each input usually is. The fit then counts errors on large inputs more. The sample text is training data, never the text used to measure quality.

The first version had only a scale and no importance. In a small CPU experiment with the 0.5B model it raised perplexity by 16.4%. Adding the base brought that to 11.7%, and adding importance to 7.5% (`results/2026-12-22-int4-cpu-experiment`).

On the GPU, turning a 4-bit integer into a float with the normal instruction is slow. The kernel builds the float directly out of bits. In the float `1.0`, the fraction bits are all zero. Putting a 4-bit code into the top four fraction bits gives exactly `1 + code/16`:

```cpp
return madd(scale, __uint_as_float((bits & 0x00780000u) | 0x3F800000u), offset);
```

`offset` is `base - scale`, which cancels the extra 1. It is worked out once per group.

### 3.9 Tensor cores: `kernels/tensor_core.cu`

The T4 has special units that multiply 16×16 matrices of FP16 numbers with FP32 sums. They are far faster at arithmetic than normal cores. They do not make memory faster, so they help only when there are many rows and the job is compute-bound.

One block first copies a patch of weights into shared memory, where all four of its warps can use it. Section 5 explains why that matters. With many rows, each warp multiplies the patch with different rows. With few rows there is not enough work to split that way, so the warps share out the patch by depth and add up their partial results.

Inputs must be FP16, and activations may be too large for that. So each row is divided by its largest value first, and the result is multiplied back afterwards.

### 3.10 Sampling: `kernels/sample.cu`

Temperature 0 means: take the token with the highest logit. Otherwise a random token is drawn, with likelier tokens drawn more often. The usual method sorts or sums all 151,936 probabilities. This kernel uses the **Gumbel-max trick** instead: add a certain kind of random noise to every score, then take the highest. It can be proved that this draws from exactly the right distribution. So sampling is just another argmax, which GPUs do well.

The kernel also reports NaN or infinity in the logits, so a numerical failure becomes an error and not silent nonsense.

### 3.11 Tokenizer and server: `src/tokenizer.cpp`, `src/service.cpp`, `src/server.cpp`

The tokenizer is **byte-level BPE**. Text is split into words by a fixed pattern. Each word starts as single bytes, and neighbouring pieces are merged in an order learned during training. A heap over a linked list always gives the next merge, so even one enormous word is handled quickly.

One GPU cannot be shared by many threads calling at random. So a single **service thread** owns the engine and loops over steps. HTTP threads hand it requests through a locked queue, and each request has its own small queue for tokens coming back. If a client disconnects, the request is cancelled and its blocks go to someone else.

### 3.12 How it is tested

| Test | What it proves |
|---|---|
| `test_reference` | Logits match Hugging Face at every position |
| `test_cuda_ops` | Every kernel matches its CPU version on random data |
| `test_scheduler` | Thousands of random runs with preemption, sharing and cancelling give correct output and leak no blocks |
| `test_engine` | Batched output equals running each request alone |
| `test_server.py` | Streaming, many clients, disconnects and bad input |

Two ideas here are worth remembering.

**The fake model.** The scheduler test replaces the GPU with a fake that stores one number per cache slot. Each number depends on the token *and* everything before it, like a real key. If the scheduler mixes up a block, the output changes and the test fails. An earlier version stored only the token itself. A bug planted on purpose got past it, which is how the weakness was found.

**The emulator** (`tests/emu`). The machine used for development has no GPU. So a few hundred lines of C++ pretend to be CUDA and run the real kernel source on the CPU. Each GPU thread is a *fiber*, a tiny thread that switches by hand at barriers. It catches wrong indexing, missing barriers and out-of-bounds access. It cannot say anything about speed.

---

## 4. Design decisions

| Decision | Alternative | Why the alternative lost |
|---|---|---|
| FP32 activations, FP16 weights and cache | FP16 everywhere | Qwen's attention can overflow FP16. Weights and cache are what fill memory, so storing those in FP16 gets most of the benefit |
| Fixed-size blocks for the cache | One contiguous region per request | Contiguous regions must be sized for the longest answer, and most of that is wasted |
| 16 positions per block | Larger or smaller | Larger blocks waste more at the end and share less. Smaller ones need longer tables and more lookups |
| Recompute after preemption | Copy the cache to CPU memory and back | Copying needs a second memory manager. Recomputing reuses the normal prompt path, and sequences here are short |
| Preempt the newest request | Preempt the oldest or longest | The oldest always progresses, so every request finishes in the end |
| Prompts processed in chunks | Whole prompt in one step | One long prompt would freeze every other user |
| Look up shared blocks by exact tokens | By hash | A hash collision would give one user another user's cache |
| One flat list of rows per step | Padded rectangle (requests × length) | Padding wastes work, and prompts and decoding could not share a step |
| Running softmax in tiles | Store all scores, then normalize | Storing them needs memory that grows with length |
| INT4 groups of 32 with scale and base | Scale only (4.5 bits instead of 5) | Weights in a group are rarely centred on zero, so half the codes were often wasted. Perplexity got clearly worse |
| Calibrate INT4 on sample text | Treat all weights alike | Inputs differ a lot in size, so equal treatment spends precision where it does not matter |
| Gumbel-max sampling | Sort, then walk the running total | Sorting 151,936 values per token is slow on a GPU |
| One service thread owns the engine | A lock around the engine | With a lock, requests would take turns instead of sharing a batch |
| Time the kernels at startup | Fixed rules for which kernel to use | My rules were wrong twice. The best kernel depends on matrix size, row count and format |
| At most 128 prompt tokens per step | Larger steps | Larger steps give about 5% more throughput but make the worst pauses over 3 times longer |
| CPU backend kept simple and slow | Optimize it | Its only job is to be obviously right |

---

## 5. The bottleneck story

All numbers here are from a Tesla T4 running the 1.5B model in FP16, in `results/2026-12-22-t4-first-engine-run`.

### First bottleneck: arithmetic in the matmul

**What was slow.** With one user the engine decoded at 72.9 tokens per second, 83% of the limit set by memory bandwidth. With 32 users it reached only 125 tokens per second in total. Batching was supposed to help far more than that.

**How it was found.** `bench_engine --profile` times every kernel with GPU events. The matmuls in the feed-forward part took 82% of the time at 32 users. `bench_kernels` then timed that matmul alone for different numbers of rows:

| Rows | Weights read | Arithmetic |
|---|---|---|
| 1 | 265.7 GB/s | 266 GFLOP/s |
| 8 | 105.9 GB/s | 847 GFLOP/s |
| 64 | 15.1 GB/s | 968 GFLOP/s |

With one row it reads weights at the full speed of the memory (269.7 GB/s measured). There is nothing left to gain. With more rows the arithmetic column stops growing near 1,000 GFLOP/s. The kernel has changed from memory-bound to compute-bound.

**What fixed it.** Tensor cores, for steps with 8 rows or more:

| 32 users | Regular cores | Tensor cores |
|---|---|---|
| Output tokens per second | 125.2 | 520.5 |
| Inter-token latency, p50 | 144 ms | 44 ms |
| Inter-token latency, p99 | 1,843 ms | 294 ms |

The p99 is the pause while other users' prompts are processed. Prompts are pure compute, so they gained the most.

### Second bottleneck: how the tensor cores were fed

**What was slow.** With 8 to 32 rows, the new kernel took almost the same time, about 0.25 ms, however many rows it had. A time that does not depend on the amount of arithmetic means the kernel is waiting for memory. But it read weights at only about 110 GB/s, 40% of what the card can do.

**The likely cause.** Each tensor core load fetched a 16×16 tile straight from GPU memory. That is 32 bytes from each of 16 different rows of the weight matrix, scattered far apart. GPU memory is fast only when it can stream long contiguous pieces. The one-row kernel reads 256 bytes in a row, and it does reach full speed.

**The fix.** All threads of a block first copy a patch of weights into shared memory, reading each row in long contiguous pieces. The tensor cores then load their tiles from shared memory. From `results/2026-12-22-t4-staged-weights`, against the fastest setup of the run before:

| FP16, output tokens per second | Tiles from GPU memory | Staged in shared memory |
|---|---|---|
| 8 users | 197.1 | 282.1 |
| 32 users | 533.3 | 625.3 |

With 8 rows the kernel now reads 169 GB/s. Better, but still not 269.

### The fix that made INT4 slower

The same change took INT4 from 686 to 523 tokens per second at 32 users. The kernel timings showed why this case differs. INT4 weights take little time to read, so *unpacking* them was the cost, and the new version unpacked more slowly: 245 µs where the old one needed 150.

**The likely cause: bank conflicts.** Shared memory is divided into 32 banks, and each bank serves one 4-byte access at a time. If the 32 lanes of a warp use 32 different banks, they are all served together. If they crowd onto a few banks, they queue. The unpacking code wrote one 2-byte weight at a time, and in the new layout the lanes were 32 bytes apart. So at each write, 32 lanes shared just 4 banks.

**The fix.** Each thread now unpacks its 16 weights in registers and writes them as two 16-byte stores. It also unpacks two weights at once with FP16 arithmetic, which removes a slow FP32 to FP16 conversion per weight. For one way of dividing the work that changed in no other respect, 64 rows went from 479 to 392 µs (`results/2026-12-22-t4-third-engine-run`).

The lesson is worth telling in an interview: a change that is right for one data format can be wrong for another, and only measuring both showed it.

### An idea that did not work

With few rows, all four warps of a block read the same rows of `x`. Copying those rows to shared memory too should have helped, for the same reason it helped the weights. It did the opposite: at 32 users FP16 fell from 625 to 477 tokens per second.

**The likely cause: too few blocks at once.** Each SM has 64 KB of shared memory for all the blocks running on it. The copy took a block for 32 rows from 12 to 32 KB, so far fewer could run side by side, and there was less other work to do while waiting for memory. The change was removed. The kernel now goes the other way: results are written over the patch of weights once it is no longer needed, which saves a fifth to a half of the shared memory, depending on the shape.

### Letting the engine choose

After three rounds of picking settings by hand, the pattern was clear: the fastest kernel depends on the matrix size, the number of rows and the weight format, and guesses are often wrong. So at startup the engine now times all its kernels on each kind of matrix for 1, 2, 4, 8, ... rows, and remembers the winner. The price is that rounding can differ with the number of users, because different kernels add in a different order. Setting `--tensor-core-rows 0` turns this off and makes batched output identical again.

### Where it ended up

From `results/2026-12-22-final-comparison`. The engine alone, 64 prompt and 64 output tokens:

| FP16, output tokens per second | 8 users | 32 users |
|---|---|---|
| Regular cores | 107.8 | 125.2 |
| First tensor core version | 197.1 | 533.3 |
| Final version | 321.5 | 740.0 |

INT4 also recovered: 732 tokens per second at 32 users, against 686 before the change that slowed it down.

With 8 rows the largest matmul now reads weights at 194 GB/s, up from 111. At 512 rows it reaches 8.9 TFLOP/s, up from 6.6.

### What is still slow

Matmuls still take about 90% of the GPU time at 32 users. The T4 is rated at 65 TFLOP/s for FP16, so the kernel is far from the hardware's limit, and vLLM's higher throughput shows there is room. One possible reason is that every tensor core instruction needs its inputs loaded into registers first, and this kernel does nearly as many loads as multiplications. I have not measured that split. A single INT4 user gets only 39% of the memory limit: there, unpacking the weights and the launch cost of over 360 kernels per token matter more than reading.

### The pause caused by other people's prompts

At 32 users, half of all tokens came within 35 ms, but the slowest 1% took 266 ms or more. Those are the steps that also process a new prompt. The engine allowed 512 rows per step, and a full step takes that long.

Limiting a step to 128 rows splits prompts into smaller chunks:

| FP16, 32 users | 512 rows | 128 rows |
|---|---|---|
| Inter-token latency, p99 | 266 ms | 81 ms |
| Output tokens per second | 625 | 592 |

Giving up 5% of throughput cuts the worst pauses by 69%. For a chat server that is a good trade, so 128 is the default.

### Smaller finding: launches add up

With INT4, one token takes about 9 ms and needs over 450 kernel launches. Small kernels such as normalization and addition took 16% of the profiled time while doing very little work. Several were merged: adding a block's output and normalizing for the next one is now a single kernel, as is rotating a key and storing it. With one FP16 user, latency per token went from 13.98 to 13.61 ms.

---

## 6. Interview questions

Cover the answer and try each one aloud first.

### Easy

**1. What does this project do?**
It runs Qwen2.5 language models on an NVIDIA GPU for many users at once. The matmul, attention and sampling kernels are hand-written in CUDA. It has a paged KV cache, continuous batching and INT4 weights, and no PyTorch at run time.

**2. What is a token?**
A number standing for a piece of text, often a word or part of one. Qwen2.5 has about 152,000.

**3. What is a KV cache, and what happens without it?**
Stored keys and values of tokens already processed. Without it, producing token N would mean reprocessing all N−1 earlier tokens, so generating a text would take quadratic work in tokens.

**4. What is the difference between prefill and decode?**
Prefill processes the prompt: many tokens at once, usually limited by compute. Decode produces one token per request per step: few tokens, usually limited by memory bandwidth.

**5. What is a warp?**
32 threads that execute the same instruction together. If they take different branches, the paths run one after the other.

**6. Why use FP16 and not FP32 weights?**
Half the memory, and half the bytes to read per token. Decode is memory-bound, so that is close to twice the speed.

**7. Why not BF16?**
The T4 is a Turing card and has no BF16 arithmetic. The published BF16 weights are converted to FP16.

**8. What does softmax do in attention?**
It turns scores into positive weights that add up to 1, so the output is a weighted average of the values.

**9. What is temperature?**
Logits are divided by it before softmax. Low values make the likeliest token dominate; high values make choices more random. Zero is treated as "always take the best".

**10. What is time to first token, and what is inter-token latency?**
TTFT is the wait until the first token appears, mostly prefill and queueing. ITL is the gap between later tokens. p99 ITL is the gap that 99% of tokens beat; it shows stutter that an average hides.

### Medium

**11. What limits single-user decode speed?**
Memory bandwidth. Every weight is read once per token, so tokens per second ≤ bandwidth / weight bytes. At the measured 269 GB/s and about 3.1 GB of FP16 weights, the 1.5B model cannot pass about 87 tokens per second on this card, however good the kernel is.

**12. Then why does batching help?**
One read of the weights serves every row in the batch. The memory cost is shared until compute becomes the limit.

**13. Why page the KV cache?**
Answer lengths are unknown. Reserving for the maximum wastes most of the memory. With blocks, waste is at most one partly filled block per request, so more requests fit and batches are larger.

**14. How does prefix sharing work, and why is it safe without copy-on-write?**
Full blocks are published under (previous block's identity, exact tokens). A new request walks its prompt block by block and takes references to matches. Only full blocks are shared and those are never written again, so no copy is needed.

**15. Why is a block's identity tied to the block before it?**
Keys and values depend on all earlier tokens and on position. The same 16 tokens after a different beginning have different contents.

**16. When a prompt is fully cached, why recompute anyway?**
The cache holds keys and values, not logits. At least the last token must run through the model to get the scores for the next one.

**17. What is continuous batching?**
Rebuilding the batch at every step instead of waiting for all requests to finish. Short requests leave early and new ones join immediately.

**18. What happens when blocks run out?**
The newest running request is preempted: its blocks are freed and it is recomputed later. Requests that could never fit are refused at the start, so the oldest can always continue.

**19. How do you know preemption does not change the output?**
The recomputed tokens are the same tokens. The sampling seed depends only on the request and the output index. `test_engine` forces preemption and compares with running each request alone.

**20. Why chunk long prompts?**
A step takes as long as its rows. A huge prompt in one step delays every other user's next token. Chunks bound the step time.

**21. How do you keep softmax from overflowing?**
Subtract the largest score before `exp`, so the largest input is 0. The result is mathematically the same.

**22. Explain the running softmax.**
Keep the maximum M, the sum S and the weighted output O so far. When a tile brings a larger maximum M′, multiply S and O by exp(M − M′), then add the tile's terms using M′. At the end, output O / S.

**23. Why do loads in a warp need neighbouring addresses?**
Memory is fetched in 32-byte sectors. Neighbouring reads share sectors. Scattered reads fetch many sectors and use little of each.

**24. What is a warp shuffle good for?**
Moving a value directly between lanes' registers. Adding 32 values takes five shuffles and no memory access.

**25. What does INT4 group quantization store?**
A 4-bit code per weight, and an FP16 scale and base per 32 weights: 5 bits per weight.

**26. Why groups and not one scale per matrix?**
One large weight would make the steps coarse for everything. With groups, it affects only 31 neighbours.

**27. How do you measure the damage from quantization?**
Perplexity on WikiText-2 before and after: the exponential of the average negative log likelihood. Lower is better.

**28. How do you time a GPU kernel correctly?**
Launching returns before the kernel finishes, so synchronize before starting and before stopping the clock. Warm up first, run several times, and report the median and spread.

### Hard

**29. Tensor cores are much faster. Why not always use them?**
They speed up arithmetic, not memory. With one row the kernel is waiting for weights, so there is nothing to gain. They also need FP16 inputs, which costs a conversion pass and some accuracy. In my measurements regular cores win for 1 row, and tensor cores from about 4 rows up.

**30. How do you use FP16 tensor cores when activations can exceed 65,504?**
Divide each row by its largest magnitude, multiply, then scale back. The product is linear in the row, so this is exact apart from rounding.

**31. Why build a float out of bits in the INT4 kernel?**
Integer-to-float conversion runs at a fraction of the normal instruction rate on this GPU. A shift, a logic operation and a multiply-add all run at full rate, and the converted code is exact.

**32. Batched output can differ slightly from single-request output in some modes. Why?**
Floating-point addition is not associative. A different kernel adds in a different order and rounds differently. If two tokens are almost tied, that can flip the choice. With the same kernel for every batch size the results are identical, and the test checks exactly that.

**33. How would you find the bottleneck?**
Measure before guessing. Time each kernel with GPU events, find the largest share, then compare its achieved GB/s and GFLOP/s with the measured limits. That says whether it is memory-bound or compute-bound, and so what kind of fix can work.

**34. vLLM reached 1,378 tokens per second at 64 users and you reached 763. Why?**
Matmuls are about 90% of my GPU time, so the difference is mostly there. My best kernel reaches 8.9 TFLOP/s of the T4's rated 65 for FP16. vLLM runs on PyTorch, whose matmuls come from NVIDIA's own tuned library, and it compiles the model into larger fused graphs. It also prepares work on the CPU while the GPU runs, and my engine waits for each step to finish. I did not profile vLLM, so the split between those causes is my reasoning and not a measurement.

**35. What is the cost of planning steps on the CPU?**
The GPU idles while the CPU plans and uploads. Planning is cheap here, but it matters more as steps get shorter. The fix is to plan step N+1 while step N runs.

**36. What bug class does the emulator miss?**
Real races. Its fibers switch only at barriers, so two threads that touch the same data without a barrier may still run in a lucky order. It also uses different hardware for rounding. That is why GPU runs are still required.

**37. How would you support longer contexts?**
The algorithm already works for any length. Memory is the limit: more blocks, or a smaller cache through INT8 keys and values. Attention cost per token grows with length, so sharing key loads between heads matters more.

**38. How would you use both T4s on Kaggle?**
Split each weight matrix by columns or rows so both compute half (tensor parallelism) and combine results after each attention and feed-forward block. The hard part is that combining happens twice per layer over PCIe, which is slow compared to the maths.

**39. How would you add speculative decoding?**
Let the small model propose a few tokens, run the large one on all of them in a single step, and keep the prefix it agrees with. Verifying k tokens costs about one decode step, since that step is memory-bound. The scheduler would need to handle several new rows per request and to give back positions that were rejected.

**40. What would you do differently?**
Give your own answer here. Some honest candidates: overlap CPU planning with GPU work, support top-p sampling, or make the step interface describe changes to the block tables and not send them whole each time.

---

## 7. Exercises

For each one, **write down your prediction first**, then make the change and look. In a Claude session on this repository you can ask: "make this change, run the emulated tests, and show me the output".

1. **Break causality.** In `src/cpu_ops.cpp`, in `attention`, change `visible = total - n + t + 1` to `visible = total`. Which tests fail, and does the first prompt in `test_reference` (a single token) fail too? Why does feeding tokens one at a time still give right answers?
2. **Block size.** In `tests/test_engine.cpp`, change the batched engine's `block_size` from 4 to 32, and `num_blocks` so that the total number of positions stays the same. Will there be more or fewer preemptions? More or fewer shared tokens?
3. **Budget.** In the same test, change `max_rows` from 40 to 8. How does the number of steps change? Does the output?
4. **No clipping.** In `src/quantize.cpp`, change the number of trials from 12 to 1. How does the error printed by `test_cpu_ops` change? Why does trying narrower ranges help?
5. **Missing barrier.** In `kernels/attention.cu`, delete the last `__syncthreads()` in the tile loop. Will the emulator notice? What could go wrong on a real GPU even if it does not?
