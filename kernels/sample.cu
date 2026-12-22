// Token selection.
//
// Sampling uses the Gumbel-max trick: adding -log(-log(u)) to each logit /
// temperature and taking the maximum draws from the softmax distribution
// exactly. It turns sampling into the same parallel argmax as greedy decoding,
// with no sorting or running totals.
#include <cmath>

#include "pagedllm/cuda_kernel.h"
#include "pagedllm/cuda_ops.h"
#include "pagedllm/sampling.h"

namespace pagedllm::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

struct Best {
  float value;
  int index;
};
__device__ __forceinline__ void keep_better(Best& a, float value, int index) {
  if (value > a.value || (value == a.value && index < a.index)) {
    a.value = value;
    a.index = index;
  }
}

__global__ void sample_kernel(const float* logits, int vocab, const float* temperature,
                              const std::uint64_t* seed, int* token) {
  __shared__ Best shared_best[kWarps];
  __shared__ int shared_bad[kWarps];
  const float* row = logits + static_cast<std::size_t>(blockIdx.x) * vocab;
  const float t = temperature[blockIdx.x];
  const std::uint64_t s = seed[blockIdx.x];

  Best best{-INFINITY, vocab};
  float bad = 0;
  for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
    float v = row[i];
    if (!(fabsf(v) < INFINITY)) bad = 1;
    if (t > 0) v = v / t - logf(-logf(uniform_at(s, i)));
    keep_better(best, v, i);
  }
  for (int mask = 16; mask; mask >>= 1) {
    const float value = __shfl_xor_sync(0xFFFFFFFFu, best.value, mask);
    const int index = __shfl_xor_sync(0xFFFFFFFFu, best.index, mask);
    keep_better(best, value, index);
  }
  bad = warp_max(bad);
  if (threadIdx.x % 32 == 0) {
    shared_best[threadIdx.x / 32] = best;
    shared_bad[threadIdx.x / 32] = bad > 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    bool any_bad = shared_bad[0];
    for (int w = 1; w < kWarps; ++w) {
      keep_better(best, shared_best[w].value, shared_best[w].index);
      any_bad = any_bad || shared_bad[w];
    }
    token[blockIdx.x] = any_bad ? -1 : best.index;
  }
}

__global__ void nll_kernel(const float* logits, int vocab, const int* target, float* nll) {
  __shared__ float reduce[kWarps];
  const float* row = logits + static_cast<std::size_t>(blockIdx.x) * vocab;
  float top = -INFINITY;
  for (int i = threadIdx.x; i < vocab; i += blockDim.x) top = fmaxf(top, row[i]);
  top = warp_max(top);
  if (threadIdx.x % 32 == 0) reduce[threadIdx.x / 32] = top;
  __syncthreads();
  for (int w = 0; w < kWarps; ++w) top = fmaxf(top, reduce[w]);
  __syncthreads();

  float sum = 0;
  for (int i = threadIdx.x; i < vocab; i += blockDim.x) sum += expf(row[i] - top);
  sum = warp_sum(sum);
  if (threadIdx.x % 32 == 0) reduce[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < kWarps; ++w) sum += reduce[w];
    nll[blockIdx.x] = logf(sum) - (row[target[blockIdx.x]] - top);
  }
}

}  // namespace

void negative_log_likelihood(const float* logits, int n, int vocab, const int* target, float* nll) {
  if (n) LAUNCH(n, kThreads, nll_kernel, logits, vocab, target, nll);
}

void sample(const float* logits, int n, int vocab, const float* temperature,
            const std::uint64_t* seed, int* token) {
  if (n) LAUNCH(n, kThreads, sample_kernel, logits, vocab, temperature, seed, token);
}

}  // namespace pagedllm::cuda
