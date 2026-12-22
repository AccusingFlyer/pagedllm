// Paged causal grouped-query attention.
//
// One CUDA block computes one head of one row. It walks the visible positions
// in tiles of kThreads. For each tile, every thread scores one position; then
// threads switch roles and each accumulates one output dimension. The softmax
// is kept as a running (maximum, sum) pair that is rescaled whenever a larger
// score appears, so shared memory use does not grow with sequence length.
//
// attention_per_head() computes one query head per block. attention_grouped()
// computes all query heads that share a key/value head in one block, so each key and
// value is loaded once instead of once per query head (7 times for the 0.5B
// model, 6 for the 1.5B).
#include <cmath>
#include <stdexcept>

#include "pagedllm/cuda_kernel.h"
#include "pagedllm/cuda_ops.h"

namespace pagedllm::cuda {
namespace {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

__global__ void attention_kernel(const float* __restrict__ q, int heads, int kv_heads, int head_dim,
                                 PagedKv kv, const int* __restrict__ sequence,
                                 const int* __restrict__ position, float* __restrict__ out) {
  __shared__ float weight[kThreads];  // softmax numerator of each position in the tile
  __shared__ int slot[kThreads];      // where each position lives in the KV pool
  __shared__ float reduce[kWarps];

  const int row = blockIdx.y, head = blockIdx.x, tid = threadIdx.x;
  const int kv_head = head / (heads / kv_heads);
  const int visible = position[row] + 1;
  const int* table = kv.block_table + static_cast<std::size_t>(sequence[row]) * kv.max_blocks;
  const std::size_t row_head = (static_cast<std::size_t>(row) * heads + head) * head_dim;
  const float* query = q + row_head;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

  float running_max = -INFINITY, running_sum = 0;
  float acc = 0;  // output dimension tid, before dividing by running_sum

  for (int tile = 0; tile < visible; tile += kThreads) {
    const int p = tile + tid;
    float score = -INFINITY;
    if (p < visible) {
      const int s = table[p / kv.block_size] * kv.block_size + p % kv.block_size;
      slot[tid] = s;
      const half* key = kv.k_pool + (static_cast<std::size_t>(s) * kv_heads + kv_head) * head_dim;
      score = 0;
      for (int d = 0; d < head_dim; d += 4) {
        const float4 a = *reinterpret_cast<const float4*>(query + d);
        const float4 b = load_half4(key + d);
        score = add_dot(score, a, b);
      }
      score *= scale;
    }

    float top = warp_max(score);
    if (tid % 32 == 0) reduce[tid / 32] = top;
    __syncthreads();
    top = running_max;
    for (int w = 0; w < kWarps; ++w) top = fmaxf(top, reduce[w]);
    const float rescale = expf(running_max - top);  // 0 on the first tile
    running_max = top;
    __syncthreads();  // reduce is about to be reused

    const float numerator = p < visible ? expf(score - top) : 0.0f;
    weight[tid] = numerator;
    const float warp_total = warp_sum(numerator);
    if (tid % 32 == 0) reduce[tid / 32] = warp_total;
    __syncthreads();
    running_sum *= rescale;
    for (int w = 0; w < kWarps; ++w) running_sum += reduce[w];

    acc *= rescale;
    if (tid < head_dim) {
      const int count = min(kThreads, visible - tile);
      for (int i = 0; i < count; ++i) {
        const half* value =
            kv.v_pool + (static_cast<std::size_t>(slot[i]) * kv_heads + kv_head) * head_dim;
        acc = madd(weight[i], __half2float(value[tid]), acc);
      }
    }
    __syncthreads();  // weight and slot are about to be reused
  }
  if (tid < head_dim) out[row_head + tid] = acc / running_sum;
}

// The same algorithm for all kHeads query heads of one key/value head.
template <int kHeads>
__global__ void grouped_kernel(const float* __restrict__ q, int kv_heads, int head_dim, PagedKv kv,
                               const int* __restrict__ sequence, const int* __restrict__ position,
                               float* __restrict__ out) {
  __shared__ float weight[kHeads][kThreads];
  __shared__ int slot[kThreads];
  __shared__ float reduce[kHeads][kWarps];

  const int row = blockIdx.y, kv_head = blockIdx.x, tid = threadIdx.x;
  const int visible = position[row] + 1;
  const int* table = kv.block_table + static_cast<std::size_t>(sequence[row]) * kv.max_blocks;
  const std::size_t first = (static_cast<std::size_t>(row) * kv_heads + kv_head) * kHeads * head_dim;
  const float* query = q + first;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

  float running_max[kHeads], running_sum[kHeads], acc[kHeads];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    running_max[h] = -INFINITY;
    running_sum[h] = acc[h] = 0;
  }

  for (int tile = 0; tile < visible; tile += kThreads) {
    const int p = tile + tid;
    float score[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) score[h] = p < visible ? 0.0f : -INFINITY;
    if (p < visible) {
      const int s = table[p / kv.block_size] * kv.block_size + p % kv.block_size;
      slot[tid] = s;
      const half* key = kv.k_pool + (static_cast<std::size_t>(s) * kv_heads + kv_head) * head_dim;
      for (int d = 0; d < head_dim; d += 4) {
        const float4 b = load_half4(key + d);
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
          const float4 a = *reinterpret_cast<const float4*>(query + h * head_dim + d);
          score[h] = add_dot(score[h], a, b);
        }
      }
#pragma unroll
      for (int h = 0; h < kHeads; ++h) score[h] *= scale;
    }

#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float top = warp_max(score[h]);
      if (tid % 32 == 0) reduce[h][tid / 32] = top;
    }
    __syncthreads();
    float rescale[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      float top = running_max[h];
      for (int w = 0; w < kWarps; ++w) top = fmaxf(top, reduce[h][w]);
      rescale[h] = expf(running_max[h] - top);
      running_max[h] = top;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float numerator = p < visible ? expf(score[h] - running_max[h]) : 0.0f;
      weight[h][tid] = numerator;
      const float total = warp_sum(numerator);
      if (tid % 32 == 0) reduce[h][tid / 32] = total;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      running_sum[h] *= rescale[h];
      for (int w = 0; w < kWarps; ++w) running_sum[h] += reduce[h][w];
      acc[h] *= rescale[h];
    }

    if (tid < head_dim) {
      const int count = min(kThreads, visible - tile);
      for (int i = 0; i < count; ++i) {
        const float v = __half2float(
            kv.v_pool[(static_cast<std::size_t>(slot[i]) * kv_heads + kv_head) * head_dim + tid]);
#pragma unroll
        for (int h = 0; h < kHeads; ++h) acc[h] = madd(weight[h][i], v, acc[h]);
      }
    }
    __syncthreads();
  }
  if (tid < head_dim) {
#pragma unroll
    for (int h = 0; h < kHeads; ++h) out[first + h * head_dim + tid] = acc[h] / running_sum[h];
  }
}

}  // namespace

void attention_grouped(const float* q, int n, int heads, int kv_heads, int head_dim, const PagedKv& kv,
                       const int* sequence, const int* position, float* out) {
  if (head_dim % 4 || head_dim > kThreads)
    throw std::invalid_argument("attention: head size must be a multiple of 4 and at most 128");
  if (n == 0) return;
  const dim3 grid(kv_heads, n);
  // The head count per group must be known at compile time to keep per-head
  // values in registers. Unusual ratios use the general kernel.
  switch (heads / kv_heads) {
    case 4: LAUNCH(grid, kThreads, grouped_kernel<4>, q, kv_heads, head_dim, kv, sequence, position, out); break;
    case 6: LAUNCH(grid, kThreads, grouped_kernel<6>, q, kv_heads, head_dim, kv, sequence, position, out); break;
    case 7: LAUNCH(grid, kThreads, grouped_kernel<7>, q, kv_heads, head_dim, kv, sequence, position, out); break;
    default: attention_per_head(q, n, heads, kv_heads, head_dim, kv, sequence, position, out);
  }
}

void attention_per_head(const float* q, int n, int heads, int kv_heads, int head_dim, const PagedKv& kv,
                        const int* sequence, const int* position, float* out) {
  if (head_dim % 4 || head_dim > kThreads)
    throw std::invalid_argument("attention: head size must be a multiple of 4 and at most 128");
  if (n == 0) return;
  LAUNCH(dim3(heads, n), kThreads, attention_kernel, q, heads, kv_heads, head_dim, kv, sequence, position, out);
}

void attention(const float* q, int n, int heads, int kv_heads, int head_dim, const PagedKv& kv,
               const int* sequence, const int* position, float* out) {
  // Measured on a T4: grouped is 2x slower with 1 row and 1.5 to 3x faster with 16 or more.
  const auto kernel = n < 8 ? attention_per_head : attention_grouped;
  kernel(q, n, heads, kv_heads, head_dim, kv, sequence, position, out);
}

}  // namespace pagedllm::cuda
