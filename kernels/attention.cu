// Paged causal grouped-query attention.
//
// One CUDA block computes one head of one row. It walks the visible positions
// in tiles of kThreads. For each tile, every thread scores one position; then
// threads switch roles and each accumulates one output dimension. The softmax
// is kept as a running (maximum, sum) pair that is rescaled whenever a larger
// score appears, so shared memory use does not grow with sequence length.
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
        score += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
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
        acc += weight[i] * __half2float(value[tid]);
      }
    }
    __syncthreads();  // weight and slot are about to be reused
  }
  if (tid < head_dim) out[row_head + tid] = acc / running_sum;
}

}  // namespace

void attention(const float* q, int n, int heads, int kv_heads, int head_dim, const PagedKv& kv,
               const int* sequence, const int* position, float* out) {
  if (head_dim % 4 || head_dim > kThreads)
    throw std::invalid_argument("attention: head size must be a multiple of 4 and at most 128");
  if (n == 0) return;
  LAUNCH(dim3(heads, n), kThreads, attention_kernel, q, heads, kv_heads, head_dim, kv, sequence, position, out);
}

}  // namespace pagedllm::cuda
