// Kernels where every row or element is handled independently.
#include <cmath>
#include <limits>

#include "pagedllm/cuda_kernel.h"
#include "pagedllm/cuda_ops.h"

namespace pagedllm::cuda {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ std::size_t element_index() {
  return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__global__ void axpy_kernel(float a, const float* __restrict__ x, float* __restrict__ y, std::size_t n) {
  const std::size_t i = element_index();
  if (i < n) y[i] = a * x[i] + y[i];
}

__global__ void swiglu_kernel(const float* gate, const float* up, std::size_t n, float* h) {
  const std::size_t i = element_index();
  if (i < n) h[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

__global__ void embed_kernel(const int* tokens, const half* table, int d, float* y) {
  const half* row = table + static_cast<std::size_t>(tokens[blockIdx.x]) * d;
  float* out = y + static_cast<std::size_t>(blockIdx.x) * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) out[i] = __half2float(row[i]);
}

__global__ void gather_kernel(const float* x, const int* index, int d, float* y) {
  const float* row = x + static_cast<std::size_t>(index[blockIdx.x]) * d;
  float* out = y + static_cast<std::size_t>(blockIdx.x) * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) out[i] = row[i];
}

// Rotates the key of one row by its position, then stores key and value.
__global__ void kv_store_kernel(const float* k, const float* v, int kv_heads, int head_dim, const int* position,
                                const float* table, const int* slot, half* k_pool, half* v_pool) {
  const int width = kv_heads * head_dim, half_dim = head_dim / 2;
  const std::size_t from = static_cast<std::size_t>(blockIdx.x) * width;
  const std::size_t to = static_cast<std::size_t>(slot[blockIdx.x]) * width;
  const float* angles = table + static_cast<std::size_t>(position[blockIdx.x]) * head_dim;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const int d = i % head_dim, pair = d % half_dim;
    const float c = angles[2 * pair], s = angles[2 * pair + 1];
    const float value = k[from + i];
    k_pool[to + i] = __float2half(d < half_dim ? value * c - k[from + i + half_dim] * s
                                               : k[from + i - half_dim] * s + value * c);
    v_pool[to + i] = __float2half(v[from + i]);
  }
}

__global__ void add_squares_kernel(const float* x, int n, int in, float* sum) {
  const int i = element_index();
  if (i >= in) return;
  float s = 0;
  for (int r = 0; r < n; ++r) {
    const float v = x[static_cast<std::size_t>(r) * in + i];
    s += v * v;
  }
  sum[i] += s;
}

// One block per row: x += add (if given), sum the squares, then scale.
__global__ void rms_norm_kernel(float* x, const float* add, int d, const float* weight, float eps, float* y) {
  __shared__ float warp_sums[kThreads / 32];
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * d;
  float* row = x + first;
  float* out = y + first;
  float sum = 0;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float v = row[i];
    if (add) row[i] = v = v + add[first + i];
    sum += v * v;
  }
  sum = warp_sum(sum);
  if (threadIdx.x % 32 == 0) warp_sums[threadIdx.x / 32] = sum;
  __syncthreads();
  sum = 0;
  for (int w = 0; w < kThreads / 32; ++w) sum += warp_sums[w];
  const float scale = 1.0f / sqrtf(sum / d + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x) out[i] = weight[i] * (row[i] * scale);
}

// One block per row, one thread per rotated pair.
__global__ void rope_kernel(float* x, int heads, int head_dim, const int* position, const float* table) {
  const int half_dim = head_dim / 2;
  float* row = x + static_cast<std::size_t>(blockIdx.x) * heads * head_dim;
  const float* angles = table + static_cast<std::size_t>(position[blockIdx.x]) * head_dim;
  for (int p = threadIdx.x; p < heads * half_dim; p += blockDim.x) {
    const int i = p % half_dim;
    float* v = row + p / half_dim * head_dim + i;
    const float c = angles[2 * i], s = angles[2 * i + 1];
    const float a = v[0], b = v[half_dim];
    v[0] = a * c - b * s;
    v[half_dim] = a * s + b * c;
  }
}

}  // namespace

void axpy(float a, const float* x, float* y, std::size_t n) {
  if (n) LAUNCH(div_up(n, kThreads), kThreads, axpy_kernel, a, x, y, n);
}
void swiglu(const float* gate, const float* up, std::size_t n, float* h) {
  if (n) LAUNCH(div_up(n, kThreads), kThreads, swiglu_kernel, gate, up, n, h);
}
void embed(const int* tokens, int n, const half* table, int d, float* y) {
  if (n) LAUNCH(n, kThreads, embed_kernel, tokens, table, d, y);
}
void gather_rows(const float* x, const int* index, int n, int d, float* y) {
  if (n) LAUNCH(n, kThreads, gather_kernel, x, index, d, y);
}
void kv_store(const float* k, const float* v, int n, int kv_heads, int head_dim, const int* position,
              const float* table, const int* slot, half* k_pool, half* v_pool) {
  if (n) LAUNCH(n, kThreads, kv_store_kernel, k, v, kv_heads, head_dim, position, table, slot, k_pool, v_pool);
}
void add_squares(const float* x, int n, int in, float* sum) {
  if (n) LAUNCH(div_up(in, kThreads), kThreads, add_squares_kernel, x, n, in, sum);
}
void add_rms_norm(float* x, const float* add, int n, int d, const float* weight, float eps, float* y) {
  if (n) LAUNCH(n, kThreads, rms_norm_kernel, x, add, d, weight, eps, y);
}
void rope(float* x, int n, int heads, int head_dim, const int* position, const float* table) {
  if (n) LAUNCH(n, kThreads, rope_kernel, x, heads, head_dim, position, table);
}

}  // namespace pagedllm::cuda
