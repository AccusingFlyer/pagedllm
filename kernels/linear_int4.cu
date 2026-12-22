// INT4-weight matrix multiply with FP32 activations. Same structure as
// linear.cu: one warp computes one output column for up to kTile rows, loading
// each weight once. Here a lane takes 8 weights (one 32-bit word) per step.
#include <stdexcept>

#include "pagedllm/cuda_kernel.h"
#include "pagedllm/cuda_ops.h"

namespace pagedllm::cuda {
namespace {

constexpr int kWarps = 8;
constexpr int kOutputsPerWarp = 4;
constexpr int kOutputsPerBlock = kWarps * kOutputsPerWarp;
constexpr int kThreads = kWarps * 32;


template <int kTile>
__global__ void linear_int4_kernel(const float* __restrict__ x, int n, int in, const unsigned* __restrict__ w,
                                   const half2* __restrict__ params, const float* __restrict__ bias,
                                   int out, float* __restrict__ y) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const std::size_t first_row = static_cast<std::size_t>(blockIdx.y) * kTile;
  const int rows = min(kTile, static_cast<int>(n - first_row));
  const float* x_tile = x + first_row * in;
  float* y_tile = y + first_row * out;

  for (int k = 0; k < kOutputsPerWarp; ++k) {
    const int o = static_cast<int>(blockIdx.x) * kOutputsPerBlock + k * kWarps + warp;
    if (o >= out) break;
    const unsigned* w_row = w + static_cast<std::size_t>(o) * (in / 8);
    const half2* params_row = params + static_cast<std::size_t>(o) * (in / 32);
    float acc[kTile];
    for (int t = 0; t < kTile; ++t) acc[t] = 0;
    for (int i = lane * 8; i < in; i += 256) {
      const unsigned word = w_row[i / 8];
      const GroupLine line(params_row[i / 32]);
      float c[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) c[j] = line.weight(word, j);
      const float4 lo = make_float4(c[0], c[1], c[2], c[3]), hi = make_float4(c[4], c[5], c[6], c[7]);
#pragma unroll
      for (int t = 0; t < kTile; ++t) {
        if (t < rows) {
          const float4* b = reinterpret_cast<const float4*>(x_tile + static_cast<std::size_t>(t) * in + i);
          acc[t] = add_dot(add_dot(acc[t], lo, b[0]), hi, b[1]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kTile; ++t) {
      if (t < rows) {
        const float sum = warp_sum(acc[t]);
        if (lane == 0) y_tile[static_cast<std::size_t>(t) * out + o] = bias ? sum + bias[o] : sum;
      }
    }
  }
}

__global__ void embed_int4_kernel(const int* tokens, const unsigned* w, const half2* params, int d, float* y) {
  const std::size_t row = tokens[blockIdx.x];
  float* out = y + static_cast<std::size_t>(blockIdx.x) * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[i] = GroupLine(params[row * (d / 32) + i / 32]).weight(w[row * (d / 8) + i / 8], i % 8);
}

}  // namespace

void linear_int4(const float* x, int n, int in, const std::uint32_t* w, const half2* params,
                 const float* bias, int out, float* y) {
  if (in % 32) throw std::invalid_argument("linear_int4: input size must be a multiple of 32");
  if (n == 0) return;
  const unsigned columns = div_up(out, kOutputsPerBlock);
  if (n == 1) {
    LAUNCH(columns, kThreads, linear_int4_kernel<1>, x, n, in, w, params, bias, out, y);
  } else {
    LAUNCH(dim3(columns, div_up(n, 8)), kThreads, linear_int4_kernel<8>, x, n, in, w, params, bias, out, y);
  }
}

void embed_int4(const int* tokens, int n, const std::uint32_t* w, const half2* params, int d, float* y) {
  if (n) LAUNCH(n, kThreads, embed_int4_kernel, tokens, w, params, d, y);
}

}  // namespace pagedllm::cuda
