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

// Code j of a word as (code - 8) / 16, without an integer-to-float conversion,
// which runs at a fraction of full speed on this GPU. The code goes into the
// top fraction bits of 1.0f, giving exactly 1 + code / 16.
__device__ __forceinline__ float code_value(unsigned word, int j) {
  const int shift = 19 - 4 * j;
  const unsigned bits = shift >= 0 ? word << shift : word >> -shift;
  return __uint_as_float((bits & 0x00780000u) | 0x3F800000u) - 1.5f;
}

template <int kTile>
__global__ void linear_int4_kernel(const float* __restrict__ x, int n, int in, const unsigned* __restrict__ w,
                                   const half* __restrict__ scale, const float* __restrict__ bias,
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
    const half* scale_row = scale + static_cast<std::size_t>(o) * (in / 32);
    float acc[kTile];
    for (int t = 0; t < kTile; ++t) acc[t] = 0;
    for (int i = lane * 8; i < in; i += 256) {
      const unsigned word = w_row[i / 8];
      const float s = __half2float(scale_row[i / 32]);
      float c[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) c[j] = s * code_value(word, j);
#pragma unroll
      for (int t = 0; t < kTile; ++t) {
        if (t < rows) {
          const float4* b = reinterpret_cast<const float4*>(x_tile + static_cast<std::size_t>(t) * in + i);
          const float4 lo = b[0], hi = b[1];
          acc[t] += c[0] * lo.x + c[1] * lo.y + c[2] * lo.z + c[3] * lo.w +
                    c[4] * hi.x + c[5] * hi.y + c[6] * hi.z + c[7] * hi.w;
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

__global__ void embed_int4_kernel(const int* tokens, const unsigned* w, const half* scale, int d, float* y) {
  const std::size_t row = tokens[blockIdx.x];
  float* out = y + static_cast<std::size_t>(blockIdx.x) * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[i] = __half2float(scale[row * (d / 32) + i / 32]) * code_value(w[row * (d / 8) + i / 8], i % 8);
}

}  // namespace

void linear_int4(const float* x, int n, int in, const std::uint32_t* w, const half* scale,
                 const float* bias, int out, float* y) {
  if (in % 32) throw std::invalid_argument("linear_int4: input size must be a multiple of 32");
  if (n == 0) return;
  const unsigned columns = div_up(out, kOutputsPerBlock);
  if (n == 1) {
    LAUNCH(columns, kThreads, linear_int4_kernel<1>, x, n, in, w, scale, bias, out, y);
  } else {
    LAUNCH(dim3(columns, div_up(n, 8)), kThreads, linear_int4_kernel<8>, x, n, in, w, scale, bias, out, y);
  }
}

void embed_int4(const int* tokens, int n, const std::uint32_t* w, const half* scale, int d, float* y) {
  if (n) LAUNCH(n, kThreads, embed_int4_kernel, tokens, w, scale, d, y);
}

}  // namespace pagedllm::cuda
