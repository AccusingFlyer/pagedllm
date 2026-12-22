// FP16-weight matrix multiply with FP32 activations and accumulation.
//
// Each warp computes one output column for up to kTile rows at once. Its 32
// lanes walk the weight row 128 values at a time, so each weight is loaded once
// and reused for every row in the tile. That matters because weights come from
// GPU memory (the bottleneck when decoding few tokens) and x mostly from cache.
#include <stdexcept>

#include "pagedllm/cuda_kernel.h"
#include "pagedllm/cuda_ops.h"

namespace pagedllm::cuda {
namespace {

constexpr int kWarps = 8;
constexpr int kOutputsPerWarp = 4;
constexpr int kOutputsPerBlock = kWarps * kOutputsPerWarp;

template <int kTile>
__global__ void linear_kernel(const float* __restrict__ x, int n, int in, const half* __restrict__ w,
                              const float* __restrict__ bias, int out, float* __restrict__ y) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const std::size_t first_row = static_cast<std::size_t>(blockIdx.y) * kTile;
  const int rows = min(kTile, static_cast<int>(n - first_row));
  const float* x_tile = x + first_row * in;
  float* y_tile = y + first_row * out;

  for (int k = 0; k < kOutputsPerWarp; ++k) {
    const int o = static_cast<int>(blockIdx.x) * kOutputsPerBlock + k * kWarps + warp;
    if (o >= out) break;
    const half* w_row = w + static_cast<std::size_t>(o) * in;
    float acc[kTile];
    for (int t = 0; t < kTile; ++t) acc[t] = 0;
    for (int i = lane * 4; i < in; i += 128) {
      const float4 a = load_half4(w_row + i);
#pragma unroll
      for (int t = 0; t < kTile; ++t) {
        if (t < rows) {
          const float4 b = *reinterpret_cast<const float4*>(x_tile + static_cast<std::size_t>(t) * in + i);
          acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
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

}  // namespace

void linear(const float* x, int n, int in, const half* w, const float* bias, int out, float* y) {
  if (in % 4) throw std::invalid_argument("linear: input size must be a multiple of 4");
  if (n == 0) return;
  const unsigned columns = div_up(out, kOutputsPerBlock);
  if (n == 1) {
    LAUNCH(columns, kWarps * 32, linear_kernel<1>, x, n, in, w, bias, out, y);
  } else {
    LAUNCH(dim3(columns, div_up(n, 8)), kWarps * 32, linear_kernel<8>, x, n, in, w, bias, out, y);
  }
}

}  // namespace pagedllm::cuda
