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

// One row, with less arithmetic. For the 8 weights of a word,
//   sum of w * x = scale * (sum of v * x) + offset * (sum of x)
// where v = 1 + code / 16 needs no multiplication. The sums of x are the same
// for every output, so each block works them out once in shared memory.
constexpr int kMaxFactoredInputs = 16384;
__global__ void linear_int4_factored_kernel(const float* __restrict__ x, int in, const unsigned* __restrict__ w,
                                            const half2* __restrict__ params, const float* __restrict__ bias,
                                            int out, float* __restrict__ y) {
  __shared__ float x_sum[kMaxFactoredInputs / 8];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = threadIdx.x; i < in / 8; i += blockDim.x) {
    const float4 lo = x4[2 * i], hi = x4[2 * i + 1];
    x_sum[i] = lo.x + lo.y + lo.z + lo.w + hi.x + hi.y + hi.z + hi.w;
  }
  __syncthreads();
  for (int k = 0; k < kOutputsPerWarp; ++k) {
    const int o = static_cast<int>(blockIdx.x) * kOutputsPerBlock + k * kWarps + warp;
    if (o >= out) break;
    const unsigned* w_row = w + static_cast<std::size_t>(o) * (in / 8);
    const half2* params_row = params + static_cast<std::size_t>(o) * (in / 32);
    float acc = 0;
    for (int i = lane; i < in / 8; i += 32) {
      const unsigned word = w_row[i];
      const GroupLine line(params_row[i / 4]);
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = GroupLine::one_plus_code(word, j);
      const float dot = add_dot(add_dot(0.0f, make_float4(v[0], v[1], v[2], v[3]), x4[2 * i]),
                                make_float4(v[4], v[5], v[6], v[7]), x4[2 * i + 1]);
      acc = madd(line.offset, x_sum[i], madd(line.scale, dot, acc));
    }
    acc = warp_sum(acc);
    if (lane == 0) y[o] = bias ? acc + bias[o] : acc;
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
                 const float* bias, int out, float* y, bool factored) {
  if (in % 32) throw std::invalid_argument("linear_int4: input size must be a multiple of 32");
  if (n == 0) return;
  const unsigned columns = div_up(out, kOutputsPerBlock);
  if (n == 1) {
    if (factored && in <= kMaxFactoredInputs) {
      LAUNCH(columns, kThreads, linear_int4_factored_kernel, x, in, w, params, bias, out, y);
    } else {
      LAUNCH(columns, kThreads, linear_int4_kernel<1>, x, n, in, w, params, bias, out, y);
    }
  } else {
    LAUNCH(dim3(columns, div_up(n, 8)), kThreads, linear_int4_kernel<8>, x, n, in, w, params, bias, out, y);
  }
}

void embed_int4(const int* tokens, int n, const std::uint32_t* w, const half2* params, int d, float* y) {
  if (n) LAUNCH(n, kThreads, embed_int4_kernel, tokens, w, params, d, y);
}

}  // namespace pagedllm::cuda
