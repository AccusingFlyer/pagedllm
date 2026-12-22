// Matrix multiply on tensor cores, for steps with many rows (prompts, batches).
//
// Tensor cores take FP16 inputs and accumulate in FP32. Activations can exceed
// FP16's range, so each row of x is first divided by its largest magnitude and
// the result is multiplied back.
//
// Each warp computes a 32x32 or 16x32 tile of the output from 16x16x16 pieces.
// Reusing every loaded piece twice halves the memory traffic per multiply.
#include <mma.h>

#include <stdexcept>

#include "pagedllm/cuda_kernel.h"
#include "pagedllm/cuda_ops.h"

namespace pagedllm::cuda {
namespace {

namespace wmma = nvcuda::wmma;
using FragmentA = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
using FragmentB = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;
using FragmentC = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kColumns = 32;  // output columns per tile
constexpr int kDepth = 32;    // inputs unpacked at a time by the INT4 kernel

__global__ void scale_rows_kernel(const float* x, int n, int in, half* scaled, float* peak) {
  __shared__ float reduce[kWarps];
  const int row = blockIdx.x;
  half* out = scaled + static_cast<std::size_t>(row) * in;
  if (row >= n) {  // padding, so that tiles are always full
    for (int i = threadIdx.x; i < in; i += blockDim.x) out[i] = __float2half(0.0f);
    return;
  }
  const float* xr = x + static_cast<std::size_t>(row) * in;
  float top = 0;
  for (int i = threadIdx.x; i < in; i += blockDim.x) top = fmaxf(top, fabsf(xr[i]));
  top = warp_max(top);
  if (threadIdx.x % 32 == 0) reduce[threadIdx.x / 32] = top;
  __syncthreads();
  for (int w = 0; w < kWarps; ++w) top = fmaxf(top, reduce[w]);
  if (threadIdx.x == 0) peak[row] = top;
  const float inverse = top > 0 ? 1.0f / top : 0.0f;
  for (int i = threadIdx.x; i < in; i += blockDim.x) out[i] = __float2half(xr[i] * inverse);
}

// Writes one warp's finished tile, undoing the row scaling.
template <int kRowTiles>
__device__ __forceinline__ void write_tile(FragmentC (&acc)[kRowTiles][2], float* tile, int first_row, int n,
                                           int first_column, const float* peak, const float* bias,
                                           int out, float* y) {
  for (int r = 0; r < kRowTiles; ++r)
    for (int c = 0; c < 2; ++c)
      wmma::store_matrix_sync(tile + r * 16 * kColumns + c * 16, acc[r][c], kColumns, wmma::mem_row_major);
  // Lanes read what other lanes stored, so the whole warp must be done storing.
  __syncwarp();
  const int lane = threadIdx.x % 32, column = first_column + lane;
  for (int r = 0; r < kRowTiles * 16 && first_row + r < n; ++r) {
    const float v = tile[r * kColumns + lane] * peak[first_row + r];
    y[static_cast<std::size_t>(first_row + r) * out + column] = bias ? v + bias[column] : v;
  }
}

template <int kRowTiles>
__global__ void fp16_kernel(const half* __restrict__ x, const float* __restrict__ peak, int n, int in,
                            const half* __restrict__ w, const float* __restrict__ bias, int out,
                            float* __restrict__ y) {
  constexpr int kRows = kRowTiles * 16;
  __shared__ __align__(32) float tiles[kWarps][kRows * kColumns];
  // Neighbouring warps take different rows of the same output columns, so they
  // read the same weights and find them in cache.
  const int warp = threadIdx.x / 32, row_tiles = (n + kRows - 1) / kRows;
  const int id = blockIdx.x * kWarps + warp;
  if (id >= row_tiles * (out / kColumns)) return;
  const int first_row = id % row_tiles * kRows, first_column = id / row_tiles * kColumns;

  FragmentC acc[kRowTiles][2];
  for (int r = 0; r < kRowTiles; ++r)
    for (int c = 0; c < 2; ++c) wmma::fill_fragment(acc[r][c], 0.0f);
  for (int k = 0; k < in; k += 16) {
    FragmentB b[2];
    for (int c = 0; c < 2; ++c)
      wmma::load_matrix_sync(b[c], w + static_cast<std::size_t>(first_column + c * 16) * in + k, in);
    for (int r = 0; r < kRowTiles; ++r) {
      FragmentA a;
      wmma::load_matrix_sync(a, x + static_cast<std::size_t>(first_row + r * 16) * in + k, in);
      for (int c = 0; c < 2; ++c) wmma::mma_sync(acc[r][c], a, b[c], acc[r][c]);
    }
  }
  write_tile<kRowTiles>(acc, tiles[warp], first_row, n, first_column, peak, bias, out, y);
}

// All warps of a block share the same 32 output columns. Together they unpack a
// 32x32 patch of weights into shared memory, then each multiplies it with its
// own rows.
template <int kRowTiles>
__global__ void int4_kernel(const half* __restrict__ x, const float* __restrict__ peak, int n, int in,
                            const unsigned* __restrict__ codes, const half* __restrict__ scales,
                            const float* __restrict__ bias, int out, float* __restrict__ y) {
  constexpr int kRows = kRowTiles * 16;
  __shared__ __align__(32) half patch[kColumns * kDepth];
  __shared__ __align__(32) float tiles[kWarps][kRows * kColumns];
  const int tid = threadIdx.x, warp = tid / 32;
  const int first_column = blockIdx.x * kColumns;
  const int first_row = (blockIdx.y * kWarps + warp) * kRows;
  const int column = tid / 4, word = tid % 4;  // each thread unpacks one 8-code word
  const std::size_t o = first_column + column;

  FragmentC acc[kRowTiles][2];
  for (int r = 0; r < kRowTiles; ++r)
    for (int c = 0; c < 2; ++c) wmma::fill_fragment(acc[r][c], 0.0f);
  for (int k0 = 0; k0 < in; k0 += kDepth) {
    const unsigned packed = codes[o * (in / 8) + k0 / 8 + word];
    const float scale = __half2float(scales[o * (in / 32) + k0 / 32]) * (1.0f / 16);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      patch[column * kDepth + word * 8 + j] =
          __float2half(scale * static_cast<float>(static_cast<int>((packed >> (4 * j)) & 15) - 8));
    __syncthreads();
    if (first_row < n) {
      for (int k = 0; k < kDepth; k += 16) {
        FragmentB b[2];
        for (int c = 0; c < 2; ++c) wmma::load_matrix_sync(b[c], patch + c * 16 * kDepth + k, kDepth);
        for (int r = 0; r < kRowTiles; ++r) {
          FragmentA a;
          wmma::load_matrix_sync(a, x + static_cast<std::size_t>(first_row + r * 16) * in + k0 + k, in);
          for (int c = 0; c < 2; ++c) wmma::mma_sync(acc[r][c], a, b[c], acc[r][c]);
        }
      }
    }
    __syncthreads();  // patch is about to be reused
  }
  if (first_row < n) write_tile<kRowTiles>(acc, tiles[warp], first_row, n, first_column, peak, bias, out, y);
}

void scale_rows(const float* x, int n, int in, const TensorCoreScratch& s) {
  LAUNCH(div_up(n, 32) * 32, kThreads, scale_rows_kernel, x, n, in, s.x, s.peak);
}

}  // namespace

bool tensor_core_shape_ok(int in, int out) { return in % 32 == 0 && out % kColumns == 0; }

void linear_tensor_core(const float* x, int n, int in, const half* w, const float* bias, int out,
                        const TensorCoreScratch& s, float* y) {
  if (!tensor_core_shape_ok(in, out)) throw std::invalid_argument("linear_tensor_core: sizes must be multiples of 32");
  if (n == 0) return;
  scale_rows(x, n, in, s);
  const unsigned columns = out / kColumns;
  if (n <= 16) {
    LAUNCH(div_up(columns, kWarps), kThreads, fp16_kernel<1>, s.x, s.peak, n, in, w, bias, out, y);
  } else {
    LAUNCH(div_up(std::size_t(columns) * div_up(n, 32), kWarps), kThreads, fp16_kernel<2>, s.x, s.peak, n, in, w, bias, out, y);
  }
}

void linear_int4_tensor_core(const float* x, int n, int in, const std::uint32_t* codes, const half* scales,
                             const float* bias, int out, const TensorCoreScratch& s, float* y) {
  if (!tensor_core_shape_ok(in, out)) throw std::invalid_argument("linear_int4_tensor_core: sizes must be multiples of 32");
  if (n == 0) return;
  scale_rows(x, n, in, s);
  const unsigned columns = out / kColumns;
  if (n <= 16 * kWarps) {
    LAUNCH(columns, kThreads, int4_kernel<1>, s.x, s.peak, n, in, codes, scales, bias, out, y);
  } else {
    LAUNCH(dim3(columns, div_up(n, 32 * kWarps)), kThreads, int4_kernel<2>, s.x, s.peak, n, in, codes, scales, bias, out, y);
  }
}

}  // namespace pagedllm::cuda
