// Matrix multiply on tensor cores, for steps with many rows (prompts, batches).
//
// Tensor cores take FP16 inputs and accumulate in FP32. Activations can exceed
// FP16's range, so each row of x is first divided by its largest magnitude and
// the result is multiplied back.
//
// One block computes a strip of 16 or 32 output columns, in stages:
//   1. All threads copy (or unpack, for INT4) a patch of weights into shared
//      memory. Each weight row is read in long contiguous pieces. That matters:
//      loading 16x16 tiles straight from GPU memory touches 32 bytes each of
//      many rows and reached only 40% of the memory bandwidth.
//   2. Each warp multiplies the patch with rows of x, in 16x16x16 pieces.
// With many rows, each of the 4 warps takes its own rows. With few, they split
// the depth of the patch instead and their partial sums are added at the end.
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

// Where a kernel gets its weights. load() fills patch[columns, kDepth] with
// inputs k0 .. k0 + kDepth of consecutive output columns.
struct Fp16Weights {
  static constexpr int kDepth = 128;
  const half* w;

  __device__ __forceinline__ void load(int first_column, int columns, int k0, int in, half* patch) const {
    constexpr int kPiece = 8;  // values per 16-byte load
    for (int p = threadIdx.x; p < columns * kDepth / kPiece; p += blockDim.x) {
      const int column = p / (kDepth / kPiece), k = p % (kDepth / kPiece) * kPiece;
      if (k0 + k < in)
        *reinterpret_cast<uint4*>(patch + column * kDepth + k) =
            *reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(first_column + column) * in + k0 + k);
    }
  }
};

struct Int4Weights {
  static constexpr int kDepth = 256;
  const unsigned* codes;
  const half2* params;

  __device__ __forceinline__ void load(int first_column, int columns, int k0, int in, half* patch) const {
    constexpr int kPiece = 16;  // codes per 8-byte load
    for (int p = threadIdx.x; p < columns * kDepth / kPiece; p += blockDim.x) {
      const int column = p / (kDepth / kPiece), k = p % (kDepth / kPiece) * kPiece;
      if (k0 + k >= in) continue;
      const std::size_t o = first_column + column;
      const uint2 packed = *reinterpret_cast<const uint2*>(codes + o * (in / 8) + (k0 + k) / 8);
      const GroupLine line(params[o * (in / 32) + (k0 + k) / 32]);
      half* out = patch + column * kDepth + k;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        out[j] = __float2half(line.weight(packed.x, j));
        out[8 + j] = __float2half(line.weight(packed.y, j));
      }
    }
  }
};

// kRowTiles:   16-row tiles per warp
// kRowGroups:  warps with different rows; the other warps split the depth
// kColumnTiles: 16-column tiles per block
template <typename Weights, int kRowTiles, int kRowGroups, int kColumnTiles>
__global__ void multiply_kernel(const half* __restrict__ x, const float* __restrict__ peak, int n, int in,
                                Weights weights, const float* __restrict__ bias, int out, float* __restrict__ y) {
  constexpr int kDepth = Weights::kDepth;
  constexpr int kRows = kRowTiles * 16, kColumns = kColumnTiles * 16;
  constexpr int kParts = kWarps / kRowGroups;
  __shared__ __align__(32) half patch[kColumns * kDepth];
  __shared__ __align__(32) float tiles[kWarps][kRows * kColumns];

  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int group = warp % kRowGroups, part = warp / kRowGroups;
  const int first_column = blockIdx.x * kColumns;
  const int first_row = (blockIdx.y * kRowGroups + group) * kRows;

  FragmentC acc[kRowTiles][kColumnTiles];
#pragma unroll
  for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
    for (int c = 0; c < kColumnTiles; ++c) wmma::fill_fragment(acc[r][c], 0.0f);

  for (int k0 = 0; k0 < in; k0 += kDepth) {
    weights.load(first_column, kColumns, k0, in, patch);
    __syncthreads();
    if (first_row < n) {
      for (int k = part * 16; k < kDepth && k0 + k < in; k += kParts * 16) {
        FragmentB b[kColumnTiles];
#pragma unroll
        for (int c = 0; c < kColumnTiles; ++c) wmma::load_matrix_sync(b[c], patch + c * 16 * kDepth + k, kDepth);
#pragma unroll
        for (int r = 0; r < kRowTiles; ++r) {
          FragmentA a;
          wmma::load_matrix_sync(a, x + static_cast<std::size_t>(first_row + r * 16) * in + k0 + k, in);
#pragma unroll
          for (int c = 0; c < kColumnTiles; ++c) wmma::mma_sync(acc[r][c], a, b[c], acc[r][c]);
        }
      }
    }
    __syncthreads();  // patch is about to be reused
  }

#pragma unroll
  for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
    for (int c = 0; c < kColumnTiles; ++c)
      wmma::store_matrix_sync(tiles[warp] + r * 16 * kColumns + c * 16, acc[r][c], kColumns, wmma::mem_row_major);
  __syncthreads();
  // Add the parts, undo the row scaling and write. All warps of a group help.
  for (int e = part * 32 + lane; e < kRows * kColumns; e += kParts * 32) {
    const int row = first_row + e / kColumns, column = first_column + e % kColumns;
    if (row >= n) break;
    float sum = 0;
#pragma unroll
    for (int p = 0; p < kParts; ++p) sum += tiles[group + p * kRowGroups][e];
    sum *= peak[row];
    y[static_cast<std::size_t>(row) * out + column] = bias ? sum + bias[column] : sum;
  }
}

void scale_rows(const float* x, int n, int in, const TensorCoreScratch& s) {
  LAUNCH(div_up(n, 64) * 64, kThreads, scale_rows_kernel, x, n, in, s.x, s.peak);
}

template <int kRowTiles, int kRowGroups, int kColumnTiles, typename Weights>
void run_shape(int n, int in, Weights w, const float* bias, int out, const TensorCoreScratch& s, float* y) {
  const dim3 grid(out / (kColumnTiles * 16), div_up(n, kRowTiles * kRowGroups * 16));
  const auto kernel = multiply_kernel<Weights, kRowTiles, kRowGroups, kColumnTiles>;
  LAUNCH(grid, kThreads, kernel, s.x, s.peak, n, in, w, bias, out, y);
}

template <typename Weights>
void multiply(const float* x, int n, int in, Weights w, const float* bias, int out, const TensorCoreScratch& s,
              float* y, int shape) {
  if (!tensor_core_shape_ok(in, out)) throw std::invalid_argument("tensor core matmul: sizes must be multiples of 32");
  if (n == 0) return;
  scale_rows(x, n, in, s);
  if (shape < 0) shape = n <= 16 ? 0 : n <= 32 ? 1 : n <= 64 ? 2 : 4;
  switch (shape) {
    case 0: return run_shape<1, 1, 1>(n, in, w, bias, out, s, y);  // 16 rows per block
    case 1: return run_shape<2, 1, 1>(n, in, w, bias, out, s, y);  // 32
    case 2: return run_shape<2, 2, 1>(n, in, w, bias, out, s, y);  // 64
    case 3: return run_shape<2, 4, 1>(n, in, w, bias, out, s, y);  // 128
    case 4: return run_shape<2, 4, 2>(n, in, w, bias, out, s, y);  // 128, twice the columns
    case 5: return run_shape<4, 4, 2>(n, in, w, bias, out, s, y);  // 256, twice the columns
    default: throw std::invalid_argument("tensor core matmul: unknown shape");
  }
}

}  // namespace

bool tensor_core_shape_ok(int in, int out) { return in % 32 == 0 && out % 32 == 0; }

void linear_tensor_core(const float* x, int n, int in, const half* w, const float* bias, int out,
                        const TensorCoreScratch& s, float* y, int shape) {
  multiply(x, n, in, Fp16Weights{w}, bias, out, s, y, shape);
}

void linear_int4_tensor_core(const float* x, int n, int in, const std::uint32_t* codes, const half2* params,
                             const float* bias, int out, const TensorCoreScratch& s, float* y, int shape) {
  multiply(x, n, in, Int4Weights{codes, params}, bias, out, s, y, shape);
}

}  // namespace pagedllm::cuda
