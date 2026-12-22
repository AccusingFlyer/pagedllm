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
//
// Shared memory is scarce: the more a block uses, the fewer blocks fit on the GPU
// at once. So the results reuse the space of the patch once it is done with.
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

// Where a kernel gets its weights. load<kDepth>() fills patch[columns, kDepth]
// with inputs k0 .. k0 + kDepth of consecutive output columns.
struct Fp16Weights {
  const half* w;

  template <int kDepth>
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
  const unsigned* codes;
  const half2* params;

  // Unpacks weights two at a time with FP16 arithmetic. Each thread writes its
  // 16 weights as two 16-byte stores: writing them one by one makes the threads
  // of a warp queue for the same few banks of shared memory.
  template <int kDepth>
  __device__ __forceinline__ void load(int first_column, int columns, int k0, int in, half* patch) const {
    constexpr int kPiece = 16;  // codes per 8-byte load
    for (int p = threadIdx.x; p < columns * kDepth / kPiece; p += blockDim.x) {
      const int column = p / (kDepth / kPiece), k = p % (kDepth / kPiece) * kPiece;
      if (k0 + k >= in) continue;
      const std::size_t o = first_column + column;
      const uint2 packed = *reinterpret_cast<const uint2*>(codes + o * (in / 8) + (k0 + k) / 8);
      const half2 line = params[o * (in / 32) + (k0 + k) / 32];
      uint4* out = reinterpret_cast<uint4*>(patch + column * kDepth + k);
      out[0] = unpack(packed.x, line);
      out[1] = unpack(packed.y, line);
    }
  }

  __device__ __forceinline__ static uint4 unpack(unsigned word, half2 line) {
    uint4 out;
    out.x = unpack_pair(word, line);
    out.y = unpack_pair(word >> 8, line);
    out.z = unpack_pair(word >> 16, line);
    out.w = unpack_pair(word >> 24, line);
    return out;
  }
  // The same bit trick as GroupLine, for two FP16 values. Both codes go into the
  // top fraction bits of 1.0, and 1 is subtracted again, which is exact.
  __device__ __forceinline__ static unsigned unpack_pair(unsigned codes, half2 line) {
    unsigned bits = 0x3C003C00u | (codes & 0x0Fu) << 6 | (codes & 0xF0u) << 18;
    unsigned minus_one = 0xBC00BC00u;
    const half2 fraction = __hadd2(*reinterpret_cast<half2*>(&bits), *reinterpret_cast<half2*>(&minus_one));
    half2 scale, base;
    scale.x = scale.y = line.x;
    base.x = base.y = line.y;
    half2 weight = __hfma2(fraction, scale, base);
    return *reinterpret_cast<unsigned*>(&weight);
  }
};

// kRowTiles:   16-row tiles per warp
// kRowGroups:  warps with different rows; the other warps split the depth
// kColumnTiles: 16-column tiles per block
// kDepth:      inputs copied to shared memory at a time
template <typename Weights, int kRowTiles, int kRowGroups, int kColumnTiles, int kDepth>
__global__ void multiply_kernel(const half* __restrict__ x, const float* __restrict__ peak, int n, int in,
                                Weights weights, const float* __restrict__ bias, int out, float* __restrict__ y) {
  constexpr int kRows = kRowTiles * 16, kColumns = kColumnTiles * 16;
  constexpr int kParts = kWarps / kRowGroups;
  constexpr int kTile = kRows * kColumns;                // results of one warp
  constexpr int kPatchFloats = kColumns * kDepth / 2;  // the patch, counted in floats
  __shared__ __align__(32) float storage[kPatchFloats > kWarps * kTile ? kPatchFloats : kWarps * kTile];
  half* patch = reinterpret_cast<half*>(storage);
  float* tiles = storage;  // [kWarps, kTile], written after the last use of patch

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
    weights.template load<kDepth>(first_column, kColumns, k0, in, patch);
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
    __syncthreads();  // patch is about to be overwritten
  }

#pragma unroll
  for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
    for (int c = 0; c < kColumnTiles; ++c)
      wmma::store_matrix_sync(tiles + warp * kTile + r * 16 * kColumns + c * 16, acc[r][c], kColumns, wmma::mem_row_major);
  __syncthreads();
  // Add the parts, undo the row scaling and write. All warps of a group help.
  for (int e = part * 32 + lane; e < kRows * kColumns; e += kParts * 32) {
    const int row = first_row + e / kColumns, column = first_column + e % kColumns;
    if (row >= n) break;
    float sum = 0;
#pragma unroll
    for (int p = 0; p < kParts; ++p) sum += tiles[(group + p * kRowGroups) * kTile + e];
    sum *= peak[row];
    y[static_cast<std::size_t>(row) * out + column] = bias ? sum + bias[column] : sum;
  }
}

void scale_rows(const float* x, int n, int in, const TensorCoreScratch& s) {
  LAUNCH(div_up(n, 64) * 64, kThreads, scale_rows_kernel, x, n, in, s.x, s.peak);
}

template <int kRowTiles, int kRowGroups, int kColumnTiles, int kDepth, typename Weights>
void run_shape(int n, int in, Weights w, const float* bias, int out, const TensorCoreScratch& s, float* y) {
  const dim3 grid(out / (kColumnTiles * 16), div_up(n, kRowTiles * kRowGroups * 16));
  const auto kernel = multiply_kernel<Weights, kRowTiles, kRowGroups, kColumnTiles, kDepth>;
  LAUNCH(grid, kThreads, kernel, s.x, s.peak, n, in, w, bias, out, y);
}

template <typename Weights>
void multiply(const float* x, int n, int in, Weights w, const float* bias, int out, const TensorCoreScratch& s,
              float* y, int shape) {
  if (!tensor_core_shape_ok(in, out)) throw std::invalid_argument("tensor core matmul: sizes must be multiples of 32");
  if (n == 0) return;
  scale_rows(x, n, in, s);
  if (shape < 0) shape = n <= 16 ? 0 : n <= 32 ? 2 : n <= 64 ? 3 : n <= 256 ? 4 : 5;
  switch (shape) {  // rows per block, output columns per block, depth
    case 0: return run_shape<1, 1, 1, 128>(n, in, w, bias, out, s, y);  //  16, 16, 128
    case 1: return run_shape<1, 1, 2, 128>(n, in, w, bias, out, s, y);  //  16, 32, 128
    case 2: return run_shape<2, 2, 1, 128>(n, in, w, bias, out, s, y);  //  64, 16, 128
    case 3: return run_shape<2, 2, 2, 128>(n, in, w, bias, out, s, y);  //  64, 32, 128
    case 4: return run_shape<2, 4, 2, 128>(n, in, w, bias, out, s, y);  // 128, 32, 128
    case 5: return run_shape<4, 4, 2, 128>(n, in, w, bias, out, s, y);  // 256, 32, 128
    case 6: return run_shape<1, 1, 1, 256>(n, in, w, bias, out, s, y);  //  16, 16, 256
    case 7: return run_shape<2, 2, 2, 256>(n, in, w, bias, out, s, y);  //  64, 32, 256
    case 8: return run_shape<2, 4, 2, 256>(n, in, w, bias, out, s, y);  // 128, 32, 256
    case 9: return run_shape<4, 4, 2, 256>(n, in, w, bias, out, s, y);  // 256, 32, 256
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
