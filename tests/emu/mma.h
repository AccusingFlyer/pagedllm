#pragma once
// Tensor core (WMMA) stand-in for the CPU emulator. On a GPU a fragment is
// spread over the 32 lanes of a warp in an unspecified order. Here every lane
// holds, computes and stores the whole matrix, which gives the same result for
// code that does not look inside fragments.
#include "cuda_fp16.h"

namespace nvcuda::wmma {
struct row_major;
struct col_major;
struct matrix_a;
struct matrix_b;
struct accumulator;
enum layout_t { mem_row_major, mem_col_major };

template <typename Use, int M, int N, int K, typename T, typename Layout = void>
struct fragment {
  T m[16][16];
};

inline void check_aligned(const void* p) {
  if (reinterpret_cast<std::uintptr_t>(p) % 32) {
    std::fprintf(stderr, "CUDA emulator: WMMA pointer is not 32-byte aligned\n");
    std::abort();
  }
}
template <typename T>
void fill_fragment(fragment<accumulator, 16, 16, 16, T>& f, T v) {
  for (auto& row : f.m) for (T& e : row) e = v;
}
template <typename Use>
void load_matrix_sync(fragment<Use, 16, 16, 16, half, row_major>& f, const half* p, unsigned ldm) {
  check_aligned(p);
  for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) f.m[i][j] = p[i * ldm + j];
}
template <typename Use>
void load_matrix_sync(fragment<Use, 16, 16, 16, half, col_major>& f, const half* p, unsigned ldm) {
  check_aligned(p);
  for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) f.m[i][j] = p[j * ldm + i];
}
using Accumulator = fragment<accumulator, 16, 16, 16, float>;
template <typename La, typename Lb>
void mma_sync(Accumulator& d, const fragment<matrix_a, 16, 16, 16, half, La>& a,
              const fragment<matrix_b, 16, 16, 16, half, Lb>& b, const Accumulator& c) {
  if (threadIdx.x % 32) return;  // one lane does the work; only lane 0 stores
  float fb[16][16];
  for (int k = 0; k < 16; ++k) for (int j = 0; j < 16; ++j) fb[k][j] = __half2float(b.m[k][j]);
  Accumulator out = c;
  for (int i = 0; i < 16; ++i)
    for (int k = 0; k < 16; ++k) {
      const float av = __half2float(a.m[i][k]);
      for (int j = 0; j < 16; ++j) out.m[i][j] += av * fb[k][j];
    }
  d = out;
}
inline void store_matrix_sync(float* p, const Accumulator& a, unsigned ldm, layout_t layout) {
  check_aligned(p);
  if (threadIdx.x % 32 == 0)
    for (int i = 0; i < 16; ++i)
      for (int j = 0; j < 16; ++j) p[layout == mem_row_major ? i * ldm + j : j * ldm + i] = a.m[i][j];
  __shfl_sync(0xFFFFFFFFu, 0, 0);  // warp-wide, as on the GPU
}
}  // namespace nvcuda::wmma
