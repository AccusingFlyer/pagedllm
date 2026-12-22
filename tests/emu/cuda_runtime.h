#pragma once
// A tiny CUDA stand-in that runs kernels on the CPU, so kernel logic can be
// tested on machines without a GPU. It replaces NVIDIA's header of the same
// name when PAGEDLLM_EMULATE=ON.
//
// Each CUDA block runs as a set of fibers, one per CUDA thread, that switch at
// __syncthreads() and warp shuffles. It covers only what this project uses. It
// says nothing about speed, and cannot catch races that depend on real timing.
// It does catch wrong indexing, missing or mismatched barriers, reads of
// uninitialized memory (allocations start as NaN) and, with ASan, out-of-bounds
// access.
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <functional>
#include <vector>

#define PAGEDLLM_EMULATED 1
#define __global__ static
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static thread_local
#define __align__(n) __attribute__((aligned(n)))

struct uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using std::min;
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

inline float __uint_as_float(unsigned u) {
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

namespace emu {

struct Fiber;
struct Barrier {
  int count = 0;
  unsigned generation = 0;
};

// State of the block running on this OS thread.
struct Block {
  dim3 grid, block, index;
  int threads = 0, current = 0, alive = 0;
  bool progress = false;
  const std::function<void()>* body = nullptr;
  Barrier all;
  std::vector<Barrier> warp;
  std::vector<std::uint64_t> exchange;
  std::vector<void*> stack_pointer;
  std::vector<bool> done;
  std::vector<std::vector<char>> stacks;
  void* scheduler_sp = nullptr;
};
extern thread_local Block tl;

void yield();
void wait(Barrier& b, int size);
void launch(dim3 grid, dim3 block, const std::function<void()>& body);

struct Index3 { unsigned x, y, z; };
inline Index3 thread_index() {
  const unsigned t = static_cast<unsigned>(tl.current);
  return {t % tl.block.x, t / tl.block.x % tl.block.y, t / tl.block.x / tl.block.y};
}
inline int warp_size() {
  const int first = tl.current / 32 * 32;
  return std::min(32, tl.threads - first);
}
template <typename T>
T shuffle(T value, int source_lane) {
  static_assert(sizeof(T) <= 8, "shuffle type too large");
  const int first = tl.current / 32 * 32, me = tl.current;
  // Two buffers used in turn: a lane may reach the next shuffle, and write its
  // value there, before slower lanes have read this one.
  std::uint64_t* buffer = &tl.exchange[tl.warp[me / 32].generation % 2 * tl.threads];
  std::memcpy(&buffer[me], &value, sizeof(T));
  wait(tl.warp[me / 32], warp_size());
  T out = value;  // an out-of-range source returns the caller's own value
  if (source_lane >= 0 && source_lane < warp_size())
    std::memcpy(&out, &buffer[first + source_lane], sizeof(T));
  return out;
}

}  // namespace emu

#define blockIdx (emu::tl.index)
#define blockDim (emu::tl.block)
#define gridDim (emu::tl.grid)
#define threadIdx (emu::thread_index())

inline void __syncthreads() { emu::wait(emu::tl.all, emu::tl.threads); }
inline void __syncwarp() { emu::wait(emu::tl.warp[emu::tl.current / 32], emu::warp_size()); }
template <typename T>
T __shfl_xor_sync(unsigned, T v, int mask) { return emu::shuffle(v, (emu::tl.current % 32) ^ mask); }
template <typename T>
T __shfl_sync(unsigned, T v, int lane) { return emu::shuffle(v, lane); }

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
struct cudaDeviceProp {
  char name[256];
  int ECCEnabled;
};
using cudaEvent_t = std::chrono::steady_clock::time_point*;

inline const char* cudaGetErrorName(cudaError_t e) { return e == cudaSuccess ? "cudaSuccess" : "cudaErrorMemoryAllocation"; }
inline const char* cudaGetErrorString(cudaError_t e) { return cudaGetErrorName(e); }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
  std::snprintf(p->name, sizeof p->name, "CPU emulator");
  p->ECCEnabled = 0;
  return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** p, std::size_t n) {
  *p = std::aligned_alloc(256, (n + 255) / 256 * 256);
  if (!*p) return cudaErrorMemoryAllocation;
  std::memset(*p, 0xFF, n);  // NaN in FP16 and FP32, -1 in integers
  return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMallocHost(void** p, std::size_t n) { return cudaMalloc(p, n); }
inline cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
inline cudaError_t cudaMemcpy(void* d, const void* s, std::size_t n, cudaMemcpyKind) {
  if (n) std::memcpy(d, s, n);
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, std::size_t n, cudaMemcpyKind k) { return cudaMemcpy(d, s, n, k); }
inline cudaError_t cudaMemset(void* p, int v, std::size_t n) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(std::size_t* free, std::size_t* total) { *free = *total = std::size_t(1) << 32; return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new std::chrono::steady_clock::time_point; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e) { *e = std::chrono::steady_clock::now(); return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  *ms = std::chrono::duration<float, std::milli>(*b - *a).count();
  return cudaSuccess;
}
