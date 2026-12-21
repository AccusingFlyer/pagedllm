// Measures achievable GPU memory bandwidth. Decoding one token reads every
// weight once, so the read figure is the ceiling for single-stream decode speed:
//   tokens/s <= read bandwidth / bytes read per token
//
// Usage: bench_bandwidth [output.json]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "pagedllm/cuda_util.h"

using pagedllm::cuda::DeviceBuffer;

namespace {

constexpr int kRuns = 10;
constexpr int kPassesPerRun = 8;  // makes a run long enough to dwarf sync overhead
constexpr int kBlocks = 1280;
constexpr int kThreads = 256;
constexpr std::size_t kTotalThreads = std::size_t(kBlocks) * kThreads;
constexpr std::size_t kBytes = std::size_t(1) << 30;

__global__ void fill_kernel(float4* p, std::size_t n) {
  const std::size_t start = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::size_t i = start; i < n; i += kTotalThreads) p[i] = make_float4(1, 1, 1, 1);
}

// Every thread sums its share and stores the sum, so the host can prove all of
// the data was read and the compiler cannot delete the loads.
__global__ void read_kernel(const float4* p, std::size_t n, float* sums) {
  const std::size_t start = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  float s = 0;
  for (std::size_t i = start; i < n; i += kTotalThreads) {
    const float4 v = p[i];
    s += v.x + v.y + v.z + v.w;
  }
  sums[start] = s;
}

struct Stats {
  double median, min, max;
  std::vector<double> samples;
};

Stats summarize(std::vector<double> v) {
  Stats s;
  s.samples = v;
  std::sort(v.begin(), v.end());
  const std::size_t m = v.size() / 2;
  s.median = v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
  s.min = v.front();
  s.max = v.back();
  return s;
}

// GB/s (1e9 bytes) over kRuns timed runs, after one untimed warm-up run.
template <typename F>
Stats measure(double bytes_per_pass, F pass) {
  std::vector<double> gbps;
  for (int r = -1; r < kRuns; ++r) {
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < kPassesPerRun; ++k) pass();
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
    if (r >= 0) gbps.push_back(bytes_per_pass * kPassesPerRun / dt.count() / 1e9);
  }
  return summarize(std::move(gbps));
}

std::string env(const char* name) {
  const char* v = std::getenv(name);
  std::string out;
  for (const char* c = v ? v : "unknown"; *c; ++c)
    if (*c != '"' && *c != '\\' && static_cast<unsigned char>(*c) >= 0x20) out += *c;
  return out;
}

void write_stats(std::FILE* f, const char* name, const Stats& s, const char* tail) {
  std::fprintf(f, "    \"%s\": {\"median\": %.3f, \"min\": %.3f, \"max\": %.3f, \"samples\": [",
               name, s.median, s.min, s.max);
  for (std::size_t i = 0; i < s.samples.size(); ++i)
    std::fprintf(f, "%s%.3f", i ? ", " : "", s.samples[i]);
  std::fprintf(f, "]}%s\n", tail);
}

int run(const char* path) {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

  const std::size_t n = kBytes / sizeof(float4);
  DeviceBuffer<float4> a(n), b(n);
  DeviceBuffer<float> sums(kTotalThreads);
  fill_kernel<<<kBlocks, kThreads>>>(a.get(), n);
  CUDA_CHECK(cudaGetLastError());

  const Stats read = measure(double(kBytes), [&] {
    read_kernel<<<kBlocks, kThreads>>>(a.get(), n, sums.get());
    CUDA_CHECK(cudaGetLastError());
  });
  std::vector<float> host(kTotalThreads);
  sums.download(host.data());
  double total = 0;
  for (float s : host) total += s;
  if (total != double(kBytes / sizeof(float))) {
    std::fprintf(stderr, "FAIL: read kernel summed %.0f, expected %zu\n", total,
                 kBytes / sizeof(float));
    return 1;
  }

  // A copy reads and writes every byte, so it moves twice the buffer size.
  const Stats copy = measure(2.0 * kBytes, [&] {
    CUDA_CHECK(cudaMemcpyAsync(b.get(), a.get(), kBytes, cudaMemcpyDeviceToDevice));
  });

  std::printf("%s  read %.1f GB/s [%.1f, %.1f]  copy (read+write) %.1f GB/s [%.1f, %.1f]\n",
              prop.name, read.median, read.min, read.max, copy.median, copy.min, copy.max);

  if (path) {
    std::FILE* f = std::fopen(path, "w");
    if (!f) {
      std::fprintf(stderr, "FAIL: cannot write %s\n", path);
      return 1;
    }
    std::fprintf(f, "{\n  \"benchmark\": \"memory_bandwidth\",\n");
    std::fprintf(f, "  \"commit\": \"%s\",\n", env("PAGEDLLM_COMMIT").c_str());
    std::fprintf(f, "  \"gpu\": \"%s\",\n", prop.name);
    std::fprintf(f, "  \"driver\": \"%s\",\n", env("PAGEDLLM_DRIVER").c_str());
    std::fprintf(f, "  \"ecc_enabled\": %s,\n", prop.ECCEnabled ? "true" : "false");
    std::fprintf(f, "  \"buffer_bytes\": %zu,\n  \"passes_per_run\": %d,\n  \"runs\": %d,\n",
                 kBytes, kPassesPerRun, kRuns);
    std::fprintf(f, "  \"unit\": \"GB/s (1e9 bytes)\",\n  \"results\": {\n");
    write_stats(f, "device_read", read, ",");
    write_stats(f, "device_copy_read_plus_write", copy, "");
    std::fprintf(f, "  }\n}\n");
    if (std::fclose(f) != 0) return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (pagedllm::cuda::device_count() == 0) {
    std::fprintf(stderr, "FAIL: no CUDA GPU found\n");
    return 1;
  }
  try {
    return run(argc > 1 ? argv[1] : nullptr);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
}
