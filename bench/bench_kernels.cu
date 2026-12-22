// Times the matmul and attention kernels alone, at sizes from Qwen2.5-1.5B.
// Usage: bench_kernels [output.json]
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "bench_util.h"
#include "pagedllm/cuda_ops.h"
#include "pagedllm/cuda_util.h"

using namespace pagedllm;
using cuda::DeviceBuffer;

namespace {

constexpr int kRuns = 10;

// Milliseconds per call. Each run repeats the call for at least ~5 ms.
std::vector<double> measure(const std::function<void()>& call) {
  const auto timed = [&](int calls) {
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) call();
    CUDA_CHECK(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  timed(3);  // warm-up
  int calls = 1;
  while (calls < 1024 && timed(calls) < 5) calls *= 2;
  std::vector<double> ms;
  for (int r = 0; r < kRuns; ++r) ms.push_back(timed(calls) / calls);
  return ms;
}

DeviceBuffer<float> filled(std::size_t n, float v) {
  DeviceBuffer<float> b(n);
  b.upload(std::vector<float>(n, v).data());
  return b;
}

int run(const char* path) {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::string rows;
  const auto add = [&](const char* kernel, const char* shape, int n, const std::vector<double>& ms, double flops, double bytes) {
    const bench::Stats s = bench::summarize(ms);
    std::printf("%-22s %-18s n=%-4d %9.4f ms  %8.1f GFLOP/s  %7.1f GB/s of weights or KV\n", kernel, shape, n, s.median,
                flops / s.median / 1e6, bytes / s.median / 1e6);
    char line[512];
    std::snprintf(line, sizeof line,
                  "%s    {\"kernel\": \"%s\", \"shape\": \"%s\", \"rows\": %d, \"ms\": %s, \"gflops\": %.1f, \"data_gb_per_s\": %.1f}",
                  rows.empty() ? "" : ",\n", kernel, shape, n, bench::json_stats(s).c_str(), flops / s.median / 1e6, bytes / s.median / 1e6);
    rows += line;
  };

  // The three kinds of matrix in a layer: MLP up, MLP down, and keys or values.
  // Tensor core kernels are timed in every shape that suits the row count.
  struct Size { int out, in; };
  const Size sizes[] = {{8960, 1536}, {1536, 8960}, {256, 1536}};
  const int max_n = 512, widest = 8960;
  const std::size_t most_weights = std::size_t(8960) * 1536;
  const auto x = filled(std::size_t(max_n) * widest, 0.5f);
  DeviceBuffer<float> y(std::size_t(max_n) * widest), peak(max_n);
  DeviceBuffer<half> scaled(std::size_t(max_n) * widest), fp16(most_weights);
  DeviceBuffer<half2> params(most_weights / 32);
  DeviceBuffer<std::uint32_t> codes(most_weights / 8);
  CUDA_CHECK(cudaMemset(fp16.get(), 0, fp16.size() * 2));
  CUDA_CHECK(cudaMemset(params.get(), 0, params.size() * 4));
  CUDA_CHECK(cudaMemset(codes.get(), 0x88, codes.size() * 4));
  const cuda::TensorCoreScratch scratch{scaled.get(), peak.get()};
  const int shape_rows[] = {16, 32, 64, 64, 128, 256};  // rows per block, see tensor_core.cu
  for (const Size& size : sizes) {
    const int out = size.out, in = size.in;
    const double weights = double(in) * out;
    char name[32];
    std::snprintf(name, sizeof name, "%dx%d", out, in);
    for (const int n : {1, 2, 4, 8, 16, 32, 64, 128, 512}) {
      const double flops = 2 * n * weights, b16 = weights * 2, b4 = weights * 5 / 8;
      if (n <= 8) {
        add("fp16", name, n, measure([&] { cuda::linear(x.get(), n, in, fp16.get(), nullptr, out, y.get()); }), flops, b16);
        for (const bool factored : {false, true})
          add(factored ? "int4_factored" : "int4", name, n,
              measure([&] { cuda::linear_int4(x.get(), n, in, codes.get(), params.get(), nullptr, out, y.get(), factored); }), flops, b4);
      }
      for (int shape = 0; shape < 6; ++shape) {
        if (shape_rows[shape] > std::max(16, 2 * n) || shape_rows[shape] * 8 < n) continue;
        char kernel[32];
        std::snprintf(kernel, sizeof kernel, "fp16_tensor_core_%d", shape);
        add(kernel, name, n, measure([&] { cuda::linear_tensor_core(x.get(), n, in, fp16.get(), nullptr, out, scratch, y.get(), shape); }), flops, b16);
        std::snprintf(kernel, sizeof kernel, "int4_tensor_core_%d", shape);
        add(kernel, name, n, measure([&] { cuda::linear_int4_tensor_core(x.get(), n, in, codes.get(), params.get(), nullptr, out, scratch, y.get(), shape); }), flops, b4);
      }
    }
  }

  // Attention with every row at the end of its own sequence, as in decoding.
  const int heads = 12, kv_heads = 2, head_dim = 128, block_size = 16, max_rows = 64, max_len = 2048;
  const int blocks = max_len / block_size;
  const std::size_t pool = std::size_t(max_rows) * max_len * kv_heads * head_dim;
  DeviceBuffer<half> k(pool), v(pool);
  CUDA_CHECK(cudaMemset(k.get(), 0, pool * 2));
  CUDA_CHECK(cudaMemset(v.get(), 0, pool * 2));
  DeviceBuffer<int> table(std::size_t(max_rows) * blocks), sequence(max_rows), position(max_rows);
  std::vector<int> t(table.size()), s(max_rows);
  for (std::size_t i = 0; i < t.size(); ++i) t[i] = int(t.size() - 1 - i);
  for (int i = 0; i < max_rows; ++i) s[i] = i;
  table.upload(t.data());
  sequence.upload(s.data());
  for (const int length : {128, 1024}) {
    position.upload(std::vector<int>(max_rows, length - 1).data());
    for (const int n : {1, 4, 8, 16, 64}) {
      char shape[32];
      std::snprintf(shape, sizeof shape, "length %d", length);
      const double kv_values = double(n) * length * kv_heads * head_dim * 2;
      add("attention_per_head", shape, n,
          measure([&] {
            cuda::attention_per_head(x.get(), n, heads, kv_heads, head_dim, {k.get(), v.get(), table.get(), blocks, block_size},
                            sequence.get(), position.get(), y.get());
          }),
          double(n) * heads * length * head_dim * 4, kv_values * 2);
      add("attention_grouped", shape, n,
          measure([&] {
            cuda::attention_grouped(x.get(), n, heads, kv_heads, head_dim, {k.get(), v.get(), table.get(), blocks, block_size},
                                    sequence.get(), position.get(), y.get());
          }),
          double(n) * heads * length * head_dim * 4, kv_values * 2);
    }
  }

  if (path) {
    std::FILE* f = bench::open_output(path);
    std::fprintf(f, "{\n  \"benchmark\": \"kernels\",\n  \"commit\": \"%s\",\n  \"gpu\": \"%s\",\n  \"driver\": \"%s\",\n  \"runs\": %d,\n  \"results\": [\n%s\n  ]\n}\n",
                 bench::env("PAGEDLLM_COMMIT").c_str(), prop.name, bench::env("PAGEDLLM_DRIVER").c_str(), kRuns, rows.c_str());
    std::fclose(f);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (cuda::device_count() == 0) {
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
