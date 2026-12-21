#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

#include "pagedllm/cpu_ops.h"
#include "pagedllm/cuda_ops.h"
#include "pagedllm/cuda_util.h"
#include "test_util.h"

using pagedllm::cuda::DeviceBuffer;

static void test_axpy(std::size_t n) {
  std::mt19937 rng(static_cast<unsigned>(n));
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
  // One extra element past n catches out-of-range writes.
  std::vector<float> x(n + 1), y(n + 1);
  for (auto& v : x) v = dist(rng);
  for (auto& v : y) v = dist(rng);
  const float a = 1.7f;

  DeviceBuffer<float> dx(n + 1), dy(n + 1);
  dx.upload(x.data());
  dy.upload(y.data());
  pagedllm::cuda::axpy(a, dx.get(), dy.get(), n);
  std::vector<float> got(n + 1);
  dy.download(got.data());

  std::vector<float> want = y;
  pagedllm::cpu::axpy(a, x.data(), want.data(), n);

  // The GPU fuses a*x+y into one rounding and the CPU may round twice, so
  // results may differ by about one rounding of a*x (|a*x| <= 17).
  float worst = 0;
  std::size_t bad = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const float err = std::fabs(got[i] - want[i]);
    if (!(err <= 4e-6f)) ++bad;  // written so NaN counts as bad
    if (err > worst) worst = err;
  }
  CHECK(bad == 0, "n=%zu: %zu mismatches, worst %g", n, bad, worst);
  CHECK(got[n] == y[n], "n=%zu wrote past the end", n);
  std::printf("axpy n=%zu max abs error vs CPU: %g\n", n, worst);
}

int main() {
  if (pagedllm::cuda::device_count() == 0) {
    const char* req = std::getenv("PAGEDLLM_REQUIRE_GPU");
    const bool required = req && std::strcmp(req, "1") == 0;
    std::fprintf(stderr, "%s: no CUDA GPU found\n", required ? "FAIL" : "SKIP");
    return required ? 1 : 77;
  }
  try {
    for (std::size_t n : {0, 1, 255, 256, 257, 1000003}) test_axpy(n);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
  return test::finish("cuda_ops");
}
