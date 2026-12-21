#include "pagedllm/cuda_ops.h"
#include "pagedllm/cuda_util.h"

namespace pagedllm::cuda {
namespace {

constexpr int kThreadsPerBlock = 256;

__global__ void axpy_kernel(float a, const float* __restrict__ x, float* __restrict__ y,
                            std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

}  // namespace

void axpy(float a, const float* x, float* y, std::size_t n) {
  if (n == 0) return;
  const auto blocks = static_cast<unsigned>((n + kThreadsPerBlock - 1) / kThreadsPerBlock);
  axpy_kernel<<<blocks, kThreadsPerBlock>>>(a, x, y, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace pagedllm::cuda
