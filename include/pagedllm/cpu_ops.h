#pragma once
// Reference math in plain C++. Every CUDA kernel is tested against these.
// Matrices are row-major: x[n, d] is n rows of d values.
#include <cstddef>
#include <cstdint>

namespace pagedllm::cpu {

// y[i] = a * x[i] + y[i]
void axpy(float a, const float* x, float* y, std::size_t n);

float dot(const float* a, const float* b, std::size_t n);

// y[n, out] = x[n, in] * w[out, in]^T + bias[out]. bias may be null.
void linear(const float* x, std::size_t n, std::size_t in, const float* w, const float* bias,
            std::size_t out, float* y);

// The same with INT4 weights, in the format described in quantize.h.
void linear_int4(const float* x, std::size_t n, std::size_t in, const std::uint32_t* w,
                 const std::uint16_t* params, const float* bias, std::size_t out, float* y);

// Each row of x[n, d] is divided by its root mean square, then scaled by weight[d].
void rms_norm(const float* x, std::size_t n, std::size_t d, const float* weight, float eps,
              float* y);

// Rotary position embedding, in place, on x[n, heads, head_dim]. Row t is at
// position start + t. Value i is paired with i + head_dim/2 and the pair is
// rotated by position / theta^(2i/head_dim).
void rope(float* x, std::size_t n, std::size_t heads, std::size_t head_dim, std::size_t start,
          double theta);

// Causal grouped-query attention. q[n, heads, head_dim] holds the new positions;
// k and v [total, kv_heads, head_dim] hold every position so far, the new ones
// last. New position t sees positions 0 .. total - n + t.
void attention(const float* q, const float* k, const float* v, std::size_t n, std::size_t total,
               std::size_t heads, std::size_t kv_heads, std::size_t head_dim, float* out);

// h[i] = silu(gate[i]) * up[i], where silu(x) = x / (1 + e^-x)
void swiglu(const float* gate, const float* up, std::size_t n, float* h);

void softmax(float* x, std::size_t n);

// -log softmax(x)[target]: how surprised the model is by the token `target`.
float negative_log_likelihood(const float* x, std::size_t n, std::size_t target);

// Index of the largest value; the lowest index wins ties.
std::size_t argmax(const float* x, std::size_t n);

// Draws an index from softmax(x / temperature). Temperature 0 means argmax.
std::size_t sample(const float* x, std::size_t n, float temperature, std::uint64_t seed);

}  // namespace pagedllm::cpu
