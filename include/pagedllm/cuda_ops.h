#pragma once
// CUDA versions of the functions in cpu_ops.h.
//
// Weights and the KV cache are FP16. Activations are FP32, so sums never
// overflow FP16's 65504 limit. Pointers are device pointers. Calls return once
// the kernel is queued; synchronize before reading results or a timer.
//
// n is the number of rows (tokens). Rows may belong to different sequences:
// only rope and attention look at which sequence and position a row has.
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace pagedllm::cuda {

void axpy(float a, const float* x, float* y, std::size_t n);

// y[n, d]: rows of table[vocab, d] picked by tokens[n].
void embed(const int* tokens, int n, const half* table, int d, float* y);

// y[n, d]: rows of x picked by index[n].
void gather_rows(const float* x, const int* index, int n, int d, float* y);

// y[n, out] = x[n, in] * w[out, in]^T + bias[out]. bias may be null.
// in must be a multiple of 4.
void linear(const float* x, int n, int in, const half* w, const float* bias, int out, float* y);

// The same with INT4 weights in the format of quantize.h. in must be a multiple
// of 32. factored selects a one-row kernel with less arithmetic, which rounds
// differently from the many-row kernel.
void linear_int4(const float* x, int n, int in, const std::uint32_t* w, const half2* params,
                 const float* bias, int out, float* y, bool factored = false);
void embed_int4(const int* tokens, int n, const std::uint32_t* w, const half2* params, int d, float* y);

// The same two products on tensor cores, meant for many rows at once. The
// result is slightly less accurate because x is rounded to FP16. shape picks how
// work is divided (0 to 5, see tensor_core.cu); -1 chooses by row count.
struct TensorCoreScratch {
  half* x;      // [n rounded up to a multiple of 64, in]
  float* peak;  // [n]
};
bool tensor_core_shape_ok(int in, int out);  // both must be multiples of 32
void linear_tensor_core(const float* x, int n, int in, const half* w, const float* bias, int out,
                        const TensorCoreScratch& scratch, float* y, int shape = -1);
void linear_int4_tensor_core(const float* x, int n, int in, const std::uint32_t* w, const half2* params,
                             const float* bias, int out, const TensorCoreScratch& scratch, float* y,
                             int shape = -1);

// sum[i] += x[r, i]^2 over the n rows. Used to measure input importance for INT4.
void add_squares(const float* x, int n, int in, float* sum);

// x += add, then y = rms_norm(x). One kernel for both, because launching a
// kernel costs several microseconds and there are hundreds per token. add may be
// null.
void add_rms_norm(float* x, const float* add, int n, int d, const float* weight, float eps, float* y);

void swiglu(const float* gate, const float* up, std::size_t n, float* h);

// Rotates x[n, heads, head_dim] in place. table[max_len, head_dim / 2, 2] holds
// the cosine and sine for every position, computed on the host in FP64.
void rope(float* x, int n, int heads, int head_dim, const int* position, const float* table);

// Applies rope to k[n, kv_heads, head_dim], then writes k and v to rows slot[n]
// of the KV pools as FP16.
void kv_store(const float* k, const float* v, int n, int kv_heads, int head_dim, const int* position,
              const float* table, const int* slot, half* k_pool, half* v_pool);

// Paged causal grouped-query attention.
//   q[n, heads, head_dim]
//   k_pool, v_pool[blocks * block_size, kv_heads, head_dim]
//   block_table[sequences, max_blocks]: pool block holding each block of positions
//   sequence[n], position[n]: owner and position of each row
// Row r sees positions 0 .. position[r] of its own sequence.
struct PagedKv {
  const half* k_pool;
  const half* v_pool;
  const int* block_table;
  int max_blocks;  // row length of block_table
  int block_size;  // positions per block
};
//
// attention() chooses between two kernels: one block per query head, which is
// faster for a few rows, and one block per group of query heads that share a
// key/value head, which loads each key and value once.
void attention(const float* q, int n, int heads, int kv_heads, int head_dim, const PagedKv& kv,
               const int* sequence, const int* position, float* out);
void attention_per_head(const float* q, int n, int heads, int kv_heads, int head_dim, const PagedKv& kv,
                        const int* sequence, const int* position, float* out);
void attention_grouped(const float* q, int n, int heads, int kv_heads, int head_dim, const PagedKv& kv,
                       const int* sequence, const int* position, float* out);

// Picks a token for each row of logits[n, vocab]. Temperature 0 takes the
// largest logit (lowest index on ties). Otherwise it samples from
// softmax(logits / temperature) using seed. Writes -1 if a row has NaN or infinity.
void sample(const float* logits, int n, int vocab, const float* temperature,
            const std::uint64_t* seed, int* token);

// nll[r] = -log softmax(logits[r])[target[r]]
void negative_log_likelihood(const float* logits, int n, int vocab, const int* target, float* nll);

}  // namespace pagedllm::cuda
