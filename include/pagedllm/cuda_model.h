#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "pagedllm/config.h"

namespace pagedllm {

int cuda_device_count();  // 0 without a GPU or driver

struct CudaModelOptions {
  int max_sequences = 1;   // sequences that can hold KV blocks at once
  int max_rows = 512;      // tokens processed in one step, over all sequences
  int max_length = 4096;   // longest sequence, prompt plus output
  int block_size = 16;     // positions per KV block
  int num_blocks = 256;    // KV blocks in the pool, shared by all sequences
};

// One forward pass over tokens from any mix of sequences. Rows of a sequence
// must be in position order. Every earlier position of that sequence must be in
// the KV pool already or appear earlier in the same step.
struct StepInput {
  std::vector<int> token, sequence, position;  // one entry per row
  std::vector<int> block_table;                // [max_sequences, max_blocks()], unused entries -1
  std::vector<int> output_rows;                // rows whose next token is wanted
  std::vector<float> temperature;              // per output row; 0 = greedy
  std::vector<std::uint64_t> seed;             // per output row
};

// Qwen2 on the GPU with FP16 weights and a paged FP16 KV cache. Deciding which
// blocks belong to which sequence is the caller's job.
class CudaModel {
 public:
  CudaModel(const std::string& dir, const CudaModelOptions& options);
  ~CudaModel();

  // Next token for each output row. Throws if the logits contain NaN or infinity.
  std::vector<int> step(const StepInput& in);
  // Logits [output_rows, vocab] instead of tokens; temperature and seed are ignored.
  std::vector<float> logits(const StepInput& in);

  const ModelConfig& config() const;
  const CudaModelOptions& options() const;
  int max_blocks() const;  // KV blocks needed by a sequence of max_length
  std::size_t weight_bytes() const;
  std::size_t kv_bytes() const;

  // Kernel timing. While on, step() waits for the GPU and is a little slower.
  void set_profiling(bool on);
  std::map<std::string, double> profile_ms() const;  // total since profiling was turned on

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pagedllm
