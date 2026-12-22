#pragma once
#include <cstdint>
#include <vector>

namespace pagedllm {

// One forward pass over tokens from any mix of sequences. Rows of a sequence
// must be in position order. Every earlier position of that sequence must be in
// the KV pool already or appear earlier in the same step.
struct StepInput {
  std::vector<int> token, sequence, position;  // one entry per row
  std::vector<int> block_table;                // [max_sequences, max_blocks], unused entries -1
  std::vector<int> output_rows;                // rows whose next token is wanted
  std::vector<float> temperature;              // per output row; 0 = greedy
  std::vector<std::uint64_t> seed;             // per output row
};

}  // namespace pagedllm
