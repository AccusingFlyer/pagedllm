#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "pagedllm/config.h"
#include "pagedllm/step.h"

namespace pagedllm {

int cuda_device_count();  // 0 without a GPU or driver

enum class Precision {
  FP16,     // every matrix in FP16
  INT4,     // layers in INT4; embedding and output layer in FP16
  INT4_ALL  // embedding and output layer in INT4 too
};
Precision parse_precision(const std::string& name);  // "fp16", "int4" or "int4-all"
const char* precision_name(Precision p);

struct CudaModelOptions {
  int max_sequences = 1;   // sequences that can hold KV blocks at once
  int max_rows = 512;      // tokens processed in one step, over all sequences
  int max_length = 4096;   // longest sequence, prompt plus output
  int block_size = 16;     // positions per KV block
  int num_blocks = 256;    // KV blocks in the pool, shared by all sequences
  Precision precision = Precision::FP16;
  // Which matmul kernels to use:
  //    0  regular cores only. Batched output is then identical to
  //       single-request output.
  //   -1  time every kernel at load and use the fastest for each matrix and row
  //       count, tensor cores included. Kernels round differently, so output can
  //       differ slightly with batch size.
  //   >0  tensor cores for steps with at least this many rows, without timing.
  int tensor_core_rows = 0;
};

// Where calibrate() results belong inside a model folder. If the file is there,
// INT4 quantization uses it (see quantize_int4). It is a safetensors file, but
// must not be named like one: other engines load every *.safetensors file in a
// model folder as weights.
constexpr char kImportanceFile[] = "pagedllm-importance.dat";

// Qwen2 on the GPU with FP16 or INT4 weights and a paged FP16 KV cache. Deciding which
// blocks belong to which sequence is the caller's job.
class CudaModel {
 public:
  CudaModel(const std::string& dir, const CudaModelOptions& options);
  ~CudaModel();

  // Next token for each output row. Throws if the logits contain NaN or infinity.
  std::vector<int> step(const StepInput& in);
  // Logits [output_rows, vocab] instead of tokens; temperature and seed are ignored.
  std::vector<float> logits(const StepInput& in);

  // Negative log likelihood of target[i] as the token after output_rows[i], for perplexity.
  std::vector<float> nll(const StepInput& in, const std::vector<int>& target);

  const ModelConfig& config() const;
  const CudaModelOptions& options() const;
  int max_blocks() const;  // KV blocks needed by a sequence of max_length
  std::size_t weight_bytes() const;
  std::size_t kv_bytes() const;
  std::size_t decode_bytes() const;         // weights read from memory to produce one token
  std::size_t device_bytes_in_use() const;  // all GPU memory in use, by any process
  std::string device_name() const;

  // The kernel chosen for each matrix size and row count, as text.
  std::string tuning() const;
  bool calibrated() const;  // INT4 weights were quantized with measured importance

  // Measures the mean square of every matrix input over the given steps, by
  // matrix name. Run it at FP16 on ordinary text.
  std::map<std::string, std::vector<float>> calibrate(const std::vector<StepInput>& steps);

  // Kernel timing. While on, step() waits for the GPU and is a little slower.
  void set_profiling(bool on);
  std::map<std::string, double> profile_ms() const;  // total since profiling was turned on

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pagedllm
