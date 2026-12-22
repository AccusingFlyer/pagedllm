// pagedllm_calibrate MODEL_DIR TOKENS.safetensors [WINDOWS]
//
// Runs sample text through the FP16 model and writes how large each matrix
// input typically is to MODEL_DIR/pagedllm-importance.dat. INT4 quantization then
// spends its precision where it matters. TOKENS comes from tools/make_tokens.py;
// use training text, not the text you will measure perplexity on.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

#include "pagedllm/cuda_model.h"
#include "pagedllm/safetensors.h"

using namespace pagedllm;

static void run(const std::string& dir, const std::string& tokens_path, int windows) {
  const auto tokens = SafeTensors(tokens_path).at("tokens").to_i64();
  const int window = static_cast<int>(std::min<std::size_t>(512, ModelConfig::load(dir + "/config.json").max_positions));
  windows = std::min(windows, static_cast<int>(tokens.size() / window));
  if (windows < 1) throw std::invalid_argument("not enough text for one window");

  CudaModelOptions o;
  o.max_sequences = 64;
  o.max_rows = o.max_length = window;
  o.num_blocks = (window + o.block_size - 1) / o.block_size;
  CudaModel model(dir, o);

  // Windows are spread over the whole text for variety.
  std::vector<StepInput> steps(windows);
  const std::size_t stride = tokens.size() / windows;
  for (int w = 0; w < windows; ++w) {
    StepInput& in = steps[w];
    in.block_table.assign(static_cast<std::size_t>(o.max_sequences) * model.max_blocks(), -1);
    for (int b = 0; b < o.num_blocks; ++b) in.block_table[b] = b;
    for (int i = 0; i < window; ++i) {
      in.token.push_back(static_cast<int>(tokens[w * stride + i]));
      in.sequence.push_back(0);
      in.position.push_back(i);
      in.output_rows.push_back(i);
    }
  }
  const std::string out = dir + "/" + kImportanceFile;
  write_safetensors(out, model.calibrate(steps));
  std::printf("measured %d windows of %d tokens, wrote %s\n", windows, window, out.c_str());
}

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) {
    std::fprintf(stderr, "usage: %s MODEL_DIR TOKENS.safetensors [WINDOWS=64]\n", argv[0]);
    return 2;
  }
  try {
    if (cuda_device_count() == 0) throw std::runtime_error("no CUDA GPU found");
    run(argv[1], argv[2], argc > 3 ? std::stoi(argv[3]) : 64);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
