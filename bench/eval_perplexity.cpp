// eval_perplexity MODEL_DIR TOKENS.safetensors PRECISION WINDOWS [OUT.json] [TENSOR_CORE_ROWS]
//
// Perplexity = exp(average negative log likelihood per token); lower is better.
// The text is cut into separate windows of 1024 tokens, and every token after
// the first of each window is scored. TOKENS comes from tools/make_tokens.py.
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>

#include "bench_util.h"
#include "pagedllm/cuda_model.h"
#include "pagedllm/safetensors.h"

using namespace pagedllm;

static int run(int argc, char** argv) {
  const int window =
      static_cast<int>(std::min<std::size_t>(1024, ModelConfig::load(std::string(argv[1]) + "/config.json").max_positions));
  const auto tokens = SafeTensors(argv[2]).at("tokens").to_i64();
  const std::string precision = argv[3];
  const int windows = std::min(std::stoi(argv[4]), static_cast<int>(tokens.size() / window));
  if (windows < 1) throw std::invalid_argument("not enough text for one window");

  CudaModelOptions o;
  o.max_sequences = 64;  // logits rows computed at a time
  o.max_rows = o.max_length = window;
  o.num_blocks = window / o.block_size;
  o.precision = parse_precision(precision);
  o.tensor_core_rows = argc > 6 ? std::stoi(argv[6]) : 0;
  CudaModel model(argv[1], o);

  StepInput in;
  in.block_table.assign(static_cast<std::size_t>(o.max_sequences) * model.max_blocks(), -1);
  for (int b = 0; b < o.num_blocks; ++b) in.block_table[b] = b;
  for (int i = 0; i < window; ++i) {
    in.sequence.push_back(0);
    in.position.push_back(i);
    if (i + 1 < window) in.output_rows.push_back(i);
  }
  double sum = 0;
  std::size_t count = 0;
  for (int w = 0; w < windows; ++w) {
    const auto at = tokens.begin() + std::ptrdiff_t(w) * window;
    in.token.assign(at, at + window);
    for (const float v : model.nll(in, {in.token.begin() + 1, in.token.end()})) {
      if (!std::isfinite(v)) throw std::runtime_error("NaN or infinite loss");
      sum += v;
      ++count;
    }
  }
  const double ppl = std::exp(sum / double(count));
  std::printf("%s%s: perplexity %.4f over %zu tokens, weights %.3f GB\n", precision.c_str(), model.calibrated() ? " (calibrated)" : "", ppl, count, double(model.weight_bytes()) / 1e9);
  if (argc > 5) {
    std::string name = argv[1];
    name = name.substr(name.find_last_of('/', name.size() - 2) + 1);
    std::FILE* f = bench::open_output(argv[5]);
    std::fprintf(f,
                 "{\n  \"benchmark\": \"perplexity\",\n  \"commit\": \"%s\",\n  \"gpu\": \"%s\",\n  \"driver\": \"%s\",\n"
                 "  \"model\": \"%s\",\n  \"precision\": \"%s\",\n  \"calibrated\": %s,\n  \"tensor_core_rows\": %d,\n  \"dataset\": \"wikitext-2-raw-v1 test\",\n"
                 "  \"window\": %d,\n  \"windows\": %d,\n  \"scored_tokens\": %zu,\n  \"perplexity\": %.6f,\n  \"weight_bytes\": %zu\n}\n",
                 bench::env("PAGEDLLM_COMMIT").c_str(), model.device_name().c_str(), bench::env("PAGEDLLM_DRIVER").c_str(), name.c_str(),
                 precision.c_str(), model.calibrated() ? "true" : "false", o.tensor_core_rows, window, windows, count, ppl, model.weight_bytes());
    std::fclose(f);
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 5 || argc > 7) {
    std::fprintf(stderr, "usage: %s MODEL_DIR TOKENS.safetensors PRECISION WINDOWS [OUT.json] [TENSOR_CORE_ROWS]\n", argv[0]);
    return 2;
  }
  try {
    if (cuda_device_count() == 0) throw std::runtime_error("no CUDA GPU found");
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
