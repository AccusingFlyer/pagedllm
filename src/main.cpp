// pagedllm MODEL_DIR TOKEN_IDS [MAX_NEW] [EOS]
// Greedy generation on the CPU backend. TOKEN_IDS is comma separated; new token
// IDs are printed the same way. There is no tokenizer yet.
#include <cstdio>
#include <exception>
#include <sstream>
#include <string>

#include "pagedllm/cpu_model.h"

int main(int argc, char** argv) {
  if (argc < 3 || argc > 5) {
    std::fprintf(stderr, "usage: %s MODEL_DIR TOKEN_IDS [MAX_NEW=32] [EOS=-1]\n", argv[0]);
    return 2;
  }
  try {
    std::vector<std::int64_t> prompt;
    std::stringstream ids(argv[2]);
    for (std::string id; std::getline(ids, id, ',');) prompt.push_back(std::stoll(id));
    const std::size_t max_new = argc > 3 ? std::stoul(argv[3]) : 32;
    const std::int64_t eos = argc > 4 ? std::stoll(argv[4]) : -1;
    const auto model = pagedllm::CpuModel::load(argv[1]);
    const auto out = model.generate(prompt, max_new, eos);
    for (std::size_t i = 0; i < out.size(); ++i)
      std::printf("%s%lld", i ? "," : "", static_cast<long long>(out[i]));
    std::printf("\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
