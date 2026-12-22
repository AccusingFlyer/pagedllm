// pagedllm MODEL_DIR PROMPT [MAX_NEW]
// Greedy generation on the CPU backend, printed as it is produced.
#include <cstdio>
#include <exception>
#include <string>

#include "pagedllm/cpu_model.h"
#include "pagedllm/cpu_ops.h"
#include "pagedllm/tokenizer.h"

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) {
    std::fprintf(stderr, "usage: %s MODEL_DIR PROMPT [MAX_NEW=64]\n", argv[0]);
    return 2;
  }
  try {
    const std::string dir = argv[1];
    const pagedllm::Tokenizer tokenizer(dir + "/tokenizer.json");
    const auto prompt = pagedllm::encode_chat(tokenizer, {{"user", argv[2]}});
    const int max_new = argc > 3 ? std::stoi(argv[3]) : 64;
    const auto model = pagedllm::CpuModel::load(dir);
    const int end = tokenizer.special("<|im_end|>");

    pagedllm::CpuKvCache cache;
    pagedllm::Utf8Stream text;
    std::vector<std::int64_t> next(prompt.begin(), prompt.end());
    for (int i = 0; i < max_new; ++i) {
      const auto logits = model.forward(next, cache, true);
      const int token = static_cast<int>(pagedllm::cpu::argmax(logits.data(), logits.size()));
      if (token == end) break;
      std::fputs(text.push(tokenizer.token_bytes(token)).c_str(), stdout);
      std::fflush(stdout);
      next = {token};
    }
    std::printf("%s\n", text.finish().c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
