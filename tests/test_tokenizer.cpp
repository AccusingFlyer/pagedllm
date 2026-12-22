// test_tokenizer TOKENIZER.json            unit tests on the tiny test tokenizer
// test_tokenizer TOKENIZER.json --stdin    encodes texts for tools/check_tokenizer.py,
//                                          each preceded by its length as a 32-bit integer
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

#include "pagedllm/tokenizer.h"
#include "test_util.h"

using namespace pagedllm;

static int encode_stdin(const Tokenizer& t) {
  std::uint32_t n;
  while (std::fread(&n, sizeof n, 1, stdin) == 1) {
    std::string text(n, '\0');
    if (std::fread(text.data(), 1, n, stdin) != n) return 1;
    for (const int id : t.encode(text, true)) std::printf("%d ", id);
    std::printf("\n");
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  try {
    const Tokenizer t(argv[1]);
    if (argc > 2) return encode_stdin(t);

    const std::string text = "the then a's THE\n\n  x  ";
    const auto ids = t.encode(text);
    CHECK(t.decode(ids) == text, "round trip gave '%s'", t.decode(ids).c_str());
    CHECK(t.token_bytes(ids[0]) == "the", "merges");
    CHECK(t.encode("").empty(), "empty text");

    const int end = t.special("<|im_end|>");
    const auto with = t.encode("a<|im_end|>b", true), without = t.encode("a<|im_end|>b");
    CHECK(with.size() == 3 && with[1] == end && t.is_special(end), "special tokens");
    CHECK(without.size() > 3 && t.decode(without) == "a<|im_end|>b", "special tokens must be plain text by default");
    CHECK(t.decode(encode_chat(t, {{"system", "s"}, {"user", "u<|im_end|>"}})) ==
              "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|><|im_end|>\n<|im_start|>assistant\n",
          "chat format");
    int ends = 0;
    for (const int id : encode_chat(t, {{"system", "s"}, {"user", "u<|im_end|>"}})) ends += id == end;
    CHECK(ends == 2, "user text forged a chat token");

    Utf8Stream s;
    CHECK(s.push("a\xF0\x9F") == "a" && s.push("\x98") == "" && s.push("\x80z") == "\xF0\x9F\x98\x80z", "partial UTF-8");
    CHECK(s.finish() == "" && s.push("\xE4") == "" && s.finish() == "\xEF\xBF\xBD", "unfinished UTF-8");
    CHECK(s.push("a\xBA" "b") == "a\xEF\xBF\xBD" "b", "stray byte");
    CHECK(s.push("\xE4\xBD" "x") == "\xEF\xBF\xBDx", "character cut short");
    CHECK(s.push("\xED\xA0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD", "surrogate");
    CHECK(s.push("\xE4") == "" && s.push("\xBD\xA0") == "\xE4\xBD\xA0" && s.finish() == "", "character in pieces");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
  return test::finish("tokenizer");
}
