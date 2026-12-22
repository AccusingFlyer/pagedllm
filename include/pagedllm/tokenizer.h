#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pagedllm {

// Byte-level BPE tokenizer for Qwen2, read from Hugging Face's tokenizer.json.
//
// Text is split at special tokens, then into words by a fixed pattern, and each
// word's bytes are merged pair by pair in the order learned in training.
//
// Hugging Face first converts text to Unicode NFC. This does not: text typed or
// copied from almost anywhere is NFC already.
class Tokenizer {
 public:
  explicit Tokenizer(const std::string& path);

  // Special tokens such as <|im_end|> are recognized only if allow_special is
  // set. Leave it off for untrusted text, or users could forge chat turns.
  std::vector<int> encode(std::string_view text, bool allow_special = false) const;
  std::string decode(const std::vector<int>& ids) const;
  // The bytes of one token. May be part of a UTF-8 character. Empty for unknown IDs.
  std::string_view token_bytes(int id) const;
  bool is_special(int id) const;
  int special(const std::string& content) const;  // -1 if there is no such token

 private:
  struct Merge {
    int rank, id;
  };
  void encode_word(std::string_view word, std::vector<int>& out) const;
  void encode_plain(std::string_view text, std::vector<int>& out) const;

  std::vector<std::string> bytes_;  // by token ID
  std::vector<bool> special_;
  std::vector<std::pair<std::string, int>> specials_;
  int byte_id_[256];
  std::unordered_map<std::uint64_t, Merge> merges_;  // key: left ID << 32 | right ID
};

// Builds the ChatML prompt Qwen2.5 was trained on, from (role, content) pairs.
std::vector<int> encode_chat(const Tokenizer& t,
                             const std::vector<std::pair<std::string, std::string>>& messages);

// Collects token bytes and releases only whole UTF-8 characters. A model can
// produce bytes that are not valid UTF-8; those become U+FFFD.
class Utf8Stream {
 public:
  std::string push(std::string_view bytes);
  // Whatever is left at the end; an unfinished character becomes U+FFFD.
  std::string finish();

 private:
  std::string pending_;
};

}  // namespace pagedllm
