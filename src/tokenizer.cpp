#include "pagedllm/tokenizer.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <queue>
#include <sstream>
#include <stdexcept>

#include "pagedllm/json.h"

namespace pagedllm {
namespace {

struct Range {
  std::uint32_t first, last;
};
#include "unicode_tables.inc"

template <std::size_t N>
bool in_ranges(const Range (&table)[N], std::uint32_t c) {
  const Range* r = std::lower_bound(table, table + N, c, [](const Range& a, std::uint32_t v) { return a.last < v; });
  return r != table + N && r->first <= c;
}

struct Char {
  std::uint32_t code;
  int length;  // bytes
};

// Decodes the character at `at`. An invalid byte is treated as one symbol.
Char decode_at(std::string_view s, std::size_t at) {
  const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(s[i]); };
  const unsigned char b = byte(at);
  if (b < 0x80) return {b, 1};
  const int n = b >= 0xF0 && b < 0xF5 ? 4 : b >= 0xE0 && b < 0xF0 ? 3 : b >= 0xC2 && b < 0xE0 ? 2 : 0;
  if (n == 0 || at + n > s.size()) return {0xFFFD, 1};
  std::uint32_t c = b & (0x7F >> n);
  for (int i = 1; i < n; ++i) {
    if ((byte(at + i) & 0xC0) != 0x80) return {0xFFFD, 1};
    c = c << 6 | (byte(at + i) & 0x3F);
  }
  return {c, n};
}

bool is_letter(std::uint32_t c) {
  return c < 0x80 ? (c | 32) >= 'a' && (c | 32) <= 'z' : in_ranges(kLetters, c);
}
bool is_number(std::uint32_t c) { return c < 0x80 ? c >= '0' && c <= '9' : in_ranges(kNumbers, c); }
bool is_space(std::uint32_t c) {
  return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_newline(std::uint32_t c) { return c == '\r' || c == '\n'; }
bool is_symbol(std::uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); }

// Length in bytes of the next word. Hand-written equivalent of Qwen2's pattern;
// the first alternative that matches wins:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   [^\r\n\p{L}\p{N}]?\p{L}+
//   \p{N}
//   ' '?[^\s\p{L}\p{N}]+[\r\n]*
//   \s*[\r\n]+
//   \s+(?!\S)
//   \s+
std::size_t next_word(std::string_view s) {
  const Char first = decode_at(s, 0);
  const std::size_t after = first.length;
  const auto run = [&](std::size_t at, auto&& matches) {
    while (at < s.size()) {
      const Char c = decode_at(s, at);
      if (!matches(c.code)) break;
      at += c.length;
    }
    return at;
  };

  if (first.code == '\'' && s.size() > 1) {
    const auto lower = [&](std::size_t i) { return i < s.size() ? static_cast<char>(s[i] | 32) : '\0'; };
    const char a = lower(1), b = lower(2);
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    // Ignoring case, the long s (U+017F) also counts as an s.
    if (decode_at(s, 1).code == 0x17F) return 3;
  }
  if (is_letter(first.code)) return run(after, is_letter);
  if (is_number(first.code)) return after;
  if (!is_newline(first.code) && after < s.size() && is_letter(decode_at(s, after).code)) return run(after, is_letter);

  const std::size_t symbols = first.code == ' ' ? after : 0;
  const std::size_t symbols_end = run(symbols, is_symbol);
  if (symbols_end > symbols) return run(symbols_end, is_newline);

  // Only whitespace is left. Up to and including the last newline, if any.
  std::size_t end = 0, last_newline = 0, last_start = 0;
  while (end < s.size()) {
    const Char c = decode_at(s, end);
    if (!is_space(c.code)) break;
    last_start = end;
    end += c.length;
    if (is_newline(c.code)) last_newline = end;
  }
  if (last_newline) return last_newline;
  // Leave one space for the following word, unless there is only one.
  if (end < s.size() && last_start > 0) return last_start;
  return end;
}

// GPT-2's reversible mapping: printable bytes stand for themselves, the rest
// for code points from U+0100 up. Returns code point -> byte.
std::unordered_map<std::uint32_t, unsigned char> byte_alphabet() {
  std::unordered_map<std::uint32_t, unsigned char> out;
  std::uint32_t next = 256;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    out[printable ? static_cast<std::uint32_t>(b) : next++] = static_cast<unsigned char>(b);
  }
  return out;
}

std::uint64_t pair_key(int a, int b) {
  return static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32 | static_cast<std::uint32_t>(b);
}

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const Json j = Json::parse(text);
  const Json& model = j.at("model");
  if (model.at("type").string() != "BPE") throw std::runtime_error("tokenizer is not BPE");

  const auto alphabet = byte_alphabet();
  const auto to_bytes = [&](const std::string& s) {
    std::string out;
    for (std::size_t i = 0; i < s.size();) {
      const Char c = decode_at(s, i);
      out += static_cast<char>(alphabet.at(c.code));
      i += c.length;
    }
    return out;
  };
  const auto put = [&](std::int64_t id, std::string bytes, bool special) {
    if (id < 0 || id > 10'000'000) throw std::runtime_error("bad token ID in " + path);
    const auto i = static_cast<std::size_t>(id);
    if (i >= bytes_.size()) {
      bytes_.resize(i + 1);
      special_.resize(i + 1);
    }
    bytes_[i] = std::move(bytes);
    special_[i] = special;
  };

  std::unordered_map<std::string, int> ids;
  for (const auto& [token, id] : model.at("vocab").object()) {
    const std::string bytes = to_bytes(token);
    ids[bytes] = static_cast<int>(id.integer());
    put(id.integer(), bytes, false);
  }
  for (int b = 0; b < 256; ++b) {
    const auto it = ids.find(std::string(1, static_cast<char>(b)));
    byte_id_[b] = it == ids.end() ? -1 : it->second;
  }
  int rank = 0;
  for (const Json& m : model.at("merges").array()) {
    std::string left, right;
    if (m.type() == Json::Type::Array) {
      left = m.array().at(0).string();
      right = m.array().at(1).string();
    } else {
      const std::string& s = m.string();
      const std::size_t space = s.find(' ');
      left = s.substr(0, space);
      right = s.substr(space + 1);
    }
    left = to_bytes(left);
    right = to_bytes(right);
    merges_.emplace(pair_key(ids.at(left), ids.at(right)), Merge{rank++, ids.at(left + right)});
  }
  for (const Json& t : j.at("added_tokens").array()) {
    const std::string& content = t.at("content").string();
    put(t.at("id").integer(), content, t.at("special").boolean());
    specials_.emplace_back(content, static_cast<int>(t.at("id").integer()));
  }
}

// Applies the lowest-ranked merge first, leftmost on ties. A heap of candidate
// pairs over a linked list keeps this fast even for one enormous word.
void Tokenizer::encode_word(std::string_view word, std::vector<int>& out) const {
  struct Node {
    int id, prev, next;
  };
  struct Candidate {
    int rank, left, left_id, right_id, id;
    bool operator<(const Candidate& o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
  };
  const int n = static_cast<int>(word.size());
  std::vector<Node> nodes(n);
  for (int i = 0; i < n; ++i) {
    const int id = byte_id_[static_cast<unsigned char>(word[i])];
    if (id < 0) throw std::runtime_error("tokenizer has no token for a byte");
    nodes[i] = {id, i - 1, i + 1 < n ? i + 1 : -1};
  }
  std::priority_queue<Candidate> queue;
  const auto consider = [&](int left) {
    if (left < 0 || nodes[left].next < 0) return;
    const int a = nodes[left].id, b = nodes[nodes[left].next].id;
    const auto it = merges_.find(pair_key(a, b));
    if (it != merges_.end()) queue.push({it->second.rank, left, a, b, it->second.id});
  };
  for (int i = 0; i + 1 < n; ++i) consider(i);
  while (!queue.empty()) {
    const Candidate c = queue.top();
    queue.pop();
    Node& left = nodes[c.left];
    // Skip pairs that an earlier merge has already changed.
    if (left.id != c.left_id || left.next < 0 || nodes[left.next].id != c.right_id) continue;
    Node& right = nodes[left.next];
    left.id = c.id;
    left.next = right.next;
    right.id = -1;
    if (left.next >= 0) nodes[left.next].prev = c.left;
    consider(left.prev);
    consider(c.left);
  }
  for (int i = 0; i >= 0 && n > 0; i = nodes[i].next) out.push_back(nodes[i].id);
}

void Tokenizer::encode_plain(std::string_view text, std::vector<int>& out) const {
  while (!text.empty()) {
    const std::size_t n = next_word(text);
    encode_word(text.substr(0, n), out);
    text.remove_prefix(n);
  }
}

std::vector<int> Tokenizer::encode(std::string_view text, bool allow_special) const {
  std::vector<int> out;
  while (allow_special) {
    std::size_t at = std::string_view::npos, length = 0;
    int id = -1;
    for (const auto& [content, token] : specials_) {
      const std::size_t p = text.find(content);
      if (p < at || (p == at && p != std::string_view::npos && content.size() > length)) {
        at = p;
        length = content.size();
        id = token;
      }
    }
    if (id < 0) break;
    encode_plain(text.substr(0, at), out);
    out.push_back(id);
    text.remove_prefix(at + length);
  }
  encode_plain(text, out);
  return out;
}

std::string_view Tokenizer::token_bytes(int id) const {
  return id >= 0 && static_cast<std::size_t>(id) < bytes_.size() ? std::string_view(bytes_[id]) : std::string_view();
}
bool Tokenizer::is_special(int id) const {
  return id >= 0 && static_cast<std::size_t>(id) < special_.size() && special_[id];
}
int Tokenizer::special(const std::string& content) const {
  for (const auto& [c, id] : specials_)
    if (c == content) return id;
  return -1;
}
std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string out;
  for (const int id : ids) out += token_bytes(id);
  return out;
}

std::vector<int> encode_chat(const Tokenizer& t, const std::vector<std::pair<std::string, std::string>>& messages) {
  const int start = t.special("<|im_start|>"), end = t.special("<|im_end|>");
  if (start < 0 || end < 0) throw std::runtime_error("this tokenizer has no chat tokens");
  std::vector<int> out;
  const auto text = [&](const std::string& s) {
    const auto ids = t.encode(s);
    out.insert(out.end(), ids.begin(), ids.end());
  };
  const auto turn = [&](const std::string& role, const std::string& content) {
    out.push_back(start);
    text(role + "\n" + content);
    out.push_back(end);
    text("\n");
  };
  // Qwen2.5's chat template adds this system message when there is none.
  if (messages.empty() || messages[0].first != "system")
    turn("system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.");
  for (const auto& [role, content] : messages) turn(role, content);
  out.push_back(start);
  text("assistant\n");
  return out;
}

std::string Utf8Stream::push(std::string_view bytes) {
  constexpr char kReplacement[] = "\xEF\xBF\xBD";  // U+FFFD
  pending_ += bytes;
  std::string out;
  std::size_t at = 0;
  while (at < pending_.size()) {
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(pending_[at + i]); };
    const unsigned char lead = byte(0);
    const std::size_t length = lead < 0x80 ? 1 : lead >= 0xC2 && lead < 0xE0 ? 2 : lead >= 0xE0 && lead < 0xF0 ? 3
                               : lead >= 0xF0 && lead < 0xF5 ? 4 : 0;
    // How many bytes so far could belong to a valid character? The second byte
    // has a narrower range after some lead bytes, which rules out overlong
    // forms, surrogates and values above U+10FFFF.
    std::size_t good = length ? 1 : 0;
    while (good > 0 && good < length && at + good < pending_.size()) {
      unsigned char low = 0x80, high = 0xBF;
      if (good == 1) {
        if (lead == 0xE0) low = 0xA0;
        if (lead == 0xED) high = 0x9F;
        if (lead == 0xF0) low = 0x90;
        if (lead == 0xF4) high = 0x8F;
      }
      if (byte(good) < low || byte(good) > high) break;
      ++good;
    }
    if (good == length && length > 0) {
      out.append(pending_, at, length);
      at += length;
    } else if (good > 0 && at + good == pending_.size()) {
      break;  // the rest may still arrive
    } else {
      out += kReplacement;
      at += std::max<std::size_t>(good, 1);
    }
  }
  pending_.erase(0, at);
  return out;
}
std::string Utf8Stream::finish() {
  const bool partial = !pending_.empty();
  pending_.clear();
  return partial ? "\xEF\xBF\xBD" : "";
}

}  // namespace pagedllm
