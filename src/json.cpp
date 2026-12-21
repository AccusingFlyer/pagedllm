#include "pagedllm/json.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace pagedllm {

class JsonParser {
 public:
  explicit JsonParser(std::string_view s) : s_(s) {}

  Json document() {
    Json v = value(0);
    skip_space();
    if (pos_ != s_.size()) fail("unexpected text after the value");
    return v;
  }

 private:
  static constexpr int kMaxDepth = 64;

  [[noreturn]] void fail(const std::string& why) const {
    throw std::runtime_error("JSON error at byte " + std::to_string(pos_) + ": " + why);
  }
  void skip_space() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' || s_[pos_] == '\t'))
      ++pos_;
  }
  char peek() {
    skip_space();
    if (pos_ >= s_.size()) fail("unexpected end");
    return s_[pos_];
  }
  void expect(char c) {
    if (peek() != c) fail(std::string("expected '") + c + "'");
    ++pos_;
  }
  bool accept(char c) {
    if (peek() != c) return false;
    ++pos_;
    return true;
  }
  void literal(std::string_view word) {
    if (s_.substr(pos_, word.size()) != word) fail("unknown literal");
    pos_ += word.size();
  }

  Json value(int depth) {
    if (depth > kMaxDepth) fail("nested too deeply");
    Json v;
    switch (peek()) {
      case '{':
        v.type_ = Json::Type::Object;
        ++pos_;
        if (accept('}')) break;
        do {
          if (peek() != '"') fail("expected a string key");
          std::string key = string();
          expect(':');
          if (!v.object_.emplace(key, value(depth + 1)).second) fail("duplicate key " + key);
        } while (accept(','));
        expect('}');
        break;
      case '[':
        v.type_ = Json::Type::Array;
        ++pos_;
        if (accept(']')) break;
        do v.array_.push_back(value(depth + 1));
        while (accept(','));
        expect(']');
        break;
      case '"':
        v.type_ = Json::Type::String;
        v.string_ = string();
        break;
      case 't':
        literal("true");
        v.type_ = Json::Type::Bool;
        v.bool_ = true;
        break;
      case 'f':
        literal("false");
        v.type_ = Json::Type::Bool;
        break;
      case 'n':
        literal("null");
        break;
      default:
        v.type_ = Json::Type::Number;
        v.number_ = number();
    }
    return v;
  }

  double number() {
    const std::size_t start = pos_;
    while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                s_[pos_] == '-' || s_[pos_] == '+' || s_[pos_] == '.' ||
                                s_[pos_] == 'e' || s_[pos_] == 'E'))
      ++pos_;
    const std::string text(s_.substr(start, pos_ - start));
    char* end = nullptr;
    const double d = std::strtod(text.c_str(), &end);
    if (text.empty() || *end != '\0' || !std::isfinite(d)) fail("invalid number");
    return d;
  }

  unsigned hex4() {
    if (s_.size() - pos_ < 4) fail("short \\u escape");
    unsigned code = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_++];
      code <<= 4;
      if (c >= '0' && c <= '9') code += c - '0';
      else if (c >= 'a' && c <= 'f') code += c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') code += c - 'A' + 10;
      else fail("bad \\u escape");
    }
    return code;
  }

  static void append_utf8(std::string& out, unsigned c) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  }

  std::string string() {
    ++pos_;  // opening quote, already checked by the caller
    std::string out;
    for (;;) {
      if (pos_ >= s_.size()) fail("unterminated string");
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (pos_ >= s_.size()) fail("unterminated string");
      switch (const char e = s_[pos_++]) {
        case '"': case '\\': case '/': out += e; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          unsigned code = hex4();
          if (code >= 0xD800 && code < 0xDC00) {  // first half of a surrogate pair
            if (s_.substr(pos_, 2) != "\\u") fail("lone surrogate");
            pos_ += 2;
            const unsigned low = hex4();
            if (low < 0xDC00 || low > 0xDFFF) fail("lone surrogate");
            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
          } else if (code >= 0xDC00 && code <= 0xDFFF) {
            fail("lone surrogate");
          }
          append_utf8(out, code);
          break;
        }
        default: fail("bad escape");
      }
    }
  }

  std::string_view s_;
  std::size_t pos_ = 0;
};

Json Json::parse(std::string_view text) { return JsonParser(text).document(); }

static void need(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("JSON value is not ") + what);
}
bool Json::boolean() const { need(type_ == Type::Bool, "a boolean"); return bool_; }
double Json::number() const { need(type_ == Type::Number, "a number"); return number_; }
std::int64_t Json::integer() const {
  const double d = number();
  // Doubles hold whole numbers exactly up to 2^53.
  need(d == std::floor(d) && std::fabs(d) <= 9007199254740992.0, "an integer");
  return static_cast<std::int64_t>(d);
}
const std::string& Json::string() const { need(type_ == Type::String, "a string"); return string_; }
const std::vector<Json>& Json::array() const { need(type_ == Type::Array, "an array"); return array_; }
const std::map<std::string, Json>& Json::object() const {
  need(type_ == Type::Object, "an object");
  return object_;
}
const Json* Json::find(const std::string& key) const {
  const auto& o = object();
  const auto it = o.find(key);
  return it == o.end() ? nullptr : &it->second;
}
const Json& Json::at(const std::string& key) const {
  const Json* v = find(key);
  if (!v) throw std::runtime_error("JSON key missing: " + key);
  return *v;
}

}  // namespace pagedllm
