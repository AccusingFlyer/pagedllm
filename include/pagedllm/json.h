#pragma once
// Small read-only JSON parser. Enough for config.json and safetensors headers.
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace pagedllm {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  // Throws std::runtime_error on malformed input.
  static Json parse(std::string_view text);

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }

  // Typed access. Each throws if the value has a different type.
  bool boolean() const;
  double number() const;
  std::int64_t integer() const;  // also throws if not a whole number
  const std::string& string() const;
  const std::vector<Json>& array() const;
  const std::map<std::string, Json>& object() const;

  // Object member, or nullptr if missing. at() throws instead.
  const Json* find(const std::string& key) const;
  const Json& at(const std::string& key) const;

 private:
  friend class JsonParser;
  Type type_ = Type::Null;
  bool bool_ = false;
  double number_ = 0;
  std::string string_;
  std::vector<Json> array_;
  std::map<std::string, Json> object_;
};

}  // namespace pagedllm
