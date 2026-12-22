#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <string>

#include "pagedllm/config.h"
#include "pagedllm/json.h"
#include "pagedllm/safetensors.h"
#include "test_util.h"

using namespace pagedllm;

static bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

static void test_json() {
  const Json j = Json::parse(R"( {"a": [1, -2.5e1, true, null], "s": "x\n\u00e9\ud83d\ude00", "o": {}} )");
  CHECK(j.at("a").array()[1].number() == -25, "number");
  CHECK(j.at("a").array()[2].boolean(), "bool");
  CHECK(j.at("a").array()[3].is_null(), "null");
  CHECK(j.at("s").string() == "x\n\xC3\xA9\xF0\x9F\x98\x80", "escapes");
  CHECK(j.at("o").object().empty() && !j.find("missing"), "object");
  for (const char* bad : {"", "{", "[1,]", "{\"a\":1,\"a\":2}", "1 2", "tru", "\"\\ud800\"", "\"abc", "--1", "{1:2}"})
    CHECK(throws([&] { Json::parse(bad); }), "accepted %s", bad);
  CHECK(throws([] { Json::parse(std::string(100000, '[')); }), "accepted deep nesting");
  CHECK(throws([] { Json::parse("1.5").integer(); }), "1.5 as an integer");
}

static void test_half_precision() {
  CHECK(bf16_to_f32(0x3F80) == 1 && bf16_to_f32(0xC000) == -2, "bf16");
  CHECK(f16_to_f32(0x3C00) == 1 && f16_to_f32(0xC000) == -2, "f16 normal");
  CHECK(f16_to_f32(0x7BFF) == 65504, "f16 max");
  CHECK(f16_to_f32(0x0400) == std::ldexp(1.0f, -14), "f16 smallest normal");
  CHECK(f16_to_f32(0x0001) == std::ldexp(1.0f, -24), "f16 smallest subnormal");
  int wrong = 0;
  for (std::uint32_t h = 0; h < 0x7C00; ++h) {  // every finite FP16 value, and the midpoint after it
    const auto v = static_cast<std::uint16_t>(h);
    const float a = f16_to_f32(v), b = h == 0x7BFF ? 65536.0f : f16_to_f32(static_cast<std::uint16_t>(h + 1));
    const float mid = a + (b - a) / 2;  // exact in FP32
    wrong += f32_to_f16(a) != v || f32_to_f16(-a) != (v | 0x8000);
    wrong += f32_to_f16(mid) != h + (h & 1);
    wrong += f32_to_f16(std::nextafter(mid, 0.0f)) != v || f32_to_f16(std::nextafter(mid, 1e9f)) != h + 1;
  }
  CHECK(wrong == 0, "%d wrong FP32 to FP16 conversions", wrong);
  CHECK(f32_to_f16(1e30f) == 0x7C00 && f32_to_f16(-INFINITY) == 0xFC00 && std::isnan(f16_to_f32(f32_to_f16(NAN))), "f32 specials");
  CHECK(std::isinf(f16_to_f32(0x7C00)) && std::isnan(f16_to_f32(0x7E00)), "f16 inf/nan");
}

static void test_safetensors() {
  const std::string path = "/tmp/pagedllm_test_" + std::to_string(::getpid()) + ".safetensors";
  const auto write = [&](const std::string& header, const std::string& data, std::uint64_t extra = 0) {
    const std::uint64_t len = header.size() + extra;
    std::ofstream f(path, std::ios::binary);
    for (int i = 0; i < 8; ++i) f.put(static_cast<char>(len >> (8 * i)));
    f << header << data;
  };
  const std::string data("\x80\x3F\x00\xC0", 4);  // BF16 1, -2
  write(R"({"__metadata__":{"format":"pt"},"t":{"dtype":"BF16","shape":[2,1],"data_offsets":[0,4]}})", data);
  {
    const SafeTensors st(path);
    CHECK((st.at("t").to_f32() == std::vector<float>{1, -2}), "values");
    CHECK((st.at("t").shape == std::vector<std::size_t>{2, 1}), "shape");
    CHECK(throws([&] { st.at("missing"); }) && throws([&] { st.at("t").to_i64(); }), "bad access");
  }
  for (const char* bad : {
           R"({"t":{"dtype":"BF16","shape":[2],"data_offsets":[0,6]}})",   // past the end
           R"({"t":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}})",   // wrong size
           R"({"t":{"dtype":"BF16","shape":[2],"data_offsets":[4,0]}})",   // reversed
           R"({"t":{"dtype":"BF16","shape":[-2],"data_offsets":[0,4]}})",  // negative
           R"({"t":{"dtype":"BF16","shape":[4294967296,4294967296],"data_offsets":[0,0]}})",  // overflow
           R"({"t":{"dtype":"Q9","shape":[2],"data_offsets":[0,4]}})", "not json"}) {
    write(bad, data);
    CHECK(throws([&] { SafeTensors st(path); }), "accepted %s", bad);
  }
  write_safetensors(path, {{"a", {1, 2, 3}}, {"b", {-4}}});
  {
    const SafeTensors st(path);
    CHECK((st.at("a").to_f32() == std::vector<float>{1, 2, 3} && st.at("b").to_f32() == std::vector<float>{-4}), "written file");
  }
  write("{}", "", 100);
  CHECK(throws([&] { SafeTensors st(path); }), "accepted a header longer than the file");
  ::unlink(path.c_str());
  CHECK(throws([&] { SafeTensors st(path); }), "opened a missing file");
}

static void test_config() {
  const std::string good =
      R"({"model_type":"qwen2","hidden_act":"silu","vocab_size":10,"hidden_size":8,"intermediate_size":16,
      "num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"max_position_embeddings":32,
      "rms_norm_eps":1e-6,"tie_word_embeddings":true,"rope_theta":10000.0,"use_sliding_window":false})";
  const ModelConfig c = ModelConfig::parse(good);
  CHECK(c.head_dim == 2 && c.num_kv_heads == 2 && c.tie_word_embeddings, "fields");
  const auto edited = [&](const std::string& from, const std::string& to) {
    std::string s = good;
    s.replace(s.find(from), from.size(), to);
    return s;
  };
  CHECK(ModelConfig::parse(edited("\"rope_theta\":10000.0", R"("rope_parameters":{"rope_type":"default","rope_theta":5.0})"))
                .rope_theta == 5, "nested rope_theta");
  CHECK(throws([&] { ModelConfig::parse(edited("qwen2", "llama")); }), "other model type");
  CHECK(throws([&] { ModelConfig::parse(edited("false", "true")); }), "sliding window");
  CHECK(throws([&] { ModelConfig::parse(edited("\"num_key_value_heads\":2", "\"num_key_value_heads\":3")); }), "uneven KV heads");
  CHECK(throws([&] { ModelConfig::parse(edited("\"vocab_size\":10", "\"vocab_size\":0")); }), "zero vocab");
}

int main() {
  test_json();
  test_half_precision();
  test_safetensors();
  test_config();
  return test::finish("loader");
}
