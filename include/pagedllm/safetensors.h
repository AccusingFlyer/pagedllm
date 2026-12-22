#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace pagedllm {

enum class DType { F32, F16, BF16, I64 };

// A tensor inside a mapped file. Valid while its SafeTensors object is alive.
struct TensorView {
  DType dtype;
  std::vector<std::size_t> shape;
  const std::byte* data;
  std::size_t bytes;

  std::size_t numel() const;
  // Copies out as FP32. Throws for I64.
  std::vector<float> to_f32() const;
  // Copies out as FP16 bits. Throws if a finite value does not fit.
  std::vector<std::uint16_t> to_f16() const;
  // Copies out as int64. Throws for float types.
  std::vector<std::int64_t> to_i64() const;
};

// Memory-maps a .safetensors file: an 8-byte little-endian header length, a
// JSON header giving each tensor's dtype, shape and byte range, then raw data.
// Mapping means the OS reads pages from disk only when they are touched.
class SafeTensors {
 public:
  explicit SafeTensors(const std::string& path);
  ~SafeTensors();
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;

  const TensorView& at(const std::string& name) const;
  bool contains(const std::string& name) const { return tensors_.count(name) != 0; }
  const std::map<std::string, TensorView>& tensors() const { return tensors_; }

 private:
  void parse(const std::string& path);
  void* map_ = nullptr;
  std::size_t size_ = 0;
  std::map<std::string, TensorView> tensors_;
};

// Writes one-dimensional FP32 tensors to a new file.
void write_safetensors(const std::string& path, const std::map<std::string, std::vector<float>>& tensors);

float bf16_to_f32(std::uint16_t v);
float f16_to_f32(std::uint16_t v);
std::uint16_t f32_to_f16(float v);  // rounds to nearest, ties to even

}  // namespace pagedllm
