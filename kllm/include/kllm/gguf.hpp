#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace kllm {

enum class GGMLType : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
  Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
  IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
  IQ2_S = 22, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28,
  IQ1_M = 29, BF16 = 30, NVFP4 = 40,
};

struct BlockInfo {
  uint32_t block_size;  // elements per block
  uint32_t type_size;   // bytes per block
};

// Throws std::runtime_error for types this build does not know.
BlockInfo block_info(GGMLType t);
const char* type_name(GGMLType t);

enum class MetaType : uint32_t {
  UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5,
  FLOAT32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12,
};

struct MetaValue {
  MetaType type = MetaType::UINT32;
  bool is_array = false;
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0.0;
  bool b = false;
  std::string s;
  std::vector<MetaValue> arr;     // numeric / bool arrays
  std::vector<std::string> sarr;  // string arrays
};

struct TensorInfo {
  std::string name;
  std::vector<uint64_t> dims;  // dims[0] is the fastest-moving dimension
  GGMLType type = GGMLType::F32;
  uint64_t offset = 0;       // relative to the shard's data section
  uint64_t file_offset = 0;  // absolute byte offset in the shard
  uint64_t nelements = 0;
  uint64_t nbytes = 0;
  uint32_t shard = 0;
};

// One GGUF file. For split models the tensor table is spread across shards,
// so use GGUFSet to get a merged view.
class GGUFShard {
 public:
  static GGUFShard open(const std::string& path);

  const std::string& path() const { return path_; }
  uint64_t file_size() const { return file_size_; }
  uint64_t data_offset() const { return data_offset_; }
  const std::map<std::string, MetaValue>& meta() const { return meta_; }
  const std::vector<TensorInfo>& tensors() const { return tensors_; }

 private:
  std::string path_;
  uint64_t file_size_ = 0;
  uint64_t data_offset_ = 0;
  std::map<std::string, MetaValue> meta_;
  std::vector<TensorInfo> tensors_;
};

// A model, possibly split over several shards.
// In-memory GGUF image registration (network-loaded models, host tests).
// Paths registered here are served by GGUFShard/WeightStore without touching
// the filesystem. The caller owns the backing buffer for the process lifetime.
bool lookup_memory_file(const std::string& path, const uint8_t** data, uint64_t* size);
void register_memory_file(const std::string& path, const void* data, uint64_t size);

class GGUFSet {
 public:
  static GGUFSet open(const std::vector<std::string>& paths);

  const std::vector<GGUFShard>& shards() const { return shards_; }
  const std::vector<TensorInfo>& tensors() const { return tensors_; }
  const TensorInfo* find(const std::string& name) const;
  const MetaValue* meta(const std::string& key) const;
  uint64_t tensor_bytes() const { return tensor_bytes_; }

  // Convenience accessors; return `def` when the key is absent or not integral.
  uint64_t meta_u64(const std::string& key, uint64_t def) const;
  std::string meta_str(const std::string& key, const std::string& def) const;

  // GGUF prefixes architecture-specific keys with the architecture name, e.g.
  // "qwen4exp.block_count". These resolve the prefixed spelling first and fall
  // back to the bare key.
  const MetaValue* meta_arch(const std::string& key) const;
  uint64_t meta_u64_arch(const std::string& key, uint64_t def) const;

 private:
  std::vector<GGUFShard> shards_;
  std::vector<TensorInfo> tensors_;
  std::map<std::string, size_t> by_name_;
  uint64_t tensor_bytes_ = 0;
};

}  // namespace kllm
