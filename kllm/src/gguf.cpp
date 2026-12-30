#include "kllm/gguf.hpp"

#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <unistd.h>
#include <stdexcept>
#include <map>
#include <memory>

namespace kllm {

namespace {
std::map<std::string, std::pair<const uint8_t*, uint64_t>>& memory_files() {
  static std::map<std::string, std::pair<const uint8_t*, uint64_t>> files;
  return files;
}
}  // namespace

bool lookup_memory_file(const std::string& path, const uint8_t** data, uint64_t* size) {
  auto& files = memory_files();
  auto it = files.find(path);
  if (it == files.end()) return false;
  if (data) *data = it->second.first;
  if (size) *size = it->second.second;
  return true;
}

void register_memory_file(const std::string& path, const void* data, uint64_t size) {
  memory_files()[path] = {static_cast<const uint8_t*>(data), size};
}

namespace {

struct TypeEntry {
  GGMLType type;
  uint32_t block_size;
  uint32_t type_size;
  const char* name;
};

const TypeEntry kTypes[] = {
    {GGMLType::F32, 1, 4, "F32"},         {GGMLType::F16, 1, 2, "F16"},
    {GGMLType::Q4_0, 32, 18, "Q4_0"},     {GGMLType::Q4_1, 32, 20, "Q4_1"},
    {GGMLType::Q5_0, 32, 22, "Q5_0"},     {GGMLType::Q5_1, 32, 24, "Q5_1"},
    {GGMLType::Q8_0, 32, 34, "Q8_0"},     {GGMLType::Q8_1, 32, 36, "Q8_1"},
    {GGMLType::Q2_K, 256, 84, "Q2_K"},    {GGMLType::Q3_K, 256, 110, "Q3_K"},
    {GGMLType::Q4_K, 256, 144, "Q4_K"},   {GGMLType::Q5_K, 256, 176, "Q5_K"},
    {GGMLType::Q6_K, 256, 210, "Q6_K"},   {GGMLType::Q8_K, 256, 292, "Q8_K"},
    {GGMLType::IQ2_XXS, 256, 66, "IQ2_XXS"}, {GGMLType::IQ2_XS, 256, 74, "IQ2_XS"},
    {GGMLType::IQ3_XXS, 256, 98, "IQ3_XXS"}, {GGMLType::IQ1_S, 256, 50, "IQ1_S"},
    {GGMLType::IQ4_NL, 32, 18, "IQ4_NL"}, {GGMLType::IQ3_S, 256, 110, "IQ3_S"},
    {GGMLType::IQ2_S, 256, 82, "IQ2_S"},  {GGMLType::IQ4_XS, 256, 136, "IQ4_XS"},
    {GGMLType::I8, 1, 1, "I8"},           {GGMLType::I16, 1, 2, "I16"},
    {GGMLType::I32, 1, 4, "I32"},         {GGMLType::I64, 1, 8, "I64"},
    {GGMLType::F64, 1, 8, "F64"},         {GGMLType::IQ1_M, 256, 56, "IQ1_M"},
    {GGMLType::BF16, 1, 2, "BF16"},
    {GGMLType::NVFP4, 64, 36, "NVFP4"},
};

const TypeEntry* find_type(GGMLType t) {
  for (const auto& e : kTypes) {
    if (e.type == t) return &e;
  }
  return nullptr;
}

// String arrays such as the tokenizer vocabulary hold hundreds of thousands of
// entries that no consumer here needs, so large ones are skipped rather than
// materialised.
constexpr uint64_t kMaxStringArrayKeep = 4096;
constexpr uint64_t kMaxNumericArrayKeep = 1u << 20;

class Reader {
 public:
  explicit Reader(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open GGUF: " + path);
  }
  Reader(const uint8_t* data, uint64_t size, const std::string& path)
      : path_(path), mem_(data), mem_size_(size), mem_pos_(0) {}
  ~Reader() {
    if (fd_ >= 0) ::close(fd_);
  }
  Reader(const Reader&) = delete;
  Reader& operator=(const Reader&) = delete;

  void read_raw(char* dst, size_t n) {
    if (mem_ != nullptr) {
      if (n > mem_size_ - mem_pos_)
        throw std::runtime_error("truncated GGUF: " + path_);
      std::memcpy(dst, mem_ + mem_pos_, n);
      mem_pos_ += n;
      return;
    }
    while (n > 0) {
      if (pos_ == len_) {
        const ssize_t r = ::read(fd_, buf_, sizeof(buf_));
        if (r <= 0) throw std::runtime_error("truncated GGUF: " + path_);
        pos_ = 0;
        len_ = static_cast<size_t>(r);
      }
      const size_t take = n < len_ - pos_ ? n : len_ - pos_;
      std::memcpy(dst, buf_ + pos_, take);
      pos_ += take;
      dst += take;
      n -= take;
    }
  }

  void skip(uint64_t n) {
    if (mem_ != nullptr) {
      if (n > mem_size_ - mem_pos_)
        throw std::runtime_error("truncated GGUF: " + path_);
      mem_pos_ += n;
      return;
    }
    if (n <= len_ - pos_) {
      pos_ += static_cast<size_t>(n);
      return;
    }
    n -= (len_ - pos_);
    pos_ = len_ = 0;
    if (::lseek(fd_, static_cast<off_t>(n), SEEK_CUR) < 0) {
      throw std::runtime_error("truncated GGUF: " + path_);
    }
  }

  template <typename T>
  T pod() {
    T v;
    read_raw(reinterpret_cast<char*>(&v), sizeof(T));
    return v;
  }

  std::string str() {
    const uint64_t n = pod<uint64_t>();
    std::string s(static_cast<size_t>(n), '\0');
    if (n) read_raw(s.data(), static_cast<size_t>(n));
    return s;
  }

  void str_skip() {
    const uint64_t n = pod<uint64_t>();
    skip(n);
  }

  uint64_t tell() {
    if (mem_ != nullptr) return mem_pos_;
    const off_t cur = ::lseek(fd_, 0, SEEK_CUR);
    if (cur < 0) throw std::runtime_error("lseek failed: " + path_);
    return static_cast<uint64_t>(cur) - (len_ - pos_);
  }

 private:
  std::string path_;
  int fd_ = -1;
  const uint8_t* mem_ = nullptr;
  uint64_t mem_size_ = 0;
  uint64_t mem_pos_ = 0;
  unsigned char buf_[65536];
  size_t pos_ = 0, len_ = 0;
};

size_t scalar_size(MetaType t) {
  switch (t) {
    case MetaType::UINT8: case MetaType::INT8: case MetaType::BOOL: return 1;
    case MetaType::UINT16: case MetaType::INT16: return 2;
    case MetaType::UINT32: case MetaType::INT32: case MetaType::FLOAT32: return 4;
    case MetaType::UINT64: case MetaType::INT64: case MetaType::FLOAT64: return 8;
    default: return 0;
  }
}

MetaValue read_scalar(Reader& r, MetaType t) {
  MetaValue v;
  v.type = t;
  switch (t) {
    case MetaType::UINT8: v.u = r.pod<uint8_t>(); break;
    case MetaType::INT8: v.i = r.pod<int8_t>(); break;
    case MetaType::UINT16: v.u = r.pod<uint16_t>(); break;
    case MetaType::INT16: v.i = r.pod<int16_t>(); break;
    case MetaType::UINT32: v.u = r.pod<uint32_t>(); break;
    case MetaType::INT32: v.i = r.pod<int32_t>(); break;
    case MetaType::FLOAT32: v.f = r.pod<float>(); break;
    case MetaType::BOOL: v.b = r.pod<uint8_t>() != 0; break;
    case MetaType::UINT64: v.u = r.pod<uint64_t>(); break;
    case MetaType::INT64: v.i = r.pod<int64_t>(); break;
    case MetaType::FLOAT64: v.f = r.pod<double>(); break;
    case MetaType::STRING: v.s = r.str(); break;
    case MetaType::ARRAY: break;  // handled by the caller
  }
  return v;
}

MetaValue read_value(Reader& r, MetaType t) {
  if (t != MetaType::ARRAY) return read_scalar(r, t);

  MetaValue v;
  v.type = MetaType::ARRAY;
  v.is_array = true;
  const MetaType et = static_cast<MetaType>(r.pod<uint32_t>());
  const uint64_t n = r.pod<uint64_t>();

  if (et == MetaType::STRING) {
    const bool keep = n <= kMaxStringArrayKeep;
    for (uint64_t i = 0; i < n; ++i) {
      if (keep) v.sarr.push_back(r.str());
      else r.str_skip();
    }
    return v;
  }

  const size_t sz = scalar_size(et);
  if (sz == 0) throw std::runtime_error("unsupported GGUF array element type");
  const bool keep = n <= kMaxNumericArrayKeep;
  if (!keep) {
    r.skip(n * sz);
    return v;
  }
  for (uint64_t i = 0; i < n; ++i) {
    MetaValue e = read_scalar(r, et);
    v.arr.push_back(std::move(e));
  }
  return v;
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace

BlockInfo block_info(GGMLType t) {
  const TypeEntry* e = find_type(t);
  if (!e) {
    throw std::runtime_error("unknown ggml type id " + std::to_string(static_cast<uint32_t>(t)));
  }
  return {e->block_size, e->type_size};
}

const char* type_name(GGMLType t) {
  const TypeEntry* e = find_type(t);
  return e ? e->name : "UNKNOWN";
}

GGUFShard GGUFShard::open(const std::string& path) {
  GGUFShard s;
  s.path_ = path;
  std::unique_ptr<Reader> rp;
  const uint8_t* mem = nullptr;
  uint64_t mem_size = 0;
  if (lookup_memory_file(path, &mem, &mem_size)) {
    s.file_size_ = mem_size;
    rp.reset(new Reader(mem, mem_size, path));
  } else {
    s.file_size_ = std::filesystem::file_size(path);
    rp.reset(new Reader(path));
  }
  Reader& r = *rp;
  char magic[4];
  r.read_raw(magic, 4);
  if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file: " + path);

  const uint32_t version = r.pod<uint32_t>();
  if (version != 3) {
    throw std::runtime_error("unsupported GGUF version " + std::to_string(version) + " in " + path);
  }
  const uint64_t n_tensors = r.pod<uint64_t>();
  const uint64_t n_kv = r.pod<uint64_t>();

  for (uint64_t i = 0; i < n_kv; ++i) {
    const std::string key = r.str();
    const MetaType t = static_cast<MetaType>(r.pod<uint32_t>());
    s.meta_.emplace(key, read_value(r, t));
  }

  uint64_t alignment = 32;
  auto it = s.meta_.find("general.alignment");
  if (it != s.meta_.end() && !it->second.is_array) alignment = it->second.u ? it->second.u : 32;

  s.tensors_.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    TensorInfo t;
    t.name = r.str();
    const uint32_t n_dims = r.pod<uint32_t>();
    t.dims.resize(n_dims);
    t.nelements = 1;
    for (uint32_t d = 0; d < n_dims; ++d) {
      t.dims[d] = r.pod<uint64_t>();
      t.nelements *= t.dims[d];
    }
    t.type = static_cast<GGMLType>(r.pod<uint32_t>());
    t.offset = r.pod<uint64_t>();

    const BlockInfo bi = block_info(t.type);
    if (t.nelements % bi.block_size != 0) {
      throw std::runtime_error("tensor " + t.name + " elements not divisible by block size");
    }
    t.nbytes = t.nelements / bi.block_size * bi.type_size;
    s.tensors_.push_back(std::move(t));
  }

  s.data_offset_ = align_up(r.tell(), alignment);
  for (auto& t : s.tensors_) t.file_offset = s.data_offset_ + t.offset;
  return s;
}

GGUFSet GGUFSet::open(const std::vector<std::string>& paths) {
  if (paths.empty()) throw std::runtime_error("GGUFSet::open: no paths");
  GGUFSet set;
  set.shards_.reserve(paths.size());
  for (size_t i = 0; i < paths.size(); ++i) {
    GGUFShard shard = GGUFShard::open(paths[i]);
    for (const auto& t : shard.tensors()) {
      TensorInfo copy = t;
      copy.shard = static_cast<uint32_t>(i);
      set.tensor_bytes_ += copy.nbytes;
      set.by_name_.emplace(copy.name, set.tensors_.size());
      set.tensors_.push_back(std::move(copy));
    }
    set.shards_.push_back(std::move(shard));
  }
  return set;
}

const TensorInfo* GGUFSet::find(const std::string& name) const {
  auto it = by_name_.find(name);
  return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const MetaValue* GGUFSet::meta(const std::string& key) const {
  for (const auto& s : shards_) {
    auto it = s.meta().find(key);
    if (it != s.meta().end()) return &it->second;
  }
  return nullptr;
}

uint64_t GGUFSet::meta_u64(const std::string& key, uint64_t def) const {
  const MetaValue* v = meta(key);
  if (!v || v->is_array) return def;
  switch (v->type) {
    case MetaType::UINT8: case MetaType::UINT16: case MetaType::UINT32: case MetaType::UINT64:
      return v->u;
    case MetaType::INT8: case MetaType::INT16: case MetaType::INT32: case MetaType::INT64:
      return static_cast<uint64_t>(v->i);
    case MetaType::BOOL: return v->b ? 1 : 0;
    default: return def;
  }
}

std::string GGUFSet::meta_str(const std::string& key, const std::string& def) const {
  const MetaValue* v = meta(key);
  if (!v || v->is_array || v->type != MetaType::STRING) return def;
  return v->s;
}

const MetaValue* GGUFSet::meta_arch(const std::string& key) const {
  const std::string arch = meta_str("general.architecture", "");
  if (!arch.empty()) {
    if (const MetaValue* v = meta(arch + "." + key)) return v;
  }
  return meta(key);
}

uint64_t GGUFSet::meta_u64_arch(const std::string& key, uint64_t def) const {
  const MetaValue* v = meta_arch(key);
  if (!v || v->is_array) return def;
  switch (v->type) {
    case MetaType::UINT8: case MetaType::UINT16: case MetaType::UINT32: case MetaType::UINT64:
      return v->u;
    case MetaType::INT8: case MetaType::INT16: case MetaType::INT32: case MetaType::INT64:
      return static_cast<uint64_t>(v->i);
    case MetaType::BOOL: return v->b ? 1 : 0;
    default: return def;
  }
}

}  // namespace kllm
