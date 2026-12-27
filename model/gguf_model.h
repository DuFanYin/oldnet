// A GGUF model on disk, possibly in several files: metadata and where every tensor lives.
// Nothing is loaded here; weights.cpp reads the tensors a node needs.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct gguf_context;
struct ggml_context;
struct ggml_tensor;

namespace model {

struct TensorInfo {
	int file;         // index into GgufModel::paths
	uint64_t offset;  // absolute file offset of the data
	uint64_t nbytes;
	ggml_tensor *meta;  // type and shape, no data
};

struct GgufModel {
	std::vector<std::string> paths;
	std::vector<gguf_context *> files;
	std::vector<ggml_context *> metas;
	std::map<std::string, TensorInfo> tensors;
	std::string arch;

	GgufModel() = default;
	GgufModel(const GgufModel &) = delete;
	GgufModel &operator=(const GgufModel &) = delete;
	~GgufModel();

	// open the first file and every other file it names (split.count)
	void open(const std::string &first);

	// metadata of the first file
	int64_t key_i(const std::string &key, int64_t dflt = -1) const;
	float key_f(const std::string &key, float dflt = 0) const;
	std::vector<int64_t> key_arr_i(const std::string &key) const;
	bool has_key(const std::string &key) const;
	void print_keys(FILE *f) const;

	// the metadata goes (Model::load drops it once read; the tokenizer's vocabulary alone is
	// millions of bytes): the tensors' places and shapes stay, reading a key ends the process
	void drop_metadata();

	const TensorInfo *find(const std::string &name) const;
	const TensorInfo &get(const std::string &name) const;  // dies if absent
};

}  // namespace model
