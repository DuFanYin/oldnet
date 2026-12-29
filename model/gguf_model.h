// A GGUF model on disk, possibly in several files: its keys, and where every tensor lives. Nothing of a tensor is
// loaded here: weights.cpp reads those that a node needs.
#pragma once
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "ggml-cpp.h"

namespace model {

struct TensorInfo {
	int file;         // index into TensorIndex::paths
	uint64_t offset;  // absolute file offset of the data
	uint64_t nbytes;
	ggml_tensor *meta;  // type and shape, no data
};

// Where every tensor of a model lives in its files, with its type and shape. It is kept as long as the model is used.
struct TensorIndex {
	std::vector<std::string> paths;  // the model's files
	std::map<std::string, TensorInfo> tensors;

	const TensorInfo *find(const std::string &name) const;
	const TensorInfo &get(const std::string &name) const;  // throws if absent

private:
	friend struct GgufModel;
	std::vector<ggml_context_ptr> metas_;  // a file each: what TensorInfo::meta points into
};

// A model's files, opened: the keys of the first, and the index of the tensors of all. The keys are read and go with
// this (the tokenizer's vocabulary alone is millions of bytes): who goes on with the model takes the index out of it.
struct GgufModel {
	std::string arch;
	TensorIndex index;

	// Opens the first file and every other file that it names (split.count).
	void open(const std::string &first);

	// The keys of the first file.
	int64_t key_i(const std::string &key, int64_t dflt = -1) const;
	float key_f(const std::string &key, float dflt = 0) const;
	// Empty: there is no such key.
	std::vector<int64_t> key_arr_i(const std::string &key) const;
	std::vector<uint64_t> key_arr_u(const std::string &key) const;  // of numbers that are none below 0
	bool has_key(const std::string &key) const;
	void print_keys(FILE *f) const;

private:
	int64_t find_key(const std::string &key) const;  // below 0: no such key
	gguf_context_ptr keys_;
};

}  // namespace model
