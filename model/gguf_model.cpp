#include "model/gguf_model.h"

#include <cstdio>
#include <cstring>
#include <format>
#include <print>
#include <span>
#include <stdexcept>
#include <utility>

#include "ggml.h"
#include "gguf.h"

namespace model {

// "...-00001-of-00003.gguf" -> the path of file i (0-based)
static std::string file_path(const std::string &first, int i, int n)
{
	std::string tag = std::format("-{:05}-of-{:05}.gguf", 1, n);
	size_t pos = first.rfind(tag);
	if (pos == std::string::npos)
		throw std::runtime_error(
			std::format("{}: expected a name ending in {} for a model in {} files", first, tag, n));
	return first.substr(0, pos) + std::format("-{:05}-of-{:05}.gguf", i + 1, n);
}

// Of the files after the first only the tensors' places are kept.
void GgufModel::open(const std::string &first)
{
	int n = 1;
	for (int i = 0; i < n; i++) {
		std::string path = i == 0 ? first : file_path(first, i, n);
		ggml_context *meta = nullptr;
		gguf_init_params params = { /*no_alloc*/ true, &meta };
		gguf_context_ptr file(gguf_init_from_file(path.c_str(), params));
		if (!file)
			throw std::runtime_error(std::format("cannot read GGUF {}", path));
		gguf_context *g = file.get();
		index.paths.push_back(path);
		index.metas_.emplace_back(meta);
		if (i == 0) {
			int64_t k = gguf_find_key(g, "split.count");
			if (k >= 0)
				n = gguf_get_val_u16(g, k);
			arch = gguf_get_val_str(g, gguf_find_key(g, "general.architecture"));
		}
		size_t data = gguf_get_data_offset(g);
		for (int64_t t = 0; t < gguf_get_n_tensors(g); t++) {
			const char *name = gguf_get_tensor_name(g, t);
			ggml_tensor *tm = ggml_get_tensor(meta, name);
			index.tensors[name] = { i, data + gguf_get_tensor_offset(g, t), ggml_nbytes(tm), tm };
		}
		if (i == 0)
			keys_ = std::move(file);
	}
}

int64_t GgufModel::find_key(const std::string &key) const
{
	if (!keys_)
		throw std::logic_error(std::format("{}: no model file is open", key));
	return gguf_find_key(keys_.get(), key.c_str());
}

bool GgufModel::has_key(const std::string &key) const { return find_key(key) >= 0; }

// Gives `take` the whole numbers of a key as a std::span of the type they are stored as: an array's entries, or the one
// number of a key that is no array. Throws if what the key holds are no whole numbers.
template <class Take>
static void take_stored_numbers(const gguf_context *g, int64_t k, const std::string &key, Take &&take)
{
	const bool is_array = gguf_get_kv_type(g, k) == GGUF_TYPE_ARRAY;
	const size_t count = is_array ? gguf_get_arr_n(g, k) : 1;
	if (count == 0)
		return;
	const gguf_type type = is_array ? gguf_get_arr_type(g, k) : gguf_get_kv_type(g, k);
	// (ggml gives no pointer to strings)
	const void *stored = type == GGUF_TYPE_STRING ? nullptr
		: is_array                            ? gguf_get_arr_data(g, k)
						      : gguf_get_val_data(g, k);
	const auto numbers = [&](const auto *first) { take(std::span(first, count)); };
	if (type == GGUF_TYPE_UINT8)
		return numbers(static_cast<const uint8_t *>(stored));
	if (type == GGUF_TYPE_INT8 || type == GGUF_TYPE_BOOL)
		return numbers(static_cast<const int8_t *>(stored));
	if (type == GGUF_TYPE_UINT16)
		return numbers(static_cast<const uint16_t *>(stored));
	if (type == GGUF_TYPE_INT16)
		return numbers(static_cast<const int16_t *>(stored));
	if (type == GGUF_TYPE_UINT32)
		return numbers(static_cast<const uint32_t *>(stored));
	if (type == GGUF_TYPE_INT32)
		return numbers(static_cast<const int32_t *>(stored));
	if (type == GGUF_TYPE_UINT64)
		return numbers(static_cast<const uint64_t *>(stored));
	if (type == GGUF_TYPE_INT64)
		return numbers(static_cast<const int64_t *>(stored));
	throw std::runtime_error(std::format("{}: not whole numbers", key));
}

// A key's whole numbers as To. One that To cannot hold is a file this engine cannot use.
template <class To> static std::vector<To> numbers_of(const gguf_context *g, int64_t k, const std::string &key)
{
	std::vector<To> numbers;
	take_stored_numbers(g, k, key, [&](auto stored) {
		for (const auto number : stored) {
			if (!std::in_range<To>(number))
				throw std::runtime_error(std::format("{}: {} does not fit", key, number));
			numbers.push_back(static_cast<To>(number));
		}
	});
	return numbers;
}

int64_t GgufModel::key_i(const std::string &key, int64_t dflt) const
{
	const int64_t k = find_key(key);
	if (k < 0)
		return dflt;
	if (gguf_get_kv_type(keys_.get(), k) == GGUF_TYPE_ARRAY)
		throw std::runtime_error(std::format("{}: an array, not one number", key));
	return numbers_of<int64_t>(keys_.get(), k, key).front();
}

float GgufModel::key_f(const std::string &key, float dflt) const
{
	int64_t k = find_key(key);
	if (k < 0)
		return dflt;
	gguf_context *g = keys_.get();
	if (gguf_get_kv_type(g, k) == GGUF_TYPE_FLOAT32)
		return gguf_get_val_f32(g, k);
	if (gguf_get_kv_type(g, k) == GGUF_TYPE_FLOAT64)
		return static_cast<float>(gguf_get_val_f64(g, k));
	return static_cast<float>(key_i(key));
}

std::vector<int64_t> GgufModel::key_arr_i(const std::string &key) const
{
	const int64_t k = find_key(key);
	return k < 0 ? std::vector<int64_t>() : numbers_of<int64_t>(keys_.get(), k, key);
}

std::vector<uint64_t> GgufModel::key_arr_u(const std::string &key) const
{
	const int64_t k = find_key(key);
	return k < 0 ? std::vector<uint64_t>() : numbers_of<uint64_t>(keys_.get(), k, key);
}

void GgufModel::print_keys(FILE *f) const
{
	if (!keys_)
		throw std::logic_error("no model file is open");
	gguf_context *g = keys_.get();
	for (int64_t k = 0; k < gguf_get_n_kv(g); k++) {
		const char *key = gguf_get_key(g, k);
		if (strncmp(key, "tokenizer.", 10) == 0)
			continue;
		const gguf_type t = gguf_get_kv_type(g, k);
		const bool is_array = t == GGUF_TYPE_ARRAY;
		const gguf_type of = is_array ? gguf_get_arr_type(g, k) : t;  // an array's entries, or the value
		const bool is_floating = of == GGUF_TYPE_FLOAT32 || of == GGUF_TYPE_FLOAT64;
		if (of == GGUF_TYPE_STRING && is_array)
			std::println(f, "{} = <{} strings>", key, gguf_get_arr_n(g, k));
		else if (of == GGUF_TYPE_STRING)
			std::println(f, "{} = {}", key, gguf_get_val_str(g, k));
		else if (is_floating && is_array) {
			std::print(f, "{} = [", key);
			const void *d = gguf_get_arr_data(g, k);
			for (size_t i = 0; i < gguf_get_arr_n(g, k); i++)
				std::print(f, "{}{:g}", i ? ", " : "",
					of == GGUF_TYPE_FLOAT32 ? static_cast<double>(static_cast<const float *>(d)[i])
								: static_cast<const double *>(d)[i]);
			std::println(f, "]");
		} else if (is_floating)
			std::println(f, "{} = {:g}", key, key_f(key));
		else {  // whole numbers, each as it is stored
			std::string numbers;
			take_stored_numbers(g, k, key, [&](auto stored) {
				for (const auto number : stored)
					numbers += std::format("{}{}", numbers.empty() ? "" : ", ", number);
			});
			if (is_array)
				std::println(f, "{} = [{}]", key, numbers);
			else
				std::println(f, "{} = {}", key, numbers);
		}
	}
}

const TensorInfo *TensorIndex::find(const std::string &name) const
{
	auto it = tensors.find(name);
	return it == tensors.end() ? nullptr : &it->second;
}

const TensorInfo &TensorIndex::get(const std::string &name) const
{
	const TensorInfo *t = find(name);
	if (!t)
		throw std::runtime_error(std::format("tensor {} not in the model", name));
	return *t;
}

}  // namespace model
