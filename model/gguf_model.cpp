#include "model/gguf_model.h"

#include <cstdio>
#include <cstring>
#include <format>
#include <print>
#include <stdexcept>

#include "ggml.h"
#include "gguf.h"

namespace model {

GgufModel::~GgufModel()
{
	drop_metadata();
	for (ggml_context *c : metas)
		ggml_free(c);
}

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

void GgufModel::open(const std::string &first)
{
	int n = 1;
	for (int i = 0; i < n; i++) {
		std::string path = i == 0 ? first : file_path(first, i, n);
		ggml_context *meta = nullptr;
		gguf_init_params params = { /*no_alloc*/ true, &meta };
		gguf_context *g = gguf_init_from_file(path.c_str(), params);
		if (!g)
			throw std::runtime_error(std::format("cannot read GGUF {}", path));
		paths.push_back(path);
		files.push_back(g);
		metas.push_back(meta);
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
			tensors[name] = { i, data + gguf_get_tensor_offset(g, t), ggml_nbytes(tm), tm };
		}
	}
}

void GgufModel::drop_metadata()
{
	for (gguf_context *&g : files) {
		if (g)
			gguf_free(g);
		g = nullptr;
	}
}

static int64_t kv_index(const GgufModel &m, const std::string &key)
{
	if (m.files.empty() || !m.files[0])
		throw std::logic_error(
			std::format("{}: the model's metadata is not there (dropped after the load)", key));
	return gguf_find_key(m.files[0], key.c_str());
}

bool GgufModel::has_key(const std::string &key) const { return kv_index(*this, key) >= 0; }

int64_t GgufModel::key_i(const std::string &key, int64_t dflt) const
{
	int64_t k = kv_index(*this, key);
	if (k < 0)
		return dflt;
	gguf_context *g = files[0];
	switch (gguf_get_kv_type(g, k)) {
	case GGUF_TYPE_UINT8:
		return gguf_get_val_u8(g, k);
	case GGUF_TYPE_INT8:
		return gguf_get_val_i8(g, k);
	case GGUF_TYPE_UINT16:
		return gguf_get_val_u16(g, k);
	case GGUF_TYPE_INT16:
		return gguf_get_val_i16(g, k);
	case GGUF_TYPE_UINT32:
		return gguf_get_val_u32(g, k);
	case GGUF_TYPE_INT32:
		return gguf_get_val_i32(g, k);
	case GGUF_TYPE_UINT64:
		return (int64_t)gguf_get_val_u64(g, k);
	case GGUF_TYPE_INT64:
		return gguf_get_val_i64(g, k);
	case GGUF_TYPE_BOOL:
		return gguf_get_val_bool(g, k);
	default:
		throw std::runtime_error(std::format("{}: not an integer", key));
	}
}

float GgufModel::key_f(const std::string &key, float dflt) const
{
	int64_t k = kv_index(*this, key);
	if (k < 0)
		return dflt;
	gguf_context *g = files[0];
	if (gguf_get_kv_type(g, k) == GGUF_TYPE_FLOAT32)
		return gguf_get_val_f32(g, k);
	if (gguf_get_kv_type(g, k) == GGUF_TYPE_FLOAT64)
		return (float)gguf_get_val_f64(g, k);
	return (float)key_i(key);
}

std::vector<int64_t> GgufModel::key_arr_i(const std::string &key) const
{
	std::vector<int64_t> out;
	int64_t k = kv_index(*this, key);
	if (k < 0)
		return out;
	gguf_context *g = files[0];
	if (gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY)
		return { key_i(key) };
	size_t n = gguf_get_arr_n(g, k);
	const void *d = gguf_get_arr_data(g, k);
	enum gguf_type et = gguf_get_arr_type(g, k);
	for (size_t i = 0; i < n; i++) {
		switch (et) {
		case GGUF_TYPE_UINT8:
			out.push_back(((const uint8_t *)d)[i]);
			break;
		case GGUF_TYPE_INT8:
		case GGUF_TYPE_BOOL:
			out.push_back(((const int8_t *)d)[i]);
			break;
		case GGUF_TYPE_UINT16:
			out.push_back(((const uint16_t *)d)[i]);
			break;
		case GGUF_TYPE_INT16:
			out.push_back(((const int16_t *)d)[i]);
			break;
		case GGUF_TYPE_UINT32:
			out.push_back(((const uint32_t *)d)[i]);
			break;
		case GGUF_TYPE_INT32:
			out.push_back(((const int32_t *)d)[i]);
			break;
		case GGUF_TYPE_UINT64:
			out.push_back((int64_t)((const uint64_t *)d)[i]);
			break;
		case GGUF_TYPE_INT64:
			out.push_back(((const int64_t *)d)[i]);
			break;
		default:
			throw std::runtime_error(std::format("{}: not an integer array", key));
		}
	}
	return out;
}

void GgufModel::print_keys(FILE *f) const
{
	if (files.empty() || !files[0])
		throw std::logic_error("the model's metadata is not there (dropped after the load)");
	gguf_context *g = files[0];
	for (int64_t k = 0; k < gguf_get_n_kv(g); k++) {
		const char *key = gguf_get_key(g, k);
		if (strncmp(key, "tokenizer.", 10) == 0)
			continue;
		enum gguf_type t = gguf_get_kv_type(g, k);
		if (t == GGUF_TYPE_STRING)
			std::println(f, "{} = {}", key, gguf_get_val_str(g, k));
		else if (t == GGUF_TYPE_ARRAY) {
			std::vector<int64_t> v;
			enum gguf_type et = gguf_get_arr_type(g, k);
			if (et == GGUF_TYPE_STRING) {
				std::println(f, "{} = <{} strings>", key, gguf_get_arr_n(g, k));
				continue;
			}
			if (et == GGUF_TYPE_FLOAT32 || et == GGUF_TYPE_FLOAT64) {
				std::print(f, "{} = [", key);
				const void *d = gguf_get_arr_data(g, k);
				for (size_t i = 0; i < gguf_get_arr_n(g, k); i++)
					std::print(f, "{}{:g}", i ? ", " : "",
						et == GGUF_TYPE_FLOAT32 ? ((const float *)d)[i]
									: ((const double *)d)[i]);
				std::println(f, "]");
				continue;
			}
			v = key_arr_i(key);
			std::print(f, "{} = [", key);
			for (size_t i = 0; i < v.size(); i++)
				std::print(f, "{}{}", i ? ", " : "", v[i]);
			std::println(f, "]");
		} else if (t == GGUF_TYPE_FLOAT32 || t == GGUF_TYPE_FLOAT64)
			std::println(f, "{} = {:g}", key, key_f(key));
		else
			std::println(f, "{} = {}", key, key_i(key));
	}
}

const TensorInfo *GgufModel::find(const std::string &name) const
{
	auto it = tensors.find(name);
	return it == tensors.end() ? nullptr : &it->second;
}

const TensorInfo &GgufModel::get(const std::string &name) const
{
	const TensorInfo *t = find(name);
	if (!t)
		throw std::runtime_error(std::format("tensor {} not in the model", name));
	return *t;
}

}  // namespace model
