// A tensor's data as values of one type. ggml keeps the data as bytes behind a void pointer, and says where a row or a
// plane of it begins as a number of bytes (the tensor's nb).
#pragma once
#include <cstddef>

#include "ggml.h"

namespace model {

// The data from so many bytes in. T says whether it is written to: float, or const float.
template <class T> T *data_at(const ggml_tensor *tensor, size_t byte_offset = 0)
{
	// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): a tensor's bytes as values, here alone
	return reinterpret_cast<T *>(static_cast<char *>(tensor->data) + byte_offset);
}

}  // namespace model
