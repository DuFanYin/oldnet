// A value's bytes: how they are shared, and how their int32 fields are appended and read. They are little-endian, as
// the host must be (protocol/base/names.h asserts it).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace protocol {

// A value's bytes, which whoever holds the value shares and nobody changes.
using SharedBytes = std::shared_ptr<const std::vector<char>>;

inline void append_int(std::vector<char> &bytes, int32_t value)
{
	const size_t size = bytes.size();
	bytes.resize(size + 4);
	memcpy(bytes.data() + size, &value, 4);
}

// 0 if the field would pass the end of the bytes.
inline int32_t read_int(const std::vector<char> &bytes, size_t offset)
{
	int32_t value = 0;
	if (offset + 4 <= bytes.size())
		memcpy(&value, bytes.data() + offset, 4);
	return value;
}

}  // namespace protocol
