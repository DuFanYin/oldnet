// Appends and reads the int32 fields of a value's bytes. They are little-endian, as the host must be
// (protocol/base/names.h asserts it).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace protocol {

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
