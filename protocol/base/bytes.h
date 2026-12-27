// Appends and reads an int32 field in a value's bytes, little-endian. The host must be little-endian too (names.h
// asserts it).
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

// 0 if the field would pass the end.
inline int32_t read_int(const std::vector<char> &bytes, size_t offset)
{
	int32_t value = 0;
	if (offset + 4 <= bytes.size())
		memcpy(&value, bytes.data() + offset, 4);
	return value;
}

}  // namespace protocol
