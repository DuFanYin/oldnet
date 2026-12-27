// An int32 field in a value's bytes, little-endian (the host's order: names.h asserts it): put_int appends one; int_at
// reads one, 0 if it would pass the end.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace protocol {

inline void put_int(std::vector<char> &b, int32_t v)
{
	const size_t n = b.size();
	b.resize(n + 4);
	memcpy(b.data() + n, &v, 4);
}

inline int32_t int_at(const std::vector<char> &b, size_t at)
{
	int32_t v = 0;
	if (at + 4 <= b.size())
		memcpy(&v, b.data() + at, 4);
	return v;
}

}	// namespace protocol
