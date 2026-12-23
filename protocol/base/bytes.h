// An int32 in a value's bytes, as every node writes and reads it: at the end of them, or at `at` (0 past their end).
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
