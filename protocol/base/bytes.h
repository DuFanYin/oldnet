// A value's bytes: how they are shared, and how their int32 fields are appended and read. They are little-endian, as
// the host must be (protocol/base/names.h asserts it).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace protocol {

// A value's bytes, which whoever holds the value shares and nobody changes.
using SharedBytes = std::shared_ptr<const std::vector<char>>;
inline SharedBytes share(std::vector<char> &&bytes)
{
	return std::make_shared<const std::vector<char>>(std::move(bytes));
}

// The same bytes under a count of their own. What is copied or cut from the handle returned counts there, and nothing
// else that holds the bytes does: so the count says who still holds them through this one handle. The bytes last as
// long as anybody holds them either way.
inline SharedBytes share_with_own_count(const SharedBytes &bytes)
{
	return SharedBytes(bytes.get(), [bytes](const std::vector<char> *) {});
}
// Whether anybody besides this handle holds the bytes through it or a copy of it.
inline bool is_held_by_others(const SharedBytes &handle) { return handle.use_count() > 1; }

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
