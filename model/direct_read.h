// The model's files as a load reads them: straight from the disk, into one buffer.
#pragma once
#include <cstddef>
#include <string>
#include <vector>

#include "common/indexed_vector.h"

namespace model {

// Each file is opened at its first read, and closed with this. A read goes past the page cache (O_DIRECT, whole aligned
// blocks around the bytes), so a load leaves nothing in memory but its own copy. Where O_DIRECT is refused, it is an
// ordinary read whose pages are then dropped from the cache.
class DirectFiles {
public:
	// buffer_bytes: of the one aligned buffer that every read goes through, made once: the most that a read takes
	// (buffer_bytes_for).
	DirectFiles(const std::vector<std::string> &paths, size_t buffer_bytes);
	~DirectFiles();
	DirectFiles(const DirectFiles &) = delete;
	DirectFiles &operator=(const DirectFiles &) = delete;

	// Where the bytes are, in the buffer: until the next read.
	const char *read(int file, size_t offset, size_t n);
	// The most that a read of n bytes takes of the buffer: whole aligned blocks around them.
	static size_t buffer_bytes_for(size_t n) { return (n + alignment - 1) / alignment * alignment + alignment; }

private:
	static constexpr size_t alignment = 4096;
	const common::IndexedVector<std::string> paths_;
	char *buffer_ = nullptr;
	size_t buffer_bytes_ = 0;
	common::IndexedVector<int> fds_;
	common::IndexedVector<bool> is_direct_;
};

}  // namespace model
