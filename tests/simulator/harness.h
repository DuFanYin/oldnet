// What the simulator's tests share.
#pragma once
#include <cstdint>
#include <vector>

#include "tests/check.h"

namespace simulator {

// A hash of every byte (FNV-1a). Not the fake model's own digest, which a test must not rely on.
inline uint64_t hash_of_bytes(const std::vector<char> &bytes)
{
	uint64_t hash = 14695981039346656037ULL;
	for (const char byte : bytes)
		hash = (hash ^ (unsigned char)byte) * 1099511628211ULL;
	return hash;
}

}  // namespace simulator
