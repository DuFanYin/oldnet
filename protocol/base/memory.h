// What an allocation costs, for the memory budgets: each unit states the most it takes (max_memory_bytes) from the
// sizes of its own types. tests/protocol/node/held_memory_test.cpp compares these with what the allocator hands out.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace protocol {

// What malloc takes for a block of this many bytes (glibc: 8 bytes before it, in steps of 16, at least 32).
constexpr uint64_t allocated_bytes(uint64_t bytes) { return std::max<uint64_t>(32, (bytes + 8 + 15) / 16 * 16); }

// What an entry of a std::map or std::set takes, with its node's header. Value: the container's value_type.
constexpr uint64_t tree_header_bytes = 4 * sizeof(void *);
template <class Value> constexpr uint64_t tree_entry_bytes = allocated_bytes(tree_header_bytes + sizeof(Value));

// A std::vector that grew by push_back has room for up to twice its elements.
constexpr uint64_t growth = 2;

}  // namespace protocol
