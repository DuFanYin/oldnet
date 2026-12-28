// What the simulator's tests share.
#pragma once
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "common/hash.h"
#include "simulator/run/options.h"
#include "tests/check.h"

namespace simulator {

// A hash of every byte (FNV-1a). Not the fake model's own digest, which a test must not rely on.
inline uint64_t hash_of_bytes(const std::vector<char> &bytes) { return common::fnv1a(bytes); }

// These options with the arguments added, which must be valid.
inline SimulateOptions with_arguments(SimulateOptions options, const std::vector<std::string> &arguments)
{
	const std::expected<void, std::string> parsed = parse(options, arguments);
	CHECK(parsed, parsed.error());
	return options;
}

}  // namespace simulator
