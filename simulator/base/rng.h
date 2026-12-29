// Random numbers (splitmix64). Each use has its own stream, seeded from the run's seed, so that one more draw for one
// use does not change the others.
#pragma once
#include <concepts>
#include <cstdint>

#include "common/hash.h"

namespace simulator {

// Two numbers in one: the seed of a stream, or a hash. salt: any whole number; a negative one is extended by its sign.
inline uint64_t mix64(uint64_t seed, std::integral auto salt)
{
	const uint64_t bits = static_cast<uint64_t>(salt);
	return common::mix_bits(seed ^ (bits + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2)));
}

// A number from 0 to count - 1 made of `random`. count > 0.
inline int below(uint64_t random, int count) { return static_cast<int>(random % static_cast<uint64_t>(count)); }

struct Rng {
	uint64_t state;
	explicit Rng(uint64_t seed = 0)
		: state(seed)
	{
	}
	uint64_t next() { return common::mix_bits(state += 0x9e3779b97f4a7c15ULL); }
	double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

}  // namespace simulator
