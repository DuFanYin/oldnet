// Random numbers (splitmix64). Each use has its own stream, seeded from the run's seed, so that one more draw for one
// use does not change the others. mix64 combines two numbers into one: the seed of a stream, or a hash of the made-up
// model.
#pragma once
#include <cstdint>

namespace simulator {

// The last steps of splitmix64: each bit of z changes about half the bits of the result.
inline uint64_t finalize(uint64_t z)
{
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

inline uint64_t mix64(uint64_t a, uint64_t b)
{
	return finalize(a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2)));
}

struct Rng {
	uint64_t state;
	explicit Rng(uint64_t seed = 0)
		: state(seed)
	{
	}
	uint64_t next() { return finalize(state += 0x9e3779b97f4a7c15ULL); }
	double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

}  // namespace simulator
