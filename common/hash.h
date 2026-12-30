// The two hashes that the code uses, each written once: FNV-1a over bytes, and the last steps of SplitMix64, which
// mix a number's bits well enough to xor many of them together.
#pragma once
#include <concepts>
#include <cstdint>
#include <span>

namespace common {

inline constexpr uint64_t fnv1a_offset = 14695981039346656037ull, fnv1a_prime = 1099511628211ull;

// FNV-1a, a byte at a time.
struct Fnv1a {
	uint64_t value = fnv1a_offset;
	constexpr void add(uint8_t byte) { value = (value ^ byte) * fnv1a_prime; }
	constexpr void add_bytes(std::span<const char> bytes)
	{
		for (const char byte : bytes)
			add(static_cast<uint8_t>(byte));
	}
	constexpr void add_number(std::integral auto number)  // as 64 bits: its eight bytes, the lowest first
	{
		const auto bits = static_cast<uint64_t>(number);
		for (int k = 0; k < 8; k++)
			add(static_cast<uint8_t>(bits >> (8 * k)));
	}
};

constexpr uint64_t fnv1a(std::span<const char> bytes)
{
	Fnv1a hash;
	hash.add_bytes(bytes);
	return hash.value;
}

// The last steps of SplitMix64.
constexpr uint64_t mix_bits(uint64_t z)
{
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
	return z ^ (z >> 31);
}

}  // namespace common
