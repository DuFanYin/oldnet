// Tests of the simulation's made-up model (simulator/cluster/fake_model.h): the digests the reference works out without
// making the bytes are the digests of the bytes the nodes' compute side makes, whatever a value's or a slice's size (a
// slice of 9 to 15 bytes: the last word read begins inside the hash).
#include <cstdint>
#include <vector>

#include "tests/simulator/harness.h"
#include "simulator/cluster/fake_model.h"

namespace simulator {

TEST(digest_of_bytes_is_of_the_bytes)
{
	for (size_t n = 0; n <= 40; n++)
		for (uint64_t h : { 0x0123456789abcdefULL, 0xffffffffffffffffULL, 1ULL })
			CHECK(digest_of_bytes(h, n) == digest(bytes(h, n)));
}

// a partial sum's slices of what is added, of every size up to 5 words and more: what the reference says of each
// slice (digest_of_slice) is the digest of that slice of partial_value's bytes
TEST(digest_of_slice_is_of_the_slice)
{
	for (int P : { 1, 3, 16 })
		for (size_t n = 0; n <= 4 * 5 * 16 + 8; n += 4)
			for (size_t own : { (size_t)0, (size_t)512 }) {
				const uint64_t h = 0x9e3779b97f4a7c15ULL ^ n;
				const std::vector<char> d = partial_value(h, own + n, own, P);
				for (int s = 0; s < P; s++) {
					const protocol::ByteRange sl = protocol::slice_of(n, s, P);
					CHECK(digest_of_slice(h, n, s, P) == digest(d.data() + own + sl.at, sl.size));
				}
			}
}

}	// namespace simulator
