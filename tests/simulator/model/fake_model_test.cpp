// Tests of the made-up model's values (simulator/model/fake_values.h). The reference works out digests without
// producing the bytes. They must be the digests of the bytes that the nodes' compute side produces, whatever the size
// of a value or a slice. In a slice of 9 to 15 bytes the last word that is read begins inside the hash.
//
// The compute side is checked against the reference, but both produce their values with these functions. If a function
// were weakened, for example a digest that reads less of a value, they would still agree and no run would show it. So
// some results are written down here. They change only when the made-up model is changed on purpose.
#include <cstdint>
#include <string>
#include <vector>

#include "simulator/model/fake_values.h"
#include "tests/simulator/harness.h"

namespace simulator {

TEST(fake_model_digest_of_value_is_that_of_the_made_value)
{
	for (size_t size = 0; size <= 40; size++)
		for (uint64_t hash : { 0x0123456789abcdefULL, 0xffffffffffffffffULL, 1ULL })
			CHECK(digest_of_value(hash, size) == digest(make_value(hash, size)));
}

// What the reference says of a slice (digest_of_slice) is the digest of that slice of make_partial_sum's bytes, for
// slices of all sizes up to five words and more.
TEST(fake_model_digest_of_slice_is_that_of_the_made_slice)
{
	for (int P : { 1, 3, 16 })
		for (size_t added = 0; added <= 4 * 5 * 16 + 8; added += 4)
			for (size_t own : { (size_t)0, (size_t)512 }) {
				const uint64_t hash = 0x9e3779b97f4a7c15ULL ^ added;
				const std::vector<char> bytes = make_partial_sum(hash, own + added, own, P);
				for (int slice = 0; slice < P; slice++) {
					const protocol::ByteRange slice_range = protocol::slice_range(added, slice, P);
					CHECK(digest_of_slice(hash, added, slice, P) ==
						digest(bytes.data() + own + slice_range.offset, slice_range.size));
				}
			}
}

// Bytes that are never zero and differ from their neighbours.
static std::vector<char> patterned(size_t size)
{
	std::vector<char> bytes(size);
	for (size_t i = 0; i < size; i++)
		bytes[i] = (char)(1 + (i * 7 + i / 251) % 255);
	return bytes;
}

// The first 64 bytes, one word every 256 bytes after them, and the last word: 41 words of 8192 bytes.
TEST(fake_model_digest_changes_with_every_byte_it_samples)
{
	std::vector<char> bytes = patterned(8192);
	const uint64_t unchanged = digest(bytes);
	int sampled = 0;
	for (char &byte : bytes) {
		byte ^= 1;
		sampled += digest(bytes) != unchanged;
		byte ^= 1;
	}
	CHECK(sampled == 41 * 8);
}

TEST(fake_model_digest_gives_the_numbers_written_down)
{
	CHECK(digest(patterned(5)) == 0x84222325cbf29ce1ULL);
	CHECK(digest(patterned(8)) == 0xddc0fd0468d6e41fULL);
	CHECK(digest(patterned(100)) == 0xb578b3e980c36606ULL);
	CHECK(digest(patterned(100000)) == 0x4f599fd742a62272ULL);
}

TEST(fake_model_hashes_give_the_numbers_written_down)
{
	const uint64_t kv_cache = empty_kv_cache_hash(2, 1);
	CHECK(kv_cache == 0x353c8036852e7496ULL);
	const uint64_t running_hash = step_input_hash(5, { 11, 12, 13 }, 0x1234);
	CHECK(running_hash == 0xd49b7115ed7b1309ULL);
	CHECK(partial_sum_hash(kv_cache, running_hash, 1) == 0x5e4b435c9c072746ULL);
	CHECK(next_kv_cache_hash(kv_cache, running_hash) == 0x57fc3cafc40817e0ULL);
	CHECK(hidden_state_hash(running_hash) == 0xca92c48630f45f89ULL);
	CHECK(head_input_hash(running_hash) == 0x2f8397b905d7ba46ULL);
	const protocol::LocalArgmax best = fake_argmax(running_hash, 1, 4, 1000);
	CHECK(best.token == 258);
	CHECK(best.logit == 7825.0f / 65536);
}

// Three partial sums of 100 own and 900 added bytes, added in three slices.
TEST(fake_model_sums_to_the_bytes_written_down)
{
	const size_t own = 100, added = 900;
	const int P = 3;
	std::vector<std::vector<char>> partial_sums;
	for (uint64_t hash : { 0x0123456789abcdefULL, 0xfedcba9876543210ULL, 0x5555555555555555ULL })
		partial_sums.push_back(make_partial_sum(hash, own + added, own, P));
	CHECK(hash_of_bytes(partial_sums[0]) == 0x059bb58220b39036ULL);
	CHECK(digest_of_slice(0x0123456789abcdefULL, added, 1, P) == 0xf120c2414cf49a00ULL);
	const auto add = [](char *out, const std::vector<const char *> &added_bytes, size_t size) {
		sum_by_slices(out, added_bytes, size, P);
	};
	const std::vector<char> sum = protocol::sum_partial_sums_with(partial_sums, added, add).value();
	CHECK(sum.size() == 3 * own + added);
	CHECK(hash_of_bytes(sum) == 0xd1e239c29e030381ULL);
	CHECK(digest_of_sum(sum, own, P) == 0x184b4bc67984b7e3ULL);
}

}  // namespace simulator
