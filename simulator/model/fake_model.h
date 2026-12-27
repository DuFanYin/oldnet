// The simulation's made-up model: everything a step gives is a hash of what went in, so any node computing a shard's
// step gives the same bits, a KV cache that missed anything gives other bits, and the tokens do not depend on timing.
// Used by the nodes' compute side (node/compute.cpp) and the reference (reference.cpp). A shard's partial sum is
// said in its own bytes and in each of the P slices of the rest (protocol/base/reduce.h, slice_of), so the sum is the
// same bits whether added whole or slice by slice; a step's token is the best of the shards' best rows of the head.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "device/devices.h"
#include "protocol/base/reduce.h"
#include "protocol/base/settings.h"
#include "simulator/base/rng.h"

namespace simulator {

// The protocol's own work, in instructions, on average: what the runtime counts as it goes, which the simulation's time
// cannot hang on. An input that may change what a node knows has it look at all it has to do (Node::settle): a message
// that says something, a tick, the compute's or the storage's answer. It grows with the layout (what each step waits for,
// so with a stage's width). A piece of a value comes in a datagram of its own that says nothing else
// (protocol/transport/datagram.h, encode_piece). One taken in of a value a request's steps take is its bytes put in
// their place, and the node looking at all it has to do once the value is whole (piece_in); one of a shard's weights or
// of a stage's tables is put in its place, and little more (bulk_in). One given is its bytes read, once more for the
// parity, and written out (bulk_out, in whatever input it goes). A layout's profile has its own, as simulate
// --protocol-cost counts them on it. Averages are all that is charged: --protocol-cost says how a kind's inputs spread
struct ProtocolWork {
	uint64_t message = 0, tick = 0, call = 0, piece_in = 0, bulk_in = 0, bulk_out = 0, noted = 0;
};

// The model a node computes: a step is its all-reduces and one stretch more; its values' sizes; a shard's
// bytes; the tables' rows; the process's memory; the protocol's work an input. The defaults are test constants for small layouts (which
// no real shard fits; the protocol's work as simulate --protocol-cost counts it on the suite's, 3 x 3 with two nodes a
// shard, a request of 40 tokens without a fault); a layout of the real model takes its profile (model-info
// --sim-profile, simulate --profile).
struct FakeModel {
	ProtocolWork work = { .message = 13900, .tick = 11300, .call = 35200, .piece_in = 3000, .bulk_in = 1900, .bulk_out = 10900, .noted = 450 };
	int allreduces = 2;			// a step's, but the head's
	// a layout of the real model, by stage: the all-reduces a step waits at, each a token's own bytes and those added
	// (empty: allreduces a step, the last of a stage before the last handed on, of partial_bytes with own_bytes own)
	std::vector<std::vector<protocol::AllreduceBytes>> stage_allreduces;
	double step_ms = 260;			// a step of one token on a shard, but its rows of the head
	std::vector<double> stage_ms;		// ... by stage (empty: step_ms on each): in a layout's profile what its memory reads of
						// the weights, which a rule reckons,
	std::vector<double> stage_ops_ms;	// ... and what its ops take beyond that, by stage, as measured (empty: nothing)
	double token_ms = 13;			// each token more of a step (a prompt's)
	std::vector<double> stage_token_ms;	// ... by stage, as measured (empty: token_ms on each)
	std::vector<double> stage_tail_ms;	// with a handoff, what of a step's time comes after what the stage hands on is made:
						// its partial sum of the handoff, by stage, as measured of one token (empty: nothing)
	size_t hidden_bytes = 32768;		// what a stage hands on, a token
	size_t handed_bytes = 32784;		// ... with a handoff, but the handoff's sum
	size_t partial_bytes = 8192;		// a partial sum, a token
	size_t own_bytes = 0;			// ... of it the node's own, which the sum takes as it is
	int vocab = 248320;
	size_t head_in_bytes = 8192;		// the head's input a token
	double head_ms = 12;			// a shard's rows of the head: its memory's read of them
	double cb_ms = 0.05;			// an answer reaches the protocol up to this long later, at random (a real node's: 0.022 ms on
						// average, from the thread that computes to the protocol's)
	bool warm = true;			// the run starts with every home shard read
	double mem_base = 168, mem_tok_kb = 224, graph_mb = 1, kv_cache_kb = 6;	// a process's memory, MiB
	double shard_mb = 30;			// a shard's weights as a storage holds them: read of it to load the shard, pulled of the nodes that hold it
	double tables_mb = 30;			// the tables a stage reads, as a storage holds them, pulled alike
	int rows_embd = 1, rows_ple = 16;	// a token's rows of the tables, and their bytes
	double row_embd_bytes = 2176, row_ple_bytes = 72;
	int rows_history = 2;			// the tokens before a step's its PLE rows are of (the n-grams': ple_ngram - 1)
	// a step of T tokens on stage g, on a device so much slower than the nominal one: the weights are read once, whatever the
	// tokens, and all else is its ops'
	double ms_of(int g, int T = 1, const device::Slower &slower = {}) const
	{
		auto of = [g](const std::vector<double> &by_stage, double each) { return g >= 0 && g < (int)by_stage.size() ? by_stage[(size_t)g] : each; };
		return slower.reads * of(stage_ms, step_ms) + slower.ops * of(stage_ops_ms, 0) + slower.ops * of(stage_token_ms, token_ms) * (T - 1);
	}
	// a step's rows of the tables, of T tokens (the simulation's stage 0 reads both): how many, and their bytes as stored
	uint64_t rows_of(int T) const { return (uint64_t)T * (uint64_t)(rows_embd + rows_ple); }
	uint64_t rows_bytes(int T) const { return (uint64_t)((double)T * (rows_embd * row_embd_bytes + rows_ple * row_ple_bytes)); }
};

// A model's profile on a layout (model-info --sim-profile): "key value" lines of FakeModel's fields, # comments; a
// step's times lists, by stage; "stages N", then "allreduce G OWN ADDED" for each all-reduce a
// step of stage G waits at, in order (bytes a token)
// (std::invalid_argument: a file it cannot read, a line not of a key and its value; said with the path)
void read_profile(FakeModel &m, const std::string &path);

// Of a value's bytes: their number, and words sampled over the whole of them (the first 64 bytes, a
// word every 256 after, the last), so that a value cut short, run on or changed anywhere in its
// length gives another digest. word(i): the 8 bytes at offset i.
template <class Word> inline uint64_t digest_words(size_t n, Word word)
{
	uint64_t h = 0x84222325cbf29ce4ULL ^ n;
	size_t last = SIZE_MAX;
	for (size_t i = 0; i + 8 <= n; i += i < 64 ? 8 : 256)
		h = mix64(h, word(last = i));
	if (n >= 8 && last != n - 8)
		h = mix64(h, word(n - 8));
	return h;
}
inline uint64_t digest(const char *p, size_t n)
{
	return digest_words(n, [p](size_t i) {
		uint64_t x;
		memcpy(&x, p + i, 8);
		return x;
	});
}
inline uint64_t digest(const std::vector<char> &d) { return digest(d.data(), d.size()); }

// a value of n bytes that says h: h, then zeros
inline std::vector<char> bytes(uint64_t h, size_t n)
{
	std::vector<char> d(n < 8 ? 8 : n, 0);
	memcpy(d.data(), &h, 8);
	return d;
}
// the 8 bytes at offset i of a value whose first k bytes are h's first k (k at most 8), the rest zeros: what
// digest_words reads of it without making it. The last word it reads may begin inside h (a value of 9 to 15 bytes)
inline uint64_t word_of(uint64_t h, size_t k, size_t i)
{
	unsigned char b[16] = {};
	memcpy(b, &h, k < 8 ? k : 8);
	uint64_t x = 0;
	if (i < 8)
		memcpy(&x, b + i, 8);
	return x;
}
// the digest of bytes(h, n), without making them
inline uint64_t digest_of_bytes(uint64_t h, size_t n)
{
	return digest_words(n < 8 ? 8 : n, [h](size_t i) { return word_of(h, 8, i); });
}

inline uint64_t kv_cache0(int shard, uint32_t request) { return mix64(mix64(0x5ea7, (uint64_t)shard), request); }

// the step's input: hidden_digest is 0 for stage 0
inline uint64_t input(int32_t pos, const std::vector<int32_t> &tokens, uint64_t hidden_digest)
{
	uint64_t d = mix64(0x1297, (uint64_t)pos);
	for (int32_t t : tokens)
		d = mix64(d, (uint64_t)(uint32_t)t);
	return mix64(d, hidden_digest);
}
inline uint64_t partial(uint64_t kv_cache, uint64_t acc, int allreduce) { return mix64(mix64(kv_cache, acc), (uint64_t)allreduce); }

// what n bytes that say h say: h, as much of it as they hold
inline uint64_t head_of(uint64_t h, size_t n)
{
	uint64_t x = 0;
	memcpy(&x, &h, n < 8 ? n : 8);
	return x;
}
inline void put(std::vector<char> &d, size_t at, size_t n, uint64_t h) { memcpy(d.data() + at, &h, n < 8 ? n : 8); }
// what a partial sum's own bytes say, of the partial sum's hash h
constexpr uint64_t own_salt = 0x6f776e;
// a partial sum of n bytes, its first own bytes its own, that says h: in its own, h mixed with own_salt; in each of the
// P slices of the rest, h mixed with the slice's number; each then zeros
inline std::vector<char> partial_value(uint64_t h, size_t n, size_t own, int P)
{
	std::vector<char> d(n < 8 ? 8 : n, 0);
	if (own)
		put(d, 0, own, mix64(h, own_salt));
	for (int s = 0; s < P; s++) {
		const protocol::ByteRange sl = protocol::slice_of(n - own, s, P);
		put(d, own + sl.at, sl.size, mix64(h, (uint64_t)s));
	}
	return d;
}
// the digest of slice s of what is added of partial_value(h, ., ., P), n bytes, without making them
inline uint64_t digest_of_slice(uint64_t h, size_t n, int s, int P)
{
	const protocol::ByteRange sl = protocol::slice_of(n, s, P);
	const uint64_t x = mix64(h, (uint64_t)s);
	return digest_words(sl.size, [x, k = sl.size](size_t i) { return word_of(x, k, i); });
}
// what slice s of the sum says, of that slice (n bytes) of each partial sum in rank order
inline uint64_t slice_sum(const std::vector<const char *> &slices, size_t n)
{
	uint64_t h = 0;
	for (const char *p : slices)
		h = mix64(h, digest(p, n));
	return h;
}
// What is added of partial sums (in: each one's added bytes, in rank order), n bytes from `at` of each: a value of n
// bytes that says slice_sum of them, put at `at` of out. add_range of each slice of what is added (slice_of) is the
// sum's (protocol/base/reduce.h's reduce_with); add_range of a slice alone is that slice of the sum.
inline void add_range(char *out, const std::vector<const char *> &in, size_t at, size_t n)
{
	std::vector<const char *> ps;
	for (const char *p : in)
		ps.push_back(p + at);
	const uint64_t h = slice_sum(ps, n);
	memcpy(out + at, &h, n < 8 ? n : 8);
}
inline void add_sliced(char *out, const std::vector<const char *> &in, size_t n, int P)
{
	for (int s = 0; s < P; s++) {
		const protocol::ByteRange sl = protocol::slice_of(n, s, P);
		add_range(out, in, sl.at, sl.size);
	}
}
// what a sum says: what each of the P nodes' own bytes says (own each), then each of the P slices of the rest
inline uint64_t sum_said(const std::vector<char> &sum, size_t own, int P)
{
	uint64_t h = 0;
	auto said = [&](size_t at, size_t n) {
		uint64_t x = 0;
		memcpy(&x, sum.data() + at, n < 8 ? n : 8);
		h = mix64(h, x);
	};
	for (int k = 0; k < P && own; k++)
		said((size_t)k * own, own);
	const size_t rest = sum.size() - (size_t)P * own;
	for (int s = 0; s < P; s++) {
		const protocol::ByteRange sl = protocol::slice_of(rest, s, P);
		said((size_t)P * own + sl.at, sl.size);
	}
	return h;
}
inline uint64_t hidden(uint64_t acc) { return mix64(acc, 0x41dd); }
inline uint64_t head_input(uint64_t acc) { return mix64(acc, 0x4ead); }
inline uint64_t next_kv_cache(uint64_t kv_cache, uint64_t acc) { return mix64(kv_cache, acc); }

// the best token of the rows of the head shard q of S has, of the head's input (its bytes' digest)
inline protocol::LocalArgmax head(uint64_t input, int q, int S, int vocab)
{
	const uint64_t h = mix64(mix64(input, 0x7031), (uint64_t)q);
	const int chunk = vocab / (S < 1 ? 1 : S);
	return protocol::LocalArgmax{ (int32_t)(h % (uint64_t)chunk) + q * chunk, (float)((h >> 40) & 0xffff) / 65536.0f };
}

}	// namespace simulator
