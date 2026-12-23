// An all-reduce's arithmetic: the one convention the compute side (model/, runtime/), the protocol (protocol/: how a
// partial sum's slices go on the wire) and the simulation's made-up model (simulator/) share (docs/compute.md, Split
// layers).
//
// A partial sum is its node's own bytes, which the sum takes as they are, in rank order (the node's share of a value
// put together), then the bytes that are added: whole 4-byte words, added word by word in rank order (floats on the
// compute side; the simulation's model combines them its own way, slice by slice). What is added may go in P slices
// (slice_of): slice s of the sum is slice s of the partial sums added, so the P slices of the sum, their own bytes in
// rank order and then their added bytes one after another, are the sum (join_slices).
//
// The head's all-reduce is of bests: a token and its logit, 8 bytes; a partial sum is one or more of them, and the sum
// is the best of them all, the highest logit and of equals the lowest token, whatever their order (argmax_of).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace protocol {

struct ByteRange {
	size_t at, size;
};

// Slice s of P of `bytes` bytes that are added (whole 4-byte words): its first byte and its size
inline ByteRange slice_of(size_t bytes, int s, int P)
{
	const size_t words = bytes / 4, a = words * (size_t)s / (size_t)P, b = words * (size_t)(s + 1) / (size_t)P;
	return ByteRange{ 4 * a, 4 * (b - a) };
}

// P partial sums' added floats, n each, added in rank order: the first, then each next one added to it. Every node adds
// them so and gets the same bits; the reference does the same.
inline void add_partials(float *out, const std::vector<const float *> &partials, size_t n)
{
	for (size_t i = 0; i < n; i++)
		out[i] = partials[0][i];
	for (size_t r = 1; r < partials.size(); r++)
		for (size_t i = 0; i < n; i++)
			out[i] += partials[r][i];
}

// The sum of partial sums in rank order, each its own bytes and then the last `added` bytes, which are added: their own
// bytes one after another, then what is added, as add(out, in, added) combines it (in: each partial sum's added bytes, in
// rank order; out: the sum's). Partial sums of fewer bytes: none, and why says so. None given: none, why left as it is.
inline std::string not_added(size_t bytes, size_t added)
{
	return "a partial sum of " + std::to_string(bytes) + " bytes, of which " + std::to_string(added) + " to add";
}
template <class Add>
std::vector<char> reduce_with(const std::vector<std::vector<char>> &partials, size_t added, Add &&add, std::string &why)
{
	if (partials.empty())
		return {};
	for (const auto &p : partials)
		if (p.size() < added) {
			why = not_added(p.size(), added);
			return {};
		}
	std::vector<char> out;
	std::vector<const char *> in;
	for (const auto &p : partials) {
		out.insert(out.end(), p.begin(), p.end() - (long)added);
		in.push_back(p.data() + p.size() - added);
	}
	const size_t own = out.size();
	out.resize(own + added);
	add(out.data() + own, in, added);
	return out;
}

// ... what is added added as floats (add_partials): the compute side's. What is added not whole floats: none, and why
// says so.
inline std::vector<char> reduce_floats(const std::vector<std::vector<char>> &partials, size_t added, std::string &why)
{
	if (!partials.empty() && added % sizeof(float)) {
		why = not_added(partials[0].size(), added);
		return {};
	}
	return reduce_with(partials, added, [](char *out, const std::vector<const char *> &in, size_t n) {
		std::vector<const float *> f;
		for (const char *p : in)
			f.push_back((const float *)p);
		add_partials((float *)out, f, n / sizeof(float));
	}, why);
}

// The head's: a token of the rows of the head and its logit
struct LocalArgmax {
	int32_t token;
	float logit;
};
inline bool better(const LocalArgmax &a, const LocalArgmax &b)
{
	return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
}
// a LocalArgmax's bytes as argmax_bytes packs it: the token, then the logit
inline constexpr size_t local_argmax_bytes = 8;
inline std::vector<char> argmax_bytes(const LocalArgmax &b)
{
	std::vector<char> d(local_argmax_bytes);
	memcpy(d.data(), &b.token, 4);
	memcpy(d.data() + 4, &b.logit, 4);
	return d;
}
inline LocalArgmax argmax_at(const char *p)
{
	LocalArgmax b;
	memcpy(&b.token, p, 4);
	memcpy(&b.logit, p + 4, 4);
	return b;
}

// The best of partial sums of the head, each one or more bests: its 8 bytes. One that is not: none, and why says so.
// None given: none, why left as it is.
inline std::vector<char> argmax_of(const std::vector<std::vector<char>> &partials, std::string &why)
{
	if (partials.empty())
		return {};
	for (const auto &p : partials)
		if (p.empty() || p.size() % 8) {
			why = "a partial sum of " + std::to_string(p.size()) + " bytes, not of bests of 8";
			return {};
		}
	const char *argmax = partials[0].data();
	for (const auto &p : partials)
		for (size_t o = 0; o < p.size(); o += 8)
			if (better(argmax_at(p.data() + o), argmax_at(argmax)))
				argmax = p.data() + o;
	return std::vector<char>(argmax, argmax + 8);
}

// The sum of an all-reduce from its P slices in rank order (each slice s of the sum: the own bytes of the shard of rank
// s, `own` of them, then slice s of what is added): their own bytes one after another, then their added bytes one
// after another
inline std::vector<char> join_slices(const std::vector<const std::vector<char> *> &slices, size_t own)
{
	size_t n = 0;
	for (const std::vector<char> *d : slices)
		n += d->size();
	std::vector<char> whole;
	whole.reserve(n);
	for (const std::vector<char> *d : slices)
		whole.insert(whole.end(), d->begin(), d->begin() + (long)own);
	for (const std::vector<char> *d : slices)
		whole.insert(whole.end(), d->begin() + (long)own, d->end());
	return whole;
}

}	// namespace protocol
