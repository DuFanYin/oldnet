// The one order in which an endpoint (the asker) takes others for a thing: the nodes a question to an endpoint
// also goes through (relays_to, relay.cpp: its first `relays`; a large answer: its first), the node a value or its
// pieces are pulled from (NodeContext::ask_order) and a checkpoint's giver (BulkPulling::ask_locations). The same
// for every asker, a node's or a coordinator's: what differs is what each knows of the others.
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <tuple>
#include <vector>

namespace protocol {

// splitmix64's step (its increment, golden_ratio64) and its mixing (mix64): a number spread over all 64 bits, the same
// everywhere it is worked out
constexpr uint64_t golden_ratio64 = 0x9e3779b97f4a7c15ULL;
inline uint64_t mix64(uint64_t z)
{
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

// Where the asker starts among the candidates otherwise alike, for a thing (the endpoint a question goes to, or the
// name of a value or a checkpoint pulled): a number fixed by the two, not a draw, so that one thing's questions and
// pieces keep one node while what the asker knows stays the same, and the next asker starts elsewhere
inline uint64_t order_start(int asker, uint64_t key)
{
	return mix64(key + golden_ratio64 * (uint64_t)(uint32_t)(asker + 1));
}

// The candidates v (nodes, below N), the best first, by (!both_ways, -evidence, busy, rotation):
//   both_ways: the asker heard x directly within two poll periods, and x has not left unsaid that it hears the asker
//             (Contact::both_ways): a node it cannot reach loses what goes to it, and only a message straight from x
//             says anything of the link between them, both ways (heard_flag);
//   evidence: of the thing, the larger the stronger (a relay: 2 known to hear the endpoint, 1 on a shard next
//             to its; a value or a checkpoint: 2 said it has it, 1 by its record or its shard);
//   busy:     x's link up carries something else (what its shard makes, pushed);
//   then from the start order_start gives, by number, round to the start again.
inline std::vector<int> ask_order(std::vector<int> v, int N, uint64_t start, const std::function<bool(int)> &both_ways,
				  const std::function<int(int)> &evidence, const std::function<bool(int)> &busy)
{
	const int r = N > 0 ? (int)(start % (uint64_t)N) : 0;
	std::vector<std::tuple<bool, int, bool, int, int>> k;
	k.reserve(v.size());
	for (int x : v)
		k.emplace_back(!both_ways(x), -evidence(x), busy(x), N > 0 ? ((x - r) % N + N) % N : 0, x);
	std::sort(k.begin(), k.end());
	for (size_t i = 0; i < k.size(); i++)
		v[i] = std::get<4>(k[i]);
	return v;
}

}	// namespace protocol
