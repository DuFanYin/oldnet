// Tests of which node goes to a shard with no node on it (protocol/membership/vacant_shards.h): as many go as can, no
// shard is emptied, the first ranks of the order, and how little one node more or less changes.
#include <algorithm>
#include <cstdint>
#include <set>
#include <tuple>
#include <vector>

#include "protocol/membership/vacant_shards.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Rng {
	uint64_t state;
	uint64_t next()
	{
		state = state * 6364136223846793005ull + 1442695040888963407ull;
		return state >> 33;
	}
	int below(int n) { return (int)(next() % (uint64_t)n); }
};

// Each node is on its home shard with this chance in a hundred, else not present.
std::vector<NodePlace> homes(const Layout &layout, Rng &random, int percent)
{
	std::vector<NodePlace> placed((size_t)layout.N);
	for (int node = 0; node < layout.N; node++)
		if (random.below(100) < percent)
			placed[(size_t)node].shard = layout.home_shard(node);
	return placed;
}

struct Counts {
	int present = 0, vacant = 0, spare = 0;
};
Counts count_nodes(const Layout &layout, const std::vector<NodePlace> &placed)
{
	std::vector<int> nodes_on((size_t)layout.S);
	Counts counts;
	for (const NodePlace &place : placed)
		if (place.shard >= 0) {
			counts.present++;
			nodes_on[(size_t)place.shard]++;
		}
	for (int count : nodes_on) {
		counts.vacant += count == 0;
		counts.spare += std::max(0, count - 1);
	}
	return counts;
}

}  // namespace

// 200 random cases on 12 shards. Each vacant shard gets one node as long as there are spare nodes, from a shard that
// keeps a lower node. If at least as many nodes are present as there are shards, no shard is vacant afterwards. Some
// nodes have already moved, and some are not present.
TEST(vacant_shards_are_filled_while_there_are_spare_nodes)
{
	const Layout layout = make_block_layout(4, 3, 40, 3);
	Rng random{ 7 };
	int filled = 0;
	for (int round = 0; round < 200; round++) {
		std::vector<NodePlace> placed = homes(layout, random, 20 + random.below(80));
		for (int node = 0; node < layout.N; node++)
			if (placed[(size_t)node].shard >= 0 && random.below(5) == 0)
				placed[(size_t)node].shard = random.below(layout.S);
		const Counts counts = count_nodes(layout, placed);
		const std::vector<int32_t> matched = match_spare_nodes(layout, placed);
		std::set<int32_t> leaving;
		std::vector<NodePlace> after = placed;
		for (int shard = 0; shard < layout.S; shard++)
			if (const int32_t node = matched[(size_t)shard]; node >= 0) {
				const int32_t old_shard = placed[(size_t)node].shard;
				CHECK(old_shard >= 0 && leaving.insert(node).second);
				CHECK(std::none_of(placed.begin(), placed.end(),
					[&](const NodePlace &place) { return place.shard == shard; }));
				CHECK(std::any_of(placed.begin(), placed.begin() + node,
					[&](const NodePlace &place) { return place.shard == old_shard; }));
				after[(size_t)node].shard = shard;
			}
		CHECK((int)leaving.size() == std::min(counts.vacant, counts.spare));
		CHECK(count_nodes(layout, after).vacant == counts.vacant - (int)leaving.size() &&
			(counts.present < layout.S || count_nodes(layout, after).vacant == 0));
		filled += (int)leaving.size();
	}
	CHECK(filled > 200);
}

// A node whose storage holds the vacant shard's weights goes first. Else one that leaves behind a node whose storage
// holds their shard's weights.
TEST(vacant_shards_go_first_to_nodes_that_need_no_pull)
{
	const Layout layout = make_block_layout(1, 4, 12, 1);  // each stores the weights of its home only
	std::vector<NodePlace> placed((size_t)layout.N);
	for (int node : { 0, 4, 8, 1, 5, 2, 6 })
		placed[(size_t)node].shard = layout.home_shard(node);
	StorageDiff stores_shard_3;
	stores_shard_3.add_extra(3);
	placed[6].storage = &stores_shard_3;
	CHECK(match_spare_nodes(layout, placed) == (std::vector<int32_t>{ -1, -1, -1, 6 }));
	// Without it: node 5 would leave node 1, whose storage was emptied. Nodes 4, 8 and 6 leave behind a node with
	// the weights, so one of them goes, never node 5.
	StorageDiff emptied;
	emptied.missing_weights = 1;
	placed[6].storage = nullptr;
	placed[1].storage = &emptied;
	const int32_t chosen = match_spare_nodes(layout, placed)[3];
	CHECK(chosen == 4 || chosen == 8 || chosen == 6);
	// Only node 5 is spare: it goes all the same.
	for (int node : { 4, 8, 6 })
		placed[(size_t)node].shard = -1;
	CHECK(match_spare_nodes(layout, placed) == (std::vector<int32_t>{ -1, -1, -1, 5 }));
	// No spare node: nobody goes.
	placed[5].shard = -1;
	CHECK(match_spare_nodes(layout, placed) == (std::vector<int32_t>(4, -1)));
}

// If a spare node that was matched is missing, its shard takes another one, and few other pairs change.
TEST(vacant_shards_keep_most_matches_when_a_node_is_missing)
{
	const Layout layout = make_block_layout(8, 4, 100, 2);
	Rng random{ 11 };
	for (int round = 0; round < 50; round++) {
		const std::vector<NodePlace> placed = homes(layout, random, 40);
		const std::vector<int32_t> before = match_spare_nodes(layout, placed);
		// The pairs ranked before the missing node's stay as they are: the matching changes only from there on.
		std::vector<int32_t> matched;
		for (int32_t node : before)
			if (node >= 0)
				matched.push_back(node);
		if (matched.empty())
			continue;
		std::vector<NodePlace> without_one = placed;
		const int32_t missing = matched[(size_t)random.below((int)matched.size())];
		without_one[(size_t)missing].shard = -1;
		const std::vector<int32_t> after = match_spare_nodes(layout, without_one);
		int changed = 0;
		for (int shard = 0; shard < layout.S; shard++)
			changed += before[(size_t)shard] >= 0 && before[(size_t)shard] != missing &&
				after[(size_t)shard] != before[(size_t)shard];
		CHECK(std::find(after.begin(), after.end(), missing) == after.end());
		CHECK(changed <= 6, std::format("{} of {} pairs changed", changed, matched.size()));
	}
}

// 320 shards and 1600 nodes, three quarters of them failed at once. Every vacant shard gets a node, and two nodes whose
// views differ in one node agree on nearly all pairs.
TEST(vacant_shards_are_filled_with_1600_nodes)
{
	const Layout layout = make_block_layout(20, 16, 1600, 5);
	Rng random{ 3 };
	std::vector<NodePlace> placed = homes(layout, random, 25);
	const Counts counts = count_nodes(layout, placed);
	CHECK(counts.present >= layout.S && counts.vacant > 50);
	const std::vector<int32_t> before = match_spare_nodes(layout, placed);
	CHECK(std::count_if(before.begin(), before.end(), [](int32_t node) { return node >= 0; }) == counts.vacant);
	int lowest = 0;
	while (placed[(size_t)lowest].shard < 0)
		lowest++;
	placed[(size_t)lowest].shard = -1;  // the lowest of its shard, which may now be vacant too
	const std::vector<int32_t> after = match_spare_nodes(layout, placed);
	int same = 0;
	for (int shard = 0; shard < layout.S; shard++)
		same += before[(size_t)shard] >= 0 && before[(size_t)shard] == after[(size_t)shard];
	CHECK(same >= counts.vacant * 9 / 10, std::format("{} of {} the same", same, counts.vacant));
}
