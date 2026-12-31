#include "protocol/membership/vacant_shards.h"

#include <algorithm>
#include <optional>
#include <utility>

#include "common/hash.h"
#include "common/numbers.h"

namespace protocol {

namespace {

struct SpareNode {
	int32_t node = no_node;
	bool shard_keeps_weights = false;  // another node on its shard stores that shard's weights
	int32_t matched_shard = no_shard;  // the vacant shard it is matched to
};

// The order of a spare node with a vacant shard. The lowest comes first, by the fields in this order.
struct PairOrder {
	bool is_missing_weights = false;  // the node does not store the vacant shard's weights
	bool leaves_no_weights = false;   // no other node on the node's shard stores that shard's weights
	uint64_t hash = 0;                // of the pair
	int32_t node = no_node;
	auto operator<=>(const PairOrder &) const = default;
};

struct VacantShard {
	int32_t shard = no_shard;
	std::optional<PairOrder> last_tried = {};  // the last pair it tried: the next one ranks after it
};

// A hash of the pair.
uint64_t pair_hash(int32_t node, int32_t shard)
{
	return common::mix_bits(common::make_uint64(node, shard) + 0x9e3779b97f4a7c15ull);
}

bool stores_weights(const Layout &layout, const IndexedVector<NodePlace> &placed, int32_t node, int32_t shard)
{
	static const StorageDiff as_layout;
	const StorageDiff *storage_diff = placed[node].storage;
	return layout.stores_weights(node, storage_diff ? *storage_diff : as_layout, shard);
}

// By shard, the lowest node on it (no_node: the shard is vacant).
IndexedVector<int32_t> lowest_on_each_shard(const Layout &layout, const IndexedVector<NodePlace> &placed)
{
	IndexedVector<int32_t> lowest(layout.S, no_node);
	for (int32_t node = 0; node < placed.size(); node++) {
		const int32_t shard = placed[node].shard;
		if (shard != no_shard && lowest[shard] == no_node)
			lowest[shard] = node;
	}
	return lowest;
}

std::vector<SpareNode> find_spare_nodes(
	const Layout &layout, const IndexedVector<NodePlace> &placed, const IndexedVector<int32_t> &lowest)
{
	// by shard: how many of the nodes on it store its weights
	IndexedVector<int32_t> storing_count(layout.S);
	for (int32_t node = 0; node < placed.size(); node++) {
		const int32_t shard = placed[node].shard;
		if (shard != no_shard)
			storing_count[shard] += stores_weights(layout, placed, node, shard);
	}
	std::vector<SpareNode> spare_nodes;
	for (int32_t node = 0; node < placed.size(); node++) {
		const int32_t shard = placed[node].shard;
		if (shard == no_shard || lowest[shard] == node)
			continue;
		const int32_t others_storing = storing_count[shard] - stores_weights(layout, placed, node, shard);
		spare_nodes.push_back({ .node = node, .shard_keeps_weights = others_storing > 0 });
	}
	return spare_nodes;
}

// Each vacant shard tries its pairs from the first on, and a node keeps the earliest pair that tried it. Both use the
// same order, so the result is the matching that taking all pairs in order gives, without a list of them.
std::vector<SpareNode> match(const Layout &layout, const IndexedVector<NodePlace> &placed,
	std::vector<SpareNode> spare_nodes, std::vector<VacantShard> unmatched)
{
	const auto order_of = [&](const SpareNode &spare, int32_t shard) {
		return PairOrder{ .is_missing_weights = !stores_weights(layout, placed, spare.node, shard),
			.leaves_no_weights = !spare.shard_keeps_weights,
			.hash = pair_hash(spare.node, shard),
			.node = spare.node };
	};
	std::vector<VacantShard> shard_of_spare(spare_nodes.size());  // by spare node: the shard that has it
	while (!unmatched.empty()) {
		VacantShard vacant = unmatched.back();
		unmatched.pop_back();
		std::optional<PairOrder> best;
		size_t best_index = 0;
		for (size_t index = 0; index < spare_nodes.size(); index++) {
			const PairOrder order = order_of(spare_nodes[index], vacant.shard);
			if (order > vacant.last_tried && (!best || order < *best)) {
				best = order;
				best_index = index;
			}
		}
		// Fewer spare nodes than vacant shards: this one stays vacant.
		if (!best)
			continue;
		vacant.last_tried = best;

		SpareNode &spare = spare_nodes[best_index];
		VacantShard &held = shard_of_spare[best_index];
		if (spare.matched_shard != no_shard) {
			// The node keeps the shard it has, an earlier pair.
			if (std::pair(held.last_tried, held.shard) < std::pair(vacant.last_tried, vacant.shard)) {
				unmatched.push_back(vacant);
				continue;
			}
			unmatched.push_back(held);
		}
		spare.matched_shard = vacant.shard;
		held = vacant;
	}
	return spare_nodes;
}

// Whether the node has said, in answer to something sent after stamp `since`, that it is on the shard.
bool has_confirmed_shard(const Membership &membership, int32_t node, int32_t shard, Time since)
{
	const PeerRecord *answer = membership.peer_records().find_answer_after(node, since);
	return answer && answer->node_record.shard == shard;
}

}  // namespace

IndexedVector<int32_t> match_spare_nodes(const Layout &layout, const IndexedVector<NodePlace> &placed)
{
	IndexedVector<int32_t> matched(layout.S, no_node);
	const IndexedVector<int32_t> lowest = lowest_on_each_shard(layout, placed);
	std::vector<VacantShard> vacant;
	for (int32_t shard = 0; shard < layout.S; shard++)
		if (lowest[shard] == no_node)
			vacant.push_back({ .shard = shard });
	if (vacant.empty())
		return matched;
	for (const SpareNode &spare :
		match(layout, placed, find_spare_nodes(layout, placed, lowest), std::move(vacant)))
		if (spare.matched_shard != no_shard)
			matched[spare.matched_shard] = spare.node;
	return matched;
}

ShardPeers find_shard_peers(const Env &env, const Membership &membership, int32_t shard, Time since, Time now)
{
	ShardPeers found;
	for (int32_t node : membership.placement().listed_nodes(shard)) {
		// listed_nodes also has the nodes whose home this is while they are on another shard.
		if (node == env.id || !membership.placement().is_on_shard(node, shard) ||
			membership.liveness().is_failed(node, now))
			continue;
		const RosterEntry *entry = membership.roster().find_entry(node);
		if (env.layout.stores_weights(node, entry ? entry->storage_diff : StorageDiff{}, shard))
			found.has_other_copy_on_shard = true;
		if (node > env.id)
			continue;
		if (found.lowest_alive_below_self == no_node || node < found.lowest_alive_below_self)
			found.lowest_alive_below_self = node;
		if (has_confirmed_shard(membership, node, shard, since) &&
			(found.lowest_confirmed_below_self == no_node || node < found.lowest_confirmed_below_self))
			found.lowest_confirmed_below_self = node;
	}
	return found;
}

int32_t find_matched_shard(const Env &env, const Membership &membership, Time now)
{
	IndexedVector<NodePlace> placed(env.layout.N);
	for (int32_t node = 0; node < env.layout.N; node++) {
		if (node != env.id && membership.liveness().is_failed(node, now))
			continue;
		const RosterEntry *entry = membership.roster().find_entry(node);  // nullptr: as the layout says
		placed[node] = entry ? NodePlace{ .shard = entry->shard, .storage = &entry->storage_diff }
				     : NodePlace{ .shard = env.layout.home_shard(node) };
	}
	const IndexedVector<int32_t> matched = match_spare_nodes(env.layout, placed);
	const auto own_match = std::find(matched.begin(), matched.end(), env.id);
	return own_match == matched.end() ? no_shard : common::narrow<int32_t>(own_match - matched.begin());
}

MoveDecision decide_move(
	const Env &env, const Membership &membership, int32_t shard, const VacancyMatch &last_match, Time now)
{
	MoveDecision decision{ .shard_peers = {}, .match = last_match };
	if (shard != no_shard)
		decision.shard_peers = find_shard_peers(env, membership, shard, last_match.matched_at_stamp, now);
	const int32_t vacant = decision.shard_peers.lowest_alive_below_self != no_node
		? find_matched_shard(env, membership, now)
		: no_shard;
	// The match has changed: nothing heard so far answers what is sent from now on.
	if (vacant != last_match.matched_shard) {
		decision.match = vacant != no_shard ? VacancyMatch{ .matched_shard = vacant,
			.matched_at_stamp = membership.peer_records().last_stamp() }
						    : VacancyMatch{};
		decision.shard_peers.lowest_confirmed_below_self = no_node;
	}
	if (vacant == no_shard)
		return decision;
	if (decision.shard_peers.lowest_confirmed_below_self == no_node)
		decision.node_to_confirm = decision.shard_peers.lowest_alive_below_self;
	else
		decision.shard_to_move_to = vacant;
	return decision;
}

MoveDecision VacantShards::decide(int32_t shard, Time now)
{
	const MoveDecision decision = decide_move(env_, membership_, shard, match_, now);
	shard_peers_ = decision.shard_peers;
	match_ = decision.match;
	return decision;
}

void VacantShards::record_move(int32_t shard, Time now)
{
	move_confirmed_by_ = shard_peers_.lowest_confirmed_below_self;
	// By an empty list the node would take itself for the only one on the shard until it next looks, and pull the
	// weights as the copy that the shard waits for.
	shard_peers_ = find_shard_peers(env_, membership_, shard, {}, now);
	match_ = {};
}

bool VacantShards::is_awaited_word(int32_t sender, int32_t shard) const
{
	const bool is_lower_node = env_.layout.is_node(sender) && sender < env_.id;
	return is_lower_node && match_.matched_shard != no_shard &&
		has_confirmed_shard(membership_, sender, shard, match_.matched_at_stamp);
}

}  // namespace protocol
