// Which node goes to a shard that has no node on it. Every node computes the matching for itself, from where the nodes
// are (Roster) and which have failed (Liveness::is_failed), so nodes that agree on these agree on it. A matched node
// goes once a lower node on its shard has said, since the match, that it is there (decide_move).
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/membership/membership.h"

namespace protocol {

// Where a node is, as the caller sees it (no_shard: on none, or failed), and what its storage holds.
struct NodePlace {
	int32_t shard = no_shard;
	const StorageDiff *storage = nullptr;  // nullptr: as the layout says
};

// By shard, the node that goes to it (no_node: none, as a node is on it or no spare node is left). placed: by node.
//
// A shard is vacant when no present node is on it. A node is spare when a present node with a lower id is on its shard.
// So if at least as many nodes are present as there are shards, each on some shard, there are at least as many spare
// nodes as vacant shards.
//
// All pairs of a spare node and a vacant shard are ranked in one order, by the same rule on every node. The first pair
// is matched, then the first whose node and shard are both still free, and so on. The order:
// - first the nodes whose storage holds the vacant shard's weights;
// - then those that leave behind, on their own shard, a node whose storage holds that shard's weights;
// - then by a hash of the pair, which depends on nothing else that a node knows.
//
// Nothing in the order may change as a request goes on, such as how far a node has computed: two nodes could then each
// take the other to be the one to go.
IndexedVector<int32_t> match_spare_nodes(const Layout &layout, const IndexedVector<NodePlace> &placed);

// ---- whether a node leaves its shard
// The other present nodes on a shard. Where they are comes from the roster, and whether they are present from
// Liveness::is_failed.
//
// A node leaves only on the word of a lower node on its shard, that it is on the shard. The lowest node never leaves,
// and a lower node that leaves had the word of a still lower one. So no move vacates a shard, unless one of those nodes
// fails after its word.
//
// The word must be later than the match. A node of this shard that failed together with those of the vacant shard may
// not count as failed yet. On what it said before, this node would leave a shard where it is the only one left.
struct ShardPeers {
	// the lowest one with an id below this node's (no_node: none, so this node stays)
	int32_t lowest_alive_below_self = no_node;
	// the lowest of those that said, in answer to something sent after stamp `since`, that it is on the shard
	int32_t lowest_confirmed_below_self = no_node;
	bool has_other_copy_on_shard = false;  // another present node on the shard, of any id, stores its weights
	// The first copy of the shard's weights is this node's to pull: whatever waits for the shard waits for that
	// copy.
	bool should_pull_first_copy() const { return !has_other_copy_on_shard && lowest_alive_below_self == no_node; }
};
ShardPeers find_shard_peers(const Env &env, const Membership &membership, int32_t shard, Time since, Time now);
// The vacant shard this node is matched to (no_shard: none).
int32_t find_matched_shard(const Env &env, const Membership &membership, Time now);
// The vacant shard a node is matched to (no_shard: none), and the node's last stamp when that match began. Only a word
// that echoes a later stamp lets the node leave. A match to another shard begins anew.
struct VacancyMatch {
	int32_t matched_shard = no_shard;
	Time matched_at_stamp;
};
// Whether a node leaves its shard now for a vacant one: it is matched to one, and a lower node has said since the match
// that it is on the shard. Without that word it stays, and asks the lowest node for it.
struct MoveDecision {
	ShardPeers shard_peers;               // what this was decided by
	VacancyMatch match;                   // the match as of now: pass it as `last_match` next time
	int32_t node_to_confirm = no_node;    // the node to ask for its word (no_node: none)
	int32_t shard_to_move_to = no_shard;  // the shard to go to (no_shard: stay)
};
// shard: the one the node is on (no_shard: none).
MoveDecision decide_move(
	const Env &env, const Membership &membership, int32_t shard, const VacancyMatch &last_match, Time now);

// What a node keeps of this from one look to the next: the other nodes on its shard as it last saw them, its match,
// and the node on whose word it left its last shard.
class VacantShards {
public:
	VacantShards(const Env &env, const Membership &membership)
		: env_(env),
		  membership_(membership)
	{
	}
	// Looks again and decides (decide_move). shard: the one the node is on.
	MoveDecision decide(int32_t shard, Time now);
	// The node is on this shard from now on, at its start or by a move: it looks afresh at the others there, and
	// its match is over.
	void record_move(int32_t shard, Time now);
	// Whether what `sender` just said is the word that the node waits for to leave `shard`: a node with a lower id
	// says, since the match, that it is on the shard.
	bool is_awaited_word(int32_t sender, int32_t shard) const;
	const ShardPeers &shard_peers() const { return shard_peers_; }  // as last looked at
	// the node on whose word it left its last shard (no_node: it has left none)
	int32_t move_confirmed_by() const { return move_confirmed_by_; }

private:
	const Env &env_;
	const Membership &membership_;
	ShardPeers shard_peers_;
	VacancyMatch match_;
	int32_t move_confirmed_by_ = no_node;
};

}  // namespace protocol
