// Who goes to a shard with no node on it. No role decides it and nobody is told: each node works the same matching out
// of where the nodes are said to be (Roster) and which of them are there (Evidence::gone), and goes if it is matched. It
// is made of that alone, anew each time, and nothing of it is kept: whoever goes, or does not, is seen in the rosters.
//
// Vacant is a shard none of the nodes there is on. To spare is a node with another there on its shard, of a lower id: so
// each shard's lowest never is, and the nodes there being as many as the shards, there are as many to spare as shards
// vacant. Every pair of a node to spare and a vacant shard has a place in one order, the same to every node; the first
// pair is matched, then the first of those left with neither of its two, and so on. In that order come first the nodes
// whose storage holds the vacant shard's weights; then those that leave a node on their shard whose storage holds that
// one's (what goes on there needs no weights pulled); then by a hash of the two. The hash is what keeps two nodes that
// know the others a little otherwise at the same matching but for the pairs they differ in: with two lists matched
// place by place, one node more or less would shift every pair after it. Nothing in the order changes as a request
// goes on (how far a node has computed): by such a thing two nodes would each take the other to be the one to go.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/layout.h"

namespace protocol {

// where a node is, as whoever asks has it (shard -1: on none, or not there), and what its storage holds
struct Placed {
	int32_t shard = -1;
	const OffLayout *storage = nullptr;	// (none: as the layout has it)
};

// By shard, the node that goes to it (-1: none: a node is on it, or no more are to spare). placed: by node
std::vector<int32_t> to_vacant_shards(const Layout &layout, const std::vector<Placed> &placed);

}	// namespace protocol
