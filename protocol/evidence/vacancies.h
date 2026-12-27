// Vacancies: which node goes to a shard with no node on it. A rule with no message of its own: every node computes the
// same matching from where the nodes are said to be (Roster) and which of them are present (Hearsay::gone), and goes if
// it is matched and a node that stays on its shard said so since. Who went, or did not, is seen in the rosters. All a
// node keeps for it is the shard it is matched to and since when (Matched).
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/hearsay.h"
#include "protocol/evidence/placement.h"
#include "protocol/evidence/roster.h"

namespace protocol {

// Where a node is, as the caller has it (shard -1: on none, or not present), and what its storage holds.
struct Placed {
	int32_t shard = -1;
	const OffLayout *storage = nullptr;	// nullptr: as the layout has it
};

// By shard, the node that goes to it (-1: none; a node is on the shard, or no spare node is left). placed: by node.
//
// A shard is vacant when no present node is on it. A node is spare when a present node of a lower id is on its shard:
// so each shard's lowest node never is, and with as many present nodes as shards there are as many spare nodes as
// vacant shards. Every pair of a spare node and a vacant shard has a place in one order, the same on every node; the
// first pair is matched, then the first of the remaining pairs with neither of its two, and so on.
//
// The order: first the nodes whose storage holds the vacant shard's weights; then those that leave on their own shard a
// node whose storage holds that shard's weights (what goes on there needs no weights pulled); then by a hash of the
// pair. The hash keeps two nodes whose knowledge of the others differs a little at the same matching except for the
// pairs they differ in: with two lists matched index by index, one node more or less would shift every pair after it.
// Nothing in the order changes as a request goes on (such as how far a node has computed): by such a key two nodes
// could each take the other to be the one to go.
std::vector<int32_t> to_vacant_shards(const Layout &layout, const std::vector<Placed> &placed);

// ---- a node's place on its shard, and the vacant shards
// Where the others are is as the roster has it, and whether they are present as Hearsay::gone has it: both come to
// every node alike, so all nodes compute the same without a word about it. Whether this node may leave its own shard is
// not left to those two: it leaves on the word of a node that stays.
//
// The other present nodes on shard q. lowest: the lowest of them with an id below this node's (-1: none; this node is
// the lowest present, and does not leave). said: the lowest of those that said itself that it is on q, in answer to
// what this node sent after the stamp `since` (Evidence::answered); on its word this node may leave. So each shard's
// lowest node stays, and a node that leaves went on a lower node's word, which went on a still lower one's if it left
// too: no move empties a shard unless one of those nodes fails after its word. The word has to be later than the
// match: a node of the shard that stopped in the same blow that emptied the other shard is not gone to this node yet
// (each node's silence is timed apart), and what it said before would send this node off the shard it alone is left
// on. stored: another present node on q, of any id, has q's weights in its storage.
struct Mates {
	int32_t lowest = -1, said = -1;
	bool stored = false;
	// The first copy of its shard's weights is this node's to pull: whatever waits for the shard waits for that
	// copy.
	bool first_copy() const { return !stored && lowest < 0; }
};
Mates mates(const Env &env, const Evidence &ev, const Hearsay &hearsay, const Placement &placement, const Roster &roster, int32_t q, uint64_t now,
	    uint64_t since);
// The vacant shard this node is matched to (-1: none).
int32_t vacancy(const Env &env, const Hearsay &hearsay, const Roster &roster, uint64_t now);
// The vacant shard the node is matched to (-1: none), and its last stamp when it first was, the match unbroken since:
// only a word that echoes a later stamp is one to leave on. Matched to another shard, or to none, it begins again.
struct Matched {
	int32_t to = -1;
	uint64_t since = 0;
};
// Whether the node, on `shard` (-1: on none), leaves it now for a vacant shard. It does (to) when it is not the lowest
// present on its shard, the matching sends it to a shard, and a lower present node said since (matched, which this
// keeps) that it is on the shard: it leaves on that word. With no such word yet it stays, and asks the lowest for it
// (ask). mates: the mates this was judged by.
struct ToFill {
	Mates mates;
	int32_t ask = -1, to = -1;
};
ToFill shard_to_fill(const Env &env, const Evidence &ev, const Hearsay &hearsay, const Placement &placement, const Roster &roster, int32_t shard, uint64_t now,
		     Matched &matched);

}	// namespace protocol
