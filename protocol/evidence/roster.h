// The roster (spec: Roster): where each node is and what its storage holds, one entry per node (Listing), converging to
// the same on every node. It only answers whom to ask, and it is not evidence: what is concluded about a node comes
// from what that node itself answered, never from its entry, which is as old as the path it came by.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/evidence/placement.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// An entry is written by its own node only; of two entries for a node the later one wins (Listing::later_than). A node
// that is as the layout has it (on its home shard, its storage as at the start, holding nothing from a shard it left)
// and never said otherwise has no entry: every roster starts empty. Only such an entry is left out: once a node has an
// entry, a later one that says it is as the layout again replaces it like any other.
//
// A node's own entry is made from what the node is, never taken from another. Once it sees an entry for itself in
// another's roster it keeps its own from then on; if that entry differs from its own and is not earlier, it issues its
// own above it: with a higher seq if the entry is of its life; if it is of another life (a wiped storage handed out an
// incarnation again), by taking an incarnation past that life (other_life). Until then an entry from its previous
// process may stand over what it says now: that costs time and nothing else, the roster being no evidence.
//
// Rosters converge pairwise (anti-entropy). Every datagram carries its sender's digest, the xor of its entries'
// digests. Equal digests: the two rosters are equal. Different: each tells the other the entries that changed since
// they were last equal: first those changed since it last told that peer, then the rest from the latest back, as many
// as fit one datagram, and the next batch once the peer has echoed the last. A peer that answers is told as it is
// spoken to; one that does not, when it speaks. What a peer was told is tracked for its life and starts over with a new
// one. Entries are only added or replaced by later ones, never dropped, so two nodes that tell each other what the
// other lacks become equal, and nothing is told in full twice.
class Roster {
public:
	// placement: updated in the same call that stores an entry
	Roster(const Env &env, Placement &placement)
		: env(env), again(env.times.ask_again(env.terms.link)), placement(placement), nodes_((size_t)env.layout.N)
	{
	}

	uint64_t digest() const { return digest_; }
	uint64_t changes() const { return changes_; }	// version: one more at each change of an entry
	const Listing *entry(int32_t x) const
	{
		auto it = entries_.find(x);
		return it == entries_.end() ? nullptr : &it->second.entry;
	}
	size_t size() const { return entries_.size(); }

	// ---- a node's own entry
	// Sets what the node says of itself in this life: the shard it is on (-1: none), what its storage holds, and
	// the shards it holds a request's values from, the most recently held first. Of those, the ones it is no longer
	// on go in the entry, the first left_most of them (its own shard and its home are asked of it anyway). seq goes
	// up when the entry differs from the last. The entry is kept in the roster once it is not as the layout has it,
	// and from then on. Returns whether the entry changed.
	bool own(const Life &life, int32_t shard, const OffLayout &storage, const std::vector<int32_t> &holds);
	const Listing &mine() const { return own_; }
	bool listed() const { return kept_; }	// its own entry is in the roster
	// The latest life other than this node's own that an entry for this node, told by another, carried (nullopt:
	// none).
	const std::optional<Life> &other_life() const { return other_; }

	// ---- anti-entropy with one peer
	// A datagram from another node is heard (a requester's says nothing of the roster). mine: this node's life,
	// which an echo must carry to count. Its entries are taken, each if later than the one kept for its node, and
	// its digest is compared. Returns whether a datagram should go to it now (tell says with which entries): there
	// are entries it was not told, or told and not echoed within an answer's time; or the digest alone, when the
	// two differ and this node has nothing to tell, so that the peer tells. due(x): such a datagram is still owed
	// to x.
	bool heard(const Datagram &d, const Life &mine, uint64_t now);
	bool due(int32_t x) const { return env.layout.is_node(x) && nodes_[(size_t)x].due; }
	// The entries for a datagram to `to`, within `room` bytes: none unless `to` is a node that is due, or one that
	// is answering (there) and has not been told every change yet.
	std::vector<Listing> tell(int32_t to, size_t room, uint64_t now, bool there);
	// the entries from tell() went, in the datagram with this stamp
	void told(int32_t to, uint64_t stamp, uint64_t now);

	// Memory budget (Node::held_most), per node: its entry (with the bitmap of the shards its storage holds
	// besides, and the shards it left), its place in the order of changes, and what it was told.
	static constexpr uint64_t entry_held = 48 + 104 + 16 + 48 + left_most * sizeof(int32_t), peer_held = 88;
	static uint64_t held_most(const Layout &layout, const Terms &)
	{
		return (uint64_t)layout.N * (entry_held + ((uint64_t)layout.S + 7) / 8 + peer_held);
	}

private:
	const Env &env;
	const uint64_t again;	// the time an answer takes (Timing::ask_again)
	Placement &placement;

	struct Kept {
		Listing entry;
		uint64_t digest = 0;
		uint64_t changed = 0;	// the value of changes_ when it was last stored
	};
	std::map<int32_t, Kept> entries_;	// by node
	std::map<uint64_t, int32_t> latest_;	// nodes by Kept::changed: the order in which entries changed
	uint64_t digest_ = 0, changes_ = 0;
	Listing own_;			// what the node last said of itself (node -1: nothing yet)
	bool kept_ = false;
	std::optional<Life> other_;

	// What a peer has been told. It has every entry changed up to `same`; of those changed since, it was told the
	// ones from `down` to `top` (values of Kept::changed).
	struct Peer {
		Life life;		// the peer's, as last heard
		uint64_t same = 0;	// changes_ when the two rosters were last found equal (0: never)
		uint64_t top = 0, down = 0;	// down 0: nothing told yet
		uint64_t was_top = 0, was_down = 0;	// top and down before the last batch, which may be lost
		// stamp of the datagram that carried the last batch (0: none since they were equal)
		uint64_t stamp = 0;
		uint64_t at = 0;	// when that datagram went
		// when it was last sent the digest alone, the two differing with nothing to tell
		uint64_t said = 0;
		bool heard = false;	// it echoed that stamp
		bool due = false;	// a datagram should go to it now
		bool met = false;	// it was heard: its life is known
		bool open = false;	// tell() gave entries for a datagram that has not gone yet (told)
	};
	static_assert(sizeof(Peer) <= peer_held && sizeof(Kept) <= 104 + 16);
	std::vector<Peer> nodes_;		// by node

	bool as_layout(const Listing &e) const { return e.shard == env.layout.home(e.node) && e.storage == OffLayout{} && e.left.empty(); }
	void put(const Listing &e);	// stores e as its node's entry
	bool more(const Peer &p) const;	// there are entries the peer has not been told
};

}	// namespace protocol
