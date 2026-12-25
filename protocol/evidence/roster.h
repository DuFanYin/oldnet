// The roster: where each node is and what its storage holds, an entry a node (Listing), kept alike by every node and
// every requester. It answers one question, whom to ask: of whom a value is asked, who else is on a shard, on which
// shard a node is to be looked for. It is no evidence. What is concluded of a node (it is on this shard, it is absent,
// no node is on that one) is concluded of what the node itself answered (evidence.h), never of its entry: an entry is
// as old as the way it came by.
//
// An entry is written by the node it is of and by no other; of two the later stands, by its node's life and then by its
// node's own count (Listing::later_than). A node as the layout has it (on its home, its storage as at the start,
// holding nothing of a shard it left) that never said otherwise has no entry: every roster begins empty, and is empty
// again once every node started anew. Only such an entry is not kept: one that says a node is as the layout has it
// again stands in place of the one before, wherever that came to, with its life and its count as any other. So a node
// that sees an entry of itself in another's roster keeps its own from then on; and its own is made of what the node is,
// never taken of another: an entry of itself other than its own and not earlier, it says its own above (of its life,
// by a greater count; of another life, one whose storage was emptied gave its incarnation again, and takes the one
// after that entry's: Evidence::outlived). Until it has heard such an entry, what its process before said may stand
// over what it says now: that costs time, the roster being no evidence, and nothing else.
//
// Rosters are made the same two by two. Every datagram carries its sender's digest, the xor of its entries': the same
// as the receiver's, the two rosters are the same, so the sender had every entry the receiver has now. Other, each
// tells the other the entries it changed since the two were last the same: those changed since it last told it, then
// the latest of the rest first, as many as a datagram has room for, and the next once the other echoed those. One that
// answers is told as it is spoken to; one that does not, once it speaks. So a change comes to every endpoint that
// speaks with one that has it.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

class Roster {
public:
	// id: the endpoint that keeps it (a requester: it has no entry of its own); graph: whose tables say whom to ask,
	// written here and nowhere else (Graph::said)
	Roster(int32_t id, const Layout &layout, const Timing &times, const Link &link, Graph &graph)
		: id(id), layout(layout), again(times.ask_again(link)), poll(times.poll), graph(graph), nodes_((size_t)layout.N)
	{
	}

	uint64_t digest() const { return digest_; }
	// counts the changes of its entries: what is made of who is where is made anew past it
	uint64_t changes() const { return changes_; }
	const Listing *entry(int32_t x) const
	{
		auto it = entries_.find(x);
		return it == entries_.end() ? nullptr : &it->second.entry;
	}
	size_t size() const { return entries_.size(); }

	// ---- a node's own entry
	// What the node says of itself now, in its life: the shard it is on (-1: none), what its storage holds, the shards
	// it holds a request's values of (those it is on no more are its entry's: its own and its home are asked of it
	// anyway). Other than it last said, its count goes up. Kept once it is not as the layout has it, and from then on
	void own(const Life &life, int32_t shard, const OffLayout &storage, std::vector<int32_t> holds);
	bool listed() const { return kept_; }	// it keeps its own
	// the latest life, not this node's own, that an entry of it another told was of (none: none told)
	const std::optional<Life> &other_life() const { return other_; }

	// ---- two rosters made the same
	// A datagram of another endpoint is heard (mine: the life of this one, which an echo is of or says nothing): the
	// entries it tells are taken, each if it is later than the one kept of its node; and its digest is compared.
	// Whether a datagram is to go to it now (tell says what of the roster goes in it): entries it was not told, or
	// told and did not echo for as long as an answer takes; or the digest alone, the two differing with nothing to
	// tell it, so that it tells. (due: none has gone to it since)
	bool heard(const Datagram &d, const Life &mine, uint64_t now);
	bool due(int32_t x) const
	{
		if (layout.is_node(x))
			return nodes_[(size_t)x].due;
		auto it = others_.find(x);
		return it != others_.end() && it->second.due;
	}
	// The entries a datagram to `to` carries, in so many bytes at most: none unless `to` is to be told now (due), or
	// answers (there) and has not been told of a change yet
	std::vector<Listing> tell(int32_t to, size_t room, uint64_t now, bool there);
	void told(int32_t to, uint64_t stamp, uint64_t now);	// ... they went, in the datagram of this stamp
	void forget(int32_t requester) { others_.erase(requester); }	// a requester known no more

	// What it keeps at most, as a node's budget counts it (Node::held_most): of each node its entry (with the shards
	// its storage holds besides, a bit a shard, and a few it left), its place among the entries by when they changed,
	// and what was told to it; and what was told to each requester heard (Terms::requesters_heard at most: Peers::hear)
	static constexpr uint64_t entry_held = 48 + 104 + 16 + 48, peer_held = 88;
	static uint64_t held_most(const Layout &layout, const Terms &t)
	{
		return (uint64_t)layout.N * (entry_held + ((uint64_t)layout.S + 7) / 8 + peer_held) + (uint64_t)t.requesters_heard * (48 + peer_held);
	}

private:
	const int32_t id;
	const Layout &layout;
	const uint64_t again, poll;	// what an answer takes; the poll period
	Graph &graph;

	struct Kept {
		Listing entry;
		uint64_t digest = 0;
		uint64_t changed = 0;	// the count of changes as it came to be as it is
	};
	std::map<int32_t, Kept> entries_;	// by node
	std::map<uint64_t, int32_t> latest_;	// the nodes by when their entries changed
	uint64_t digest_ = 0, changes_ = 0;
	Listing own_;			// what the node last said of itself (its node -1: nothing yet)
	bool kept_ = false;
	std::optional<Life> other_;

	// What was told to another endpoint. It has every entry changed up to `same`; of those changed since, it was told
	// those from `down` to `top`
	struct Peer {
		Life life;		// a node's, as it was last heard
		uint64_t same = 0;	// the count of changes with which the two rosters were last found the same (0: never)
		uint64_t top = 0, down = 0;	// (down 0: nothing told yet)
		uint64_t was_top = 0, was_down = 0;	// ... before the last told, which may be lost
		uint64_t stamp = 0;	// the stamp of the datagram that told the last (0: none since they were the same)
		uint64_t at = 0;	// ... when it went
		uint64_t since = 0;	// since when the two differ with nothing left to tell either way (0: not)
		uint64_t said = 0;	// ... when it was last told so, by the digest alone
		bool heard = false;	// it echoed that stamp
		bool due = false;	// a datagram is to go to it now
		bool met = false;	// a node's: it was heard (its life is known)
		bool open = false;	// entries were given for a datagram to it (tell) that has not gone yet (told)
	};
	static_assert(sizeof(Peer) <= peer_held && sizeof(Kept) <= 104 + 16);
	std::vector<Peer> nodes_;		// by node
	std::map<int32_t, Peer> others_;	// the requesters heard
	Peer &peer(int32_t x) { return layout.is_node(x) ? nodes_[(size_t)x] : others_[x]; }

	bool as_layout(const Listing &e) const { return e.shard == layout.home(e.node) && e.storage == OffLayout{} && e.left.empty(); }
	void put(const Listing &e);	// the entry kept of its node from here
	bool more(const Peer &p) const;	// it has entries the peer was not told
};

}	// namespace protocol
