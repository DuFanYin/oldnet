// A node's link: what it is (Link: a fact of the network, not a setting) and its two ends as the node reckons them.
//
// On its way, the two ends (docs/protocol.md, "On its way"): what it sends leaves its link up one message after another
// at the link's rate (a multicast once), and a checkpoint's or a whole state's pieces wait behind everything else it
// sends (Uplink); what it takes of those in pieces it asks a window at a time, at its link down's pace (Downlink). The
// protocol paces both ends, not the network (a second queue, a socket's priority), so that they go alike in the
// simulation and the runtime, by the same reckoning that says what is on its way. Each is one node's (Transport::up,
// down), its time the node's, given with each call; what goes where, and through whom, the node decides.
#pragma once
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/msg.h"
#include "protocol/settings.h"

namespace protocol {

// A node's link, every node's alike: the network's facts, not settings. The run's plan says them (the device's port,
// the network's packets), the simulation its links.
struct Link {
	// each way, Mbit/s: when what a node sent has left it (a value asked about while its pieces wait to go is on its
	// way, for that long), the first pieces of a checkpoint or a state it sends unasked (a millisecond of it), what a
	// taker lets be asked and not come (a trip and a millisecond of its link down: On its way), and where an all-reduce
	// goes in slices
	double mbit = 100;
	// the most bytes of data a message goes as a datagram with (more: TCP); a value goes in pieces of this many
	// (1200: each one IP packet of an MTU of 1500)
	int datagram_max = 1200;
	// from one node to another, one way, ms: the links between them (an all-reduce's round more costs it; two access
	// links of 0.2 ms, the emulator's and the simulation's)
	double delay_ms = 0.4;
	// what the node's core spends taking in a datagram and sending one, µs (base/core.h, CoreCosts; 0: not charged):
	// an all-reduce's datagrams cost it besides their bytes on the link
	double core_in_us = 0, core_out_us = 0;

	uint64_t ns(uint64_t bytes) const;	// a message of `bytes` bytes of data on it, its header too, each way alike
	int burst_pieces() const;		// the pieces a giver sends unasked: as many as a millisecond of it takes
};

// a checkpoint X(q, i) or a whole state Z(q, i) a node gives, to a node: (request, its name, to whom); a message
// passed on in the same lane (Transport::relay_msg), its name none
using BulkId = std::tuple<uint32_t, ValueName, int>;

// The link up: what the node sends is on its way until it has left it, and a checkpoint's or a whole state's
// pieces wait in `queue` to leave it behind everything else, then are on their way until they have left it
struct Uplink {
	explicit Uplink(const Link &l) : link(l) {}
	struct OutgoingBulk {
		int waiting = 0;	// its datagrams in `queue`
		uint64_t until = 0;	// when the last of them has left the link up
		std::map<int, int> queued;	// its pieces in `queue`, by index (how many copies: one through a relay too)
		int count = 0;		// its pieces
		int top = -1;		// the highest of them that has left (or gone from `queue`)
		uint64_t asked = 0;	// when its taker last asked for some
		// given lately: its pieces wait, or the last left less than `after` ago (its bytes kept for the pieces
		// pulled again)
		bool lately(uint64_t now, uint64_t after) const { return waiting > 0 || now < until + after; }
	};
	struct QueuedPiece {
		BulkId g;
		int dst;		// the node it goes to (a whole one passed on: the node that passes it on)
		Msg m;			// a piece, or the whole (a message passed on, relay_msg: g's name is none)
		bool reliable = false;	// ... the whole, passed on by another node (or of more pieces than a value has)
		int piece = -1;		// the index of the piece it is (-1: a whole, or a message passed on)
		uint64_t rank = 0;	// a pushed copy's (push_ranks); 0: anything else, which goes before them
	};

	// what the node sends, as it sends it: off the link once all sent before it and it have left
	void sent(uint64_t now, size_t bytes) { free = std::max(free, now) + link.ns(bytes); }
	uint64_t free_at() const { return free; }
	void set_free_at(uint64_t t) { free = t; }	// the tests: the link busy until then

	// g given (again), of `count` pieces; asked by piece now (w), those of w's pieces that wait here still for g's
	// node are not queued again: w without them (in `left`), and waiting set
	const PullItem *begin(uint64_t now, const BulkId &g, int count, const PullItem *w, PullItem &left, bool *waiting);
	// one of g's to node dst (the node it goes to; a whole one passed on: the node that passes it on): a piece, its
	// index (-1: a whole one, or a message passed on), reliably or not; behind everything but what of a pushed copy
	// begun after g waits (push_begun)
	void add(const BulkId &g, int dst, Msg &&m, bool reliable, int piece = -1);
	// What waits goes once the link is free, a millisecond of it at a time (a value made meanwhile waits behind that
	// much at most): through `reliable`, or as datagrams to one node at once (the network may take them together).
	// When to be woken to go on (NodeNetwork::wake_at), 0: no need
	uint64_t pace(uint64_t now, const std::function<void(int, Msg &&)> &reliable,
		      const std::function<void(int, std::vector<Msg> &&)> &datagrams);
	void woken(uint64_t now) { wake = wake <= now ? 0 : wake; }
	// g waits here, or has not left the link up yet
	bool on_its_way(uint64_t now, const BulkId &g) const;
	// when g will have left the link up, as it reckons now; being read (`read`): as if it were read now, behind all
	// that waits
	uint64_t until(uint64_t now, const BulkId &g, bool read) const;
	const OutgoingBulk *going_of(const BulkId &g) const;
	// the steps of request req's shard `shard`'s checkpoints given lately (OutgoingBulk::lately), as of now
	std::set<int32_t> checkpoints_given(uint32_t req_id, int32_t shard, uint64_t now, uint64_t after) const;
	const std::deque<QueuedPiece> &queued() const { return queue; }	// what waits, in the order it goes
	// Drop: what waits of a request's checkpoints older than `below` goes no more
	void unsend(uint32_t req_id, int32_t below);
	// Take and keep: a pushed copy begun (its pieces go behind those of the copies begun before it), and ended
	void push_begun(const BulkId &g) { push_ranks[g] = ++push_rank_last; }
	void push_ended(const BulkId &g) { push_ranks.erase(g); }
	bool pushed(const BulkId &g) const { return push_ranks.count(g) > 0; }

	// the bytes of what it gave lately (read, pushed, or a state snapped), by (request, name): kept while their
	// pieces wait, and `after` the last has left (expire), for the pieces pulled again
	std::shared_ptr<const std::vector<char>> bytes(uint32_t req_id, const ValueName &n) const;
	void keep(uint32_t req_id, const ValueName &n, std::shared_ptr<const std::vector<char>> data);
	void forget(uint32_t req_id, const ValueName &n) { given.erase({ req_id, n }); }
	void forget_checkpoints(uint32_t req_id, int32_t below);	// Drop: a request's older than `below`
	void expire(uint64_t now, uint64_t after);
	// the copy of a whole state n to give next (ValueName::copy): one none of whose bytes are still here (a node that
	// asked for an earlier copy of the step may still be putting it together, and what the giver has by now may
	// differ), counting on from the last given, 256 numbers at most
	ValueName next_copy(uint32_t req_id, ValueName n);

private:
	const Link &link;
	uint64_t free = 0;		// when all it sent has left the link
	std::deque<QueuedPiece> queue;	// in the order they go: by rank, then as queued
	std::map<BulkId, OutgoingBulk> going;
	// Take and keep: the copies the node pushes that are on their way, by the order begun: the pieces of one go only
	// when none begun before it has any waiting
	std::map<BulkId, uint64_t> push_ranks;
	uint64_t push_rank_last = 0;
	std::map<std::pair<uint32_t, ValueName>, std::shared_ptr<const std::vector<char>>> given;
	uint64_t wake = 0;		// when it asked to be woken (0: not asked)
	uint8_t copy = 0;		// the last copy of a whole state given (next_copy)
	void enqueue(QueuedPiece &&l);
	void left(const QueuedPiece &l);
};

// The link down: what came lately, and of the checkpoints and whole states that come to the node in pieces, the
// pieces it lets be asked and not come (its window), by the trips its givers' answers take
struct Downlink {
	Downlink(const Link &l, const Settings &s) : link(l), set(s) {}
	// a value, a checkpoint or a whole state, or a piece of one, came: the link down is not quiet until quiet_ms
	// after it (Pull)
	void came(uint64_t now) { last = now; }
	uint64_t quiet_at() const { return last + ms_ns(set.quiet_ms); }
	// what the node's link down takes in a trip and a millisecond more. Fewer, it would idle while the asks cross the
	// network; more, they wait on it, or in the givers' queues, and the values to the node behind them.
	int window(uint64_t trip) const;
	// the shortest trip seen from an ask of node x to the first piece of its answer (a millisecond before any): the
	// network's, not the queue's. A longer one is the giver's queue (its values ahead, the other nodes it gives to):
	// a window sized by it would ask more, which waits there and makes the next trip longer still. And the last.
	uint64_t trip_of(int x) const;
	uint64_t last_trip(int x) const;
	void timed(int x, uint64_t trip);
	size_t turn = 0;	// whose batch is asked next, of those of one kind (BulkPulling::ask_pieces)

private:
	const Link &link;
	const Settings &set;
	uint64_t last = 0;
	std::map<int, uint64_t> trips, lasts;
};

}	// namespace protocol
