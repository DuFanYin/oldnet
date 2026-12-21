// A node's link: what it is (Link: a fact of the network, not a setting) and its two ends as the node reckons them.
//
// In flight, the two ends (docs/protocol.md, "In flight"): everything a device sends waits for its link up and leaves at
// the link's rate up (Uplink); what a node takes in pieces it asks a window at a time, at its link down's pace (Downlink).
// The protocol paces both ends, not the network (a second queue, a socket's priority), so that they go alike in the
// simulation and the runtime, by the same reckoning that says what is in flight. Their time is the device's, given with
// each call; what goes where, and through whom, the protocol decides.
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
#include <variant>
#include <vector>

#include "device/core.h"
#include "device/network.h"
#include "protocol/completed_checkpoint.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/settings.h"

namespace protocol {

// The link up's segment (Uplink::pace): it lets go what the link takes within one of now, and is woken half of one
// before the link is free; so the kernel holds about a segment, and a wake late by less than half of one (the device
// runtime waits to the nanosecond: device/clock.h) leaves the link never idle. A millisecond: a wake's work is small
// beside it on the device's core; shorter, the wakes double, longer, the kernel's buffer
constexpr uint64_t segment_ns = 1000000;

// A node's link, every node's alike: the network's facts (device::NetworkSpec), not settings. The run's plan says them
// (the device's link, the network's packets), the simulation its network. The nodes are spread over a wide-area
// network: each reaches every other directly, through its own access link, whose two ways have rates of their own.
// Up: when what a node sent has left it (a value asked about while its pieces wait to go is in flight, for that long),
// and the first pieces of a checkpoint or a KV cache it sends unasked (a millisecond of it). Down: what a taker lets be
// asked and not come (a trip and a millisecond of it: In flight). Both: where an all-reduce goes in slices. Every message is
// one datagram, of datagram_max bytes of data at most; a value of more than piece_max bytes goes in pieces of that many.
struct Link : device::NetworkSpec {
	// a message of `bytes` bytes of data, its header too, leaving a node (up) and coming to one (down)
	uint64_t up_ns(uint64_t bytes) const;
	uint64_t down_ns(uint64_t bytes) const;
	int burst_pieces() const;		// the pieces a giver sends unasked: as many as a millisecond of its link up takes
	// the most datagrams a process's send buffer holds at once: those the link up takes in two segments (what Uplink::pace
	// lets go within one), of the smallest a datagram is, and the one that crosses the end; a constant of the link,
	// whatever the scale
	int send_buffer_datagrams() const;
	// how many nodes a taker pulls the same bytes from at once (a shard's weights: they are the same on every node that
	// holds them): as many as its link down takes at their links up's rate, rounded up
	int bulk_holders() const;
	// the time bytes held by `holders` nodes take to come to a node that pulls them of all of them at once, on idle links:
	// in pieces, at its link down's rate or their links up's together, whichever is slower, after a round trip
	uint64_t pulled_ns(uint64_t bytes, int holders) const;
	// A shard's weights go in ranges (v_shard W(q, r)): what a taker puts together in its memory, and a giver reads from its
	// storage, at once. As much as one holder has in flight to its taker, its link up for the longest round trip (twice
	// the delay and the jitter's span), in whole pieces, and 64 KiB at least: as a range comes whole the next is begun of
	// its holder, its pieces asked from the first (Receiving::expect), and that ask's round trip hides behind the other
	// range coming (shard_ranges_in_turn), so the holder's link up does not idle. Its read hides too where the taker's
	// window bounds what comes (several give: its link down is the bound); where one or two give, only as much of it as
	// the round trip's margin (twice the jitter: the longest less the mean), a longer read leaving the holder's link idle
	// that much more a range (a microSD's read of a range, about 6.5 ms against 4: some 5% of such a pull)
	uint64_t shard_range_bytes() const;
	int shard_ranges(uint64_t bytes) const;
};

// A shard's ranges two at a time, one ending as the next begins, which keeps a link busy: of one holder at a time, at its
// taker (ShardPulling); waiting to be written into the taker's storage (it writes faster than its link down brings them,
// so they wait only while it is busy with else); given at once by a node (BulkGiving: what one taker asks of it fills its
// link up; another asks another holder)
constexpr int shard_ranges_in_turn = 2;

// The room, in datagrams, a node's sockets keep for what goes and comes at once (what the protocol asks of its host's
// network besides carrying datagrams). Out: what its link up lets go at once (Link::send_buffer_datagrams). In: what may
// come unasked at once, by the value graph, pushed or answered alike: a chunk's input from the stage before (with a
// handoff, the stage before's P partial sums of it too), on a partner of the head its stages' shards' best, the other
// P - 1 ranks' partial sums of one all-reduce, and the head's input; what it asked in pieces (checkpoints, KV caches):
// its link down's window at the longest round trip (Downlink::window, twice trip_ms); a chunk's rows of the tables (on a
// stage that reads tables it does not hold: TableRowsPulling); and small_datagrams of other kinds at once (records,
// questions, answers, polls: a choice, room for that many besides; among them, of the answers to a node that became
// ready, ready_answers_a_tick a tick at most, however many neighbours it has: RecordExchange::ready_answer). sum_token,
// hand_token, head_token, rows_token: the
// largest partial sum a token, what a stage hands on a token, the head's input, the most a token's rows of a stage's tables
// are (0: not known: a coordinator, a requester; none)
struct DatagramRoom {
	int64_t in = 0, out = 0;
};
constexpr int64_t small_datagrams = 128;
constexpr int64_t ready_answers_a_tick = small_datagrams / 4;
DatagramRoom datagram_room(const Layout &layout, const Link &link, const Settings &set, uint64_t sum_token, uint64_t hand_token,
			   uint64_t head_token, uint64_t rows_token);

// a checkpoint X(q, i) or a KV cache Z(q, i) a node gives, to a node: (request, its name, to whom); a message
// passed on in the same lane (Transport::relay_msg), its name none
using BulkId = std::tuple<uint32_t, ValueName, int>;

// What a link up measures of itself (the runtime's counts; nothing is decided by them): the times what waited for it
// found it idle, let go only after the link was free (the event that lets it go late: a wake later than half a segment,
// or the device's core busy), and for how long in all. The segment's premise (segment_ns) is that this stays near 0
struct UplinkCounts {
	uint64_t link_idled = 0, link_idle_ns = 0;
	template <class F> void each(F &&f) const
	{
		f("link_idled", link_idled);
		f("link_idle_ns", link_idle_ns);
	}
};

// The link up: the one way a process's endpoints send (a device's node and the coordinators it holds share one; a
// requester has its own). Everything waits in `queue` in the order it goes and leaves as the link is free, a segment of
// it at a time (pace, at both ends of each event of its endpoints'), so that what the kernel holds is that much at most
// (send_buffer_datagrams), whatever is sent at once. The order: lane now, as sent (what a step waits on and what is small:
// values, records, questions, answers, polls, assignments, tokens); then a checkpoint's or a KV cache's pieces, those of a
// pushed copy behind the rest by the order the copies were begun. A value's datagrams wait as its bytes shared (Bytes),
// not copied.
struct Uplink {
	explicit Uplink(const Link &l) : link(l) {}
	struct OutgoingBulk {
		int waiting = 0;	// its datagrams in `queue`
		uint64_t until = 0;	// when the last of them has left the link up
		std::map<int, int> queued;	// its pieces in `queue`, by index (how many copies: one through a relay too)
		int count = 0;		// its pieces
		int highest_left = -1;		// the highest of them that has left (or gone from `queue`)
		uint64_t asked = 0;	// when its taker last asked for some
		// given lately: its pieces wait, or the last left less than `after` ago (its bytes kept for the pieces
		// pulled again)
		bool lately(uint64_t now, uint64_t after) const { return waiting > 0 || now < until + after; }
	};
	struct QueuedPiece {
		NodeNetwork *net = nullptr;	// the endpoint it is from (a device's node, or a coordinator it holds)
		int dst = -1;			// the endpoint it goes to (a piece passed on: the node that passes it on)
		std::variant<Msg, PieceRun> what;	// a datagram made, or one of a value's, its bytes shared
		size_t bytes = 0;		// its data's
		BulkId g;			// a checkpoint's or a KV cache's, or a message passed on (lane now: none)
		int piece = -1;			// ... the index of the piece it is (-1: a whole one, or a message passed on)
		uint64_t key = 0;		// the order: 0 lane now; 1 + a pushed copy's rank (push_ranks; 0: not one) the rest
	};

	// in lane now, from endpoint `net` to endpoint dst: a datagram; each datagram of a value's run, as the run says
	void put(NodeNetwork &net, int dst, Msg &&m);
	void put_run(NodeNetwork &net, int dst, const PieceRun &r);
	// when all that waits in lane now will have left the link, as it reckons now
	uint64_t free_at(uint64_t now) const { return std::max(free, now) + waiting_now; }
	size_t datagram_max() const { return (size_t)link.datagram_max; }	// a message's data at most
	size_t piece_max() const { return (size_t)link.piece_max(); }	// a value's pieces' (Link::piece_max)
	size_t waiting() const { return queue.size(); }		// datagrams that wait to go

	// g given (again), of `count` pieces; asked by piece now (w), those of w's pieces that wait here still for g's
	// node are not queued again: w without them (in `left`), and waiting set
	const PullItem *begin(uint64_t now, const BulkId &g, int count, const PullItem *w, PullItem &left, bool *waiting);
	// one of g's from endpoint `net` to node dst (the node it goes to; one passed on: the node that passes it on): a
	// piece, its index (-1: a whole one, or a message passed on); behind lane now and all but what of a pushed copy
	// begun after g waits (push_begun)
	void add(NodeNetwork &net, const BulkId &g, int dst, Msg &&m, int piece = -1);
	// What may go now goes: until the link is reckoned busy a millisecond ahead, a value's datagrams to one endpoint
	// together (the network may take them so). When to be woken to go on (NodeNetwork::wake_at), 0: nothing waits
	uint64_t pace(uint64_t now);
	const UplinkCounts &counts() const { return counts_; }
	// g waits here, or has not left the link up yet
	bool in_flight(uint64_t now, const BulkId &g) const;
	// when g will have left the link up, as it reckons now; being read (`read`): as if it were read now, behind all
	// that waits
	uint64_t until(uint64_t now, const BulkId &g, bool read) const;
	const OutgoingBulk *going_of(const BulkId &g) const;
	// the steps of request req's shard `shard`'s checkpoints given lately (OutgoingBulk::lately), as of now
	std::set<int32_t> checkpoints_given(uint32_t request_id, int32_t shard, uint64_t now, uint64_t after) const;
	// ... of every request and shard: (request, shard, step)
	std::set<std::tuple<uint32_t, int32_t, int32_t>> checkpoints_given(uint64_t now, uint64_t after) const;
	// Drop: what waits of a request's checkpoints it no longer keeps goes no more
	void unsend(uint32_t request_id, const CheckpointRetention &kept);
	// Where: a pushed copy begun (its pieces go behind those of the copies begun before it), and ended
	void push_begun(const BulkId &g) { push_ranks[g] = ++push_rank_last; }
	void push_ended(const BulkId &g) { push_ranks.erase(g); }
	bool pushed(const BulkId &g) const { return push_ranks.count(g) > 0; }

	// the bytes of what it gave lately (read, pushed, or a KV cache snapped), by (request, name): kept while their
	// pieces wait, and `after` the last has left (expire), for the pieces pulled again; a shard's range's, until each
	// of its pieces has left (left)
	std::shared_ptr<const std::vector<char>> bytes(uint32_t request_id, const ValueName &n) const;
	int holds(uint8_t kind) const;		// how many of those it holds are of this kind (a shard's: those it gives now)
	void hold_given(uint32_t request_id, const ValueName &n, std::shared_ptr<const std::vector<char>> data);
	void forget(uint32_t request_id, const ValueName &n) { given.erase({ request_id, n }); }
	void forget_checkpoints(uint32_t request_id, const CheckpointRetention &kept);	// Drop: a request's it no longer keeps
	void expire(uint64_t now, uint64_t after);

private:
	const Link &link;
	uint64_t free = 0;		// when all it let go has left the link
	uint64_t waiting_now = 0;	// the link's time of what waits in lane now
	std::deque<QueuedPiece> queue;	// in the order they go: by key, then as queued
	std::map<BulkId, OutgoingBulk> going;
	// Where: the copies the node pushes that are in flight, by the order begun: the pieces of one go only
	// when none begun before it has any waiting
	std::map<BulkId, uint64_t> push_ranks;
	uint64_t push_rank_last = 0;
	std::map<std::pair<uint32_t, ValueName>, std::shared_ptr<const std::vector<char>>> given;
	uint64_t wake = 0;		// when it asked to be woken (0: not asked)
	bool held = false;		// the last pace left some waiting: the link busy until `free`
	UplinkCounts counts_;
	void enqueue(QueuedPiece &&l);
	void left(const QueuedPiece &l);	// one of a checkpoint's or KV cache's, or one passed on, has gone from `queue`
};

// The link down: what came lately, and of the checkpoints and KV caches that come to the node in pieces, the
// pieces it lets be asked and not come (its window), by the trips its givers' answers take
struct Downlink {
	Downlink(const Link &l, const Settings &s) : link(l), set(s) {}
	// a value, a checkpoint or a KV cache, or a piece of one, came: the missing timeout starts again
	// after it (Pull)
	void came(uint64_t now) { last = now; }
	uint64_t missing_deadline() const { return last + ms_ns(set.missing_timeout_ms); }
	// what the node's link down takes in a trip and a millisecond more. Fewer, it would idle while the asks cross the
	// network; more, they wait on it, or in the givers' queues, and the values to the node behind them.
	int window(uint64_t trip) const;
	// the shortest trip seen from an ask of node x to the first piece of its answer (a millisecond before any): the
	// network's, not the queue's. A longer one is the giver's queue (its values ahead, the other nodes it gives to):
	// a window sized by it would ask more, which waits there and makes the next trip longer still.
	uint64_t trip_of(int x) const;
	// how long x's answer to an ask takes: as long as the last trip timed; before one, a round trip at the latest
	// (twice Settings::trip_ms). Before a trip is timed, the window is small and the wait long: each the cautious side
	uint64_t answer_time(int x) const;
	void timed(int x, uint64_t trip);

private:
	const Link &link;
	const Settings &set;
	uint64_t last = 0;
	std::map<int, uint64_t> trips, lasts;
};

}	// namespace protocol
