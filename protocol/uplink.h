// A node's link up (Link::up_mbit): the pieces it gives leave in the order given, no faster than the link takes them,
// so that they wait here and not on the link, each as it was given (what it gives it holds until it left); a piece given
// again while it waits keeps its place. A value of one piece goes twice (Switches::sent_twice), the second after what
// waits when the first leaves: a loss costs the wait, not an ask again. What else the node sends (asks, records, an answer with no piece) goes
// at once, and takes the link's time all the same (sent).
//
// The pieces a step waits for go first, so that no step waits behind a snapshot or a shard's weights on their way to a
// node (a checkpoint's copy, a KV cache taken): those go when none waits.
//
// It knows the pieces and their names' kinds, nothing of the requests: whom a piece is not sent to (one absent) and what
// a datagram carries beside it are the node's (drain's absent and send).
#pragma once
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/datagram.h"
#include "protocol/settings.h"

namespace protocol {

class Uplink {
public:
	// its own link's condition, and whether a value of one piece goes twice
	Uplink(const Timing &times, const Link &link, bool sent_twice) : times(times), link(link), sent_twice(sent_twice) {}

	// a datagram of this many bytes leaves at `now`: the link is taken until it has sent it
	void sent(size_t bytes, uint64_t now)
	{
		free_at_ = std::max(free_at_, now) + times.on_link(link, bytes);
	}
	uint64_t free_at() const { return free_at_; }	// when it has sent all it was given

	// The pieces of the window asked, each to go in a datagram of its own, behind what it gave before: but those waiting
	// already, and those that may be on their way, sent after the latest the asker heard (echo) and less than two trips
	// after they left (the ask crossed them; one asked later than that was lost). asker: the condition of the link to it
	void give(int32_t to, const Ask &a, const std::vector<char> &bytes, uint64_t echo, uint64_t now, const Link &asker);

	// The pieces that wait, as many as the link takes by the next tick (a datagram's worth ahead). absent(to): the piece
	// is dropped; send(to, piece): the node sends it in a datagram (sent) and gives that one's stamp
	template <class Absent, class Send> void drain(uint64_t now, uint64_t tick, Absent absent, Send send)
	{
		while ((!outbox.empty() || !bulk_outbox.empty()) && free_at_ < now + tick) {
			std::deque<Queued> &first = outbox.empty() ? bulk_outbox : outbox;
			Queued q = std::move(first.front());
			first.pop_front();
			if (!q.again)
				queued.erase({ q.to, q.piece.name, q.piece.off });
			if (absent(q.to))
				continue;
			if (!q.again && q.piece.total <= piece_bytes && sent_twice)
				first.push_back(Queued{ q.to, q.piece, true });
			const std::pair<int32_t, Name> key{ q.to, q.piece.name };
			const uint32_t off = q.piece.off;
			const uint64_t stamp = send(q.to, std::move(q.piece));
			gave[key][off] = Gave{ stamp, free_at_ };
		}
	}

	// what left this long ago is forgotten: asked again, it was lost
	void forget(uint64_t now, uint64_t after);

private:
	const Timing times;
	const Link link;
	const bool sent_twice;
	struct Queued {
		int32_t to;
		Piece piece;
		bool again = false;	// the second
	};
	std::deque<Queued> outbox;		// of the values a step waits for
	std::deque<Queued> bulk_outbox;		// of a snapshot or a shard's weights: sent when none of those waits
	std::set<std::tuple<int32_t, Name, uint32_t>> queued;
	uint64_t free_at_ = 0;
	// the pieces that left, for a timeout: by asker and value, by offset, the stamp of the datagram and when it left the
	// link as the node paces it (free_at once it was sent). A piece asked again by one whose ask echoes an earlier stamp,
	// less than two trips after it left, crossed the ask and is not given again; one asked by an ask that echoes it or a
	// later, or later than that, was lost
	struct Gave {
		uint64_t stamp, left;
	};
	std::map<std::pair<int32_t, Name>, std::map<uint32_t, Gave>> gave;
};

}	// namespace protocol
