// What this node has said of the requests: the requester it speaks of to everyone for a poll period because its mark
// was just written (the news), the requester it last spoke of to each node in that node's turn, and whether it has
// heard a node yet; and by these, which requests it speaks of to an endpoint (says). What the others said of the
// requests is theirs (Entry::turn, Headers).
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

#include "protocol/serving/headers.h"

namespace protocol {

class Told {
public:
	explicit Told(int32_t nodes) : spoke_((size_t)nodes, -1) {}

	// A requester's mark was written: it is news once, however many of its marks are written before it is said.
	void mark_written(int32_t requester)
	{
		if (std::find(queue_.begin(), queue_.end(), requester) == queue_.end())
			queue_.push_back(requester);
	}
	// The news is replaced by the next written (none: by none) once it was said for `poll`, or at once if there is
	// none.
	void tick(uint64_t now, uint64_t poll);
	int32_t news() const { return news_; }	// the requester said as news now (-1: none)

	// A node was heard. Before the first, this node cannot say how far the requests' numbers are (Datagram::next).
	void heard_node() { heard_node_ = true; }
	bool heard_a_node() const { return heard_node_; }

	// The requester to speak of to node `to` in its turn (-1: none): the news, unless that is `mine` (the requester
	// of the request this node computes, spoken of anyway; -1: it computes none); else the one after the one spoken
	// of to `to` last in the headers' order (Headers::after), `mine` passed over. known: this node keeps an entry
	// of what `to` said (Evidence::seen). Only then is the turn with `to` remembered: a node never heard nor asked
	// is spoken to of the first each time.
	int32_t turn(int32_t to, bool known, int32_t mine, const Headers &headers);

	// What it says of the requests to endpoint `to` (an endpoint past the nodes is a requester), each requester's
	// once, as the headers have them (Headers::said), and one past the greatest number it knows of (Datagram::next).
	// To a node: the one in its turn (turn): the one that is new, a poll period long; else, to each node, the next
	// after the one it spoke of to it last, which goes round them all. The one of `mine`, which it computes. And
	// the one that node computes: if it is this one too, or the node computes none, the one that node spoke of in
	// its turn last. So who speaks of a request hears what became of it, whoever that is; and what a node says
	// takes no more bytes for more requesters. To a requester: of its own, and how far the numbers are once it
	// heard a node (0 before). theirs: what the node said, as this node heard it (none: it keeps no entry of it)
	struct Theirs {
		int32_t computes = -1;	// the requester of the request it computes (-1: none)
		int32_t turn = -1;	// the requester it last spoke of in its turn (-1: none yet)
	};
	struct Says {
		std::vector<Headers::Said> requests;
		uint32_t next = 0;
	};
	Says says(int32_t to, const std::optional<Theirs> &theirs, int32_t mine, const Headers &headers);

	// Memory budget (Node::held_most): per node, the requester last spoken of to it; per requester heard, its place
	// in the queue of news.
	static uint64_t held_most(int32_t nodes, int requesters) { return ((uint64_t)nodes + (uint64_t)requesters) * sizeof(int32_t); }

private:
	// requesters whose mark was written and not yet said as news, in the order written
	std::deque<int32_t> queue_;
	int32_t news_ = -1;
	uint64_t news_at_ = 0;		// since when news_ is said
	bool heard_node_ = false;
	// By node: the requester last spoken of to it in its turn (-1: none yet). One number per node from the start,
	// not created and erased with the node's entry in Evidence::seen: it says the same as if it were kept there,
	// but only because a node's entry there is never erased.
	std::vector<int32_t> spoke_;
};

}	// namespace protocol
