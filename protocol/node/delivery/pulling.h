// Pulling what a request waits for (pulling.cpp; docs/protocol.md, "Pulling a missing value"): the evidence of who has
// it, its pieces pulled from one node at a time, asking about what has not come, asking everyone who can have it (its
// locations, request/locations.h, which are a definition: whom first and when everyone is the pulling's choice). A
// checkpoint it waits for is asked of its locations, as BulkPulling says (what is of a whole KV cache's size comes at
// this node's pace: bulk_pulling.h).
// A rule: it holds no KV cache. What it knows is the request's things' (ValueWait, ValueAnswers, AskedPeers,
// Receiving, ValueStore, KvCacheSource) and the node's facts (node); it concludes across them and sends. When a value is pulled, by the
// evidence of where it is (PullStage), is PullTiming's (pull_timing.h); whether one is lost, by the answers it got,
// lost_value's (request/locations.h). The core hands
// it what comes and each tick, and has it ask for what a step waits for (ask).
#pragma once

#include <cstdint>
#include <map>
#include <vector>

#include "protocol/link.h"
#include "protocol/node/delivery/bulk_pulling.h"
#include "protocol/node/delivery/pull_timing.h"
#include "protocol/node/request/locations.h"

namespace protocol {

// What pulling uses of the node (the node holds one, and each Pulling is made of it and a request)
struct PullingParts {
	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	Transport &transport;
	const BulkPullingParts &bulk_parts;	// a checkpoint waited for: whom it is asked of, and a lost value of it
	const Downlink &down;			// this node's link down: whether the missing timeout passed
	const PullTimingParts &timing_parts;	// when a value is pulled: the evidence of it
	const Pushes &pushes;			// what should have come unasked: missed, or its repair coming; whose link up is busy pushing
};

// Pulling what one request waits for (made where it is used, of the node's part and the request): it reads the
// request (NodeRequest), and writes what the nodes asked answered (ValueAnswers, the request's evidence), what of its
// values is coming (Receiving), whom it asked (AskedPeers), what came straight from the others (PeerArrivals) and
// whether it pulled a step's input whole (CatchingUp).
class Pulling : private PullingParts {
public:
	Pulling(const PullingParts &p, RequestDelivery &d)
		: PullingParts(p), c(d.request), answers(d.request.heard.answers), receiving(d.receiving), asked(d.asked),
		  arrivals(d.arrivals), catching(d.catching), timing(p.timing_parts, d), bulk(p.bulk_parts, d), places(d.request, p.node)
	{
	}
	// the request's locations as this round has them (each kind drawn once in it)
	Locations &locations() { return places; }

	// A piece of value n, or of a checkpoint or a KV cache, came (a whole one: whole at once): put together with those
	// that came; whole once it is, m then holding the whole; what the node's pace of what comes in bulk is to hear
	// of it (BulkPacing::piece)
	struct PieceIn {
		bool whole = false;
		BulkPiece bulk;
	};
	PieceIn piece_in(const ValueName &n, Msg &m, const ReturnPath &from);
	// a value came, as a push or an answer
	void value_came(const ValueName &n, const Msg &m, const ReturnPath &from);
	// node src, on shard q, answered a pull of this node's without the values (rec_no)
	void answer_in(const ReturnPath &from, int32_t q, bool can_progress, const std::vector<ValueName> &names, int32_t in_flight_ms);

	// A round, every tick, once what it waits for is looked at (Node::look_at_wait), in this order: the nodes asked
	// widened to everyone who can have it when those asked first give no hope (widen); (the loop: a lost value found and
	// declared, once the scheduling's Policies::lost_check_due has it look: lost_value, RequestActions::declare_lost);
	// what is missing pulled (pull_pieces); the rest asked about (ask)
	void widen();
	void ask();
	// what is missing pulled: of what it waits for and what comes in pieces (pull_pieces); of what it waits for,
	// only what is known missing now, as a wait begins (pull_missing)
	void pull_pieces();
	void pull_missing();
	// asked about at once, what it waits for having come to be known made since it was asked (as a wait is looked at)
	void ask_if_all_made();

	// The request itself (v_request), which this node lacks: every node needs it, since any may take the coordinator's role
	// over (protocol/succession.h); stage 0 waits for it besides, as its next step's input, and pulls it as any value it
	// waits for. Pulled of `sender`, the way its message came, when that is the request's requester (it has the request)
	// or the message is the first this node hears of the request (first: the sender is there and takes part); and every
	// poll period, of the coordinators it hears, else of the other ready nodes of its shard that are alive
	void pull_request_of(const ReturnPath &sender, bool first);
	void pull_request();

private:
	Msg request_pull() const;
	void made_by_in(int x, const ValueName &n, const Msg &m);
	// the steps of ask and pull_pieces (and pull_missing: of the values known missing alone), and their pulls sent.
	// pull_pieces_of judges each name as it comes to it: pulling one value's pieces can have it pulled from every node
	// that can have it (PiecePull::round), which changes how another waited for as it is pulled
	// (PullTiming::pulled_as)
	void whom_to_ask(std::map<int, std::vector<PullItem>> &by, std::map<ValueName, std::vector<int>> &due);
	void ask_one(const ValueName &grp, std::vector<int> &xs, std::map<int, std::vector<PullItem>> &by);
	void pull_pieces_of(std::vector<ValueName> names, bool missing_only);
	void pieces_pull(const ValueName &n, const ValueName &t, std::map<int, std::vector<PullItem>> &by);
	std::vector<int> piece_sources(const ValueName &n, const IncomingValue *k, int shown) const;
	void send_pulls(const std::map<int, std::vector<PullItem>> &by, bool pieces);

	const NodeRequest &c;
	ValueAnswers &answers;
	Receiving &receiving;
	AskedPeers &asked;
	PeerArrivals &arrivals;
	CatchingUp &catching;
	const PullTiming timing;
	BulkPulling bulk;
	mutable Locations places;
};

}	// namespace protocol
