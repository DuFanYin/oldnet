// Pulling what a request waits for (pulling.cpp; docs/protocol.md, "Pulling a missing value"): the evidence of who has
// it, its pieces pulled from one node at a time, asking about what has not come, asking everyone, a lost value. A
// checkpoint it waits for is asked of its locations, and found at a lost value, as BulkPulling says (what is of a whole
// KV cache's size comes at this node's pace: bulk_pulling.h).
// A rule: it holds no KV cache. What it knows is the request's things' (ValueWait, AskedPeers, ValueStore,
// KvCacheSource) and the node's facts (node); it concludes across them and sends. When a value is pulled, by the
// evidence of where it is (PullStage), is PullTiming's (pull_timing.h); what a lost value is, lost.h's. The core hands
// it what comes and each tick, and has it ask for what a step waits for (ask).
#pragma once

#include <cstdint>
#include <map>
#include <vector>

#include "protocol/link.h"
#include "protocol/node/delivery/bulk_pulling.h"
#include "protocol/node/delivery/pull_timing.h"

namespace protocol {

class Pulling {
public:
	Pulling(const NodeContext &node, const Link &link, NodeCounts &counts, NodeLog &log, Transport &transport,
		BulkPulling &bulk, const Downlink &down, const PullTiming &timing, const Pushes &pushes)
		: node(node), link(link), counts(counts), log(log), transport(transport), bulk(bulk), down(down),
		  timing(timing), pushes(pushes)
	{
	}

	// A piece of value n, or of a checkpoint or a KV cache, came (a whole one: true at once): put together with those
	// that came; true once it is whole, m then holding the whole (the requests: the others' bulk pulls paced with it)
	bool piece_in(NodeRequest &c, const ValueName &n, Msg &m, const ReturnPath &from, std::map<uint32_t, NodeRequest> &requests);
	// a value came, as a push or an answer; node x made n (what it says of it)
	void value_came(NodeRequest &c, const ValueName &n, const Msg &m, const ReturnPath &from);
	void made_by_in(NodeRequest &c, int x, const ValueName &n, const Msg &m);

	// what a step waits for: asked for, answered
	void ask(NodeRequest &c);
	void answer_in(NodeRequest &c, const ReturnPath &from, int32_t q, bool can_progress, const std::vector<ValueName> &names, int32_t in_flight_ms);
	void round(NodeRequest &c);
	void pull_pieces(NodeRequest &c);
	void pull_missing(NodeRequest &c);

	// whom to ask: the evidence of who has it (asked in the one order: NodeContext::ask_order); a lost value
	std::vector<int> targets(const NodeRequest &c, const ValueName &n, bool wide) const;
	bool lost(const NodeRequest &c, const ValueName &n) const;

private:
	// the steps of ask and pull_pieces (and pull_missing: of the values known missing alone), and their pulls sent
	void whom_to_ask(NodeRequest &c, std::map<int, std::vector<PullItem>> &by, std::map<ValueName, std::vector<int>> &due);
	void ask_one(NodeRequest &c, const ValueName &grp, std::vector<int> &xs, std::map<int, std::vector<PullItem>> &by);
	void pull_pieces_of(NodeRequest &c, std::vector<ValueName> names, bool missing_only);
	void pieces_pull(NodeRequest &c, const ValueName &n, const ValueName &t, std::map<int, std::vector<PullItem>> &by);
	std::vector<int> piece_sources(const NodeRequest &c, const ValueName &n, const IncomingValue *k, int shown) const;
	void send_pulls(NodeRequest &c, const std::map<int, std::vector<PullItem>> &by, bool pieces);

	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	NodeLog &log;
	Transport &transport;
	BulkPulling &bulk;		// a checkpoint waited for: whom it is asked of, and a lost value of it
	const Downlink &down;		// this node's link down: whether the missing timeout passed
	const PullTiming &timing;	// when a value is pulled: the evidence of it
	const Pushes &pushes;		// what should have come unasked: missed, or its repair coming; whose link up is busy pushing
};

}	// namespace protocol
