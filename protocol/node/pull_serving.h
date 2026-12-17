// Serving pulls (pull_serving.cpp): the answer to a pull, the value or the record that says why not (pull_msg); a
// promise to say when a value asked about is made (promise; kept by Pushing::keep_promises); the evidence for pushing to
// the late that a pull is (late); a checkpoint asked for (StoredCheckpoints::give); and state transfer at the giver: a
// whole state given to the nodes of the shard that asked (give_snapshot, give_state, say_state_coming). A rule over
// Pushing, whose messages it gives: it holds no state, reads and writes a request's things, and sends. The node hands
// it the pulls and the asks for a state that come.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/node/pushing.h"

namespace protocol {

class PullServing {
public:
	PullServing(const NodeFacts &node, const Link &link, NodeCounts &counts, Transport &transport, StoredCheckpoints &checkpoints,
		    OwnRecord &own, Pushing &pushing)
		: node(node), link(link), counts(counts), transport(transport), checkpoints(checkpoints), own(own),
		  pushing(pushing)
	{
	}

	void pull_msg(NodeRequest &c, const Msg &m, const ReturnPath &from);
	Msg request_msg(const NodeRequest &c) const;
	void promise(NodeRequest &c, const ValueName &n, int src, bool ask);
	void late(NodeRequest &c, int src, uint64_t born, size_t bytes, int32_t waited_ms, bool sent_there);

	// state transfer, at the giver
	void give_snapshot(NodeRequest &c, std::vector<char> &&packed);
	bool give_state(const NodeRequest &c, const PullItem &w, const ReturnPath &from, bool *waiting = nullptr);
	void say_state_coming(const NodeRequest &c, const ReturnPath &asker, const ValueName &n);

private:
	// the answer to one pull as it is made: the way the pull came (from) and the node or client that pulled (src), how
	// long it says it has waited (waited, ms; -1: not said), and the record that says no to what it is not given (nots),
	// with until when what is said to be on its way will have left this node's link up (until: NAME_COMING); sums: the
	// all-reduces' sums given for partial sums pulled, each once
	struct PullAnswer {
		const ReturnPath &from;
		int src;
		int32_t waited;
		std::vector<ValueName> nots;
		std::set<ValueName> sums;
		uint64_t until;
	};
	void answer_item(NodeRequest &c, const PullItem &w, PullAnswer &a);
	bool answer_bulk(NodeRequest &c, const PullItem &w, PullAnswer &a);
	bool answer_kept(NodeRequest &c, const PullItem &w, PullAnswer &a);
	void give_value(NodeRequest &c, const PullItem &w, const ValueName &vn, bool made_here, PullAnswer &a);
	void answer(const PullAnswer &a, Msg &&m, bool reliable);
	void say_not(const NodeRequest &c, const PullAnswer &a);

	const NodeFacts &node;
	const Link &link;
	NodeCounts &counts;
	Transport &transport;
	StoredCheckpoints &checkpoints;
	OwnRecord &own;			// a record to say no with (next_record)
	Pushing &pushing;
};

}	// namespace protocol
