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

#include "protocol/node/delivery/pushing.h"

namespace protocol {

class PullServing {
public:
	PullServing(const NodeFacts &node, const Link &link, NodeCounts &counts, Transport &transport, StoredCheckpoints &checkpoints,
		    OwnRecord &own, Pushing &pushing, StateChain &chain)
		: node(node), link(link), counts(counts), transport(transport), checkpoints(checkpoints), own(own),
		  pushing(pushing), chain(chain)
	{
	}

	void pull_msg(NodeRequest &c, const Msg &m, const ReturnPath &from);
	Msg request_msg(const NodeRequest &c) const;
	void promise(NodeRequest &c, const ValueName &n, int src, bool ask);
	void late(NodeRequest &c, int src, uint64_t born, size_t bytes, int32_t waited_ms, bool sent_there);

	// state transfer, at the giver: a node of its shard asks for its whole state (K_STATE_REQ)
	void state_req_msg(NodeRequest &c, const Msg &m, const ReturnPath &from);
	void give_snapshot(NodeRequest &c, std::vector<char> &&packed);
	bool give_state(const NodeRequest &c, const PullItem &w, const ReturnPath &from, bool *waiting = nullptr);
	void say_state_coming(const NodeRequest &c, const ReturnPath &asker, const ValueName &n);

	// On its way: a pull of a checkpoint this node holds (w.name, of the request of h: a K_CHECKPOINT of it from this
	// node, unnamed) goes later, in pieces as a value goes (pieces.h): those the pull wants by piece (WANT_THESE: a
	// window the taker asks, or those it lost), else its first ones, the rest at the taker's pace (a checkpoint is asked
	// of one giver at a time, Get: the question is answered with it), behind what else this node sends; the way the pull
	// came. Its bytes are read off the loop (StoredCheckpoints::read_for), once for every node that pulls it meanwhile;
	// given lately, they are still on the link up, for the pieces asked. One on its way to the node that pulls the whole
	// (being read, its pieces waiting for this node's link up or not yet off it) is neither read nor sent again: the
	// answer says it is coming (NAME_COMING), as of a value; so are pieces asked that wait here still for that node
	// (waiting: they are not queued again). False: it is not here.
	// A checkpoint or a whole state on its way to node x (g): being read for it, its datagrams waiting for this node's
	// link up, or not yet off it; when it will have left the link up, as it reckons now (being read: as if it were read
	// now, behind all that waits)
	bool given_coming(const BulkId &g) const;
	uint64_t given_until(const BulkId &g) const;
	bool give_checkpoint(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting = nullptr);
	// What node asker.src wants of checkpoint X(q, step) of the request of h, its bytes `data` (read, or still on the
	// link up), the way its pull came (asker.via)
	void answer_checkpoint(const MsgHeader &h, int32_t q, int32_t step, const ReturnPath &asker, const std::vector<char> &data,
			       const PullItem &w, bool *waiting = nullptr);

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
	StateChain &chain;		// a snapshot begun for a state asked for
};

}	// namespace protocol
