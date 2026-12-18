// Pulling what a request waits for (pulling.cpp; docs/protocol.md, "Pulling a missing value"): the evidence of who has
// it, its pieces pulled from one node at a time, asking about what has not come, asking everyone, a dead end. A
// checkpoint it waits for is asked of its holders, and found at a dead end, as BulkPulling says (what is of a whole
// state's size comes at this node's pace: bulk_pulling.h).
// A rule: it holds no state. What it knows is the request's things' (ValueWait, AskedPeers, IncomingValues,
// StateRecovery) and the node's facts (node); it concludes across them and sends. The core hands it what comes and
// each tick, and has it ask for what a step waits for (ask, all_made).
//
// A value larger than a datagram comes in pieces (pieces.h), pushed or pulled. A node that lacks a value
// it needs judges what is lost by what comes, not by how long it waited. A missing piece before one that came is
// lost (a node sends a value's pieces in order, and they keep it on the way), or, of a value that comes with its
// parity (with_parity), once the parity came, which puts one piece missing together. The pieces missing after every
// one that came may be on their way behind other values (a link that queues delivers late, not never): they are lost
// once its link has been quiet for Settings::quiet_ms. Those lost it pulls, by a bitmap, from one node that has
// the value (the first of ask_order), then from the next if that one gives none. A checkpoint comes in pieces
// too, and what is missing of it is pulled so, from the node it came from (BulkPulling::ask_pieces). A value of which
// nothing came may not be made yet, or may be behind what still comes: it is asked about once nothing of what the node waits for,
// nor of the all-reduce it waits in, has come for Settings::quiet_ms, when it is known to be made, else after the
// wait (quiet_ms for a partial sum, ask_after_ms for the rest). It is asked for from one node, which gives it when it
// fits a datagram (an all-reduce's partial sums as one: the sum, or those partial sums); the others asked only
// say, with their record, that they have it (its pieces are then pulled from one node, once the link is quiet) or
// that it is on its way, or that they have not. A value a node has is pulled from it, whatever the value's pusher
// says: its "not yet" shows that the value is not lost, not that it comes soon. So a pull adds to a link only what
// was lost or is late, once.
//
// It asks first the nodes that can have it: those that make it on the shard it comes from, the nodes of
// its own shard (which take the same inputs), and for a token the request's clients. A node pulled from
// gives the value if it has it, whoever pulls (in pieces, and through the node that passed the pull on, if one
// did: relay_pieces); if not, it answers with its record. When none of the nodes
// asked first that make the value gives hope (it is not there, or its record says it is beyond that step or has no
// usable state), the node asks everyone who can have it: the whole stage that makes it and the whole stage
// that takes it. It asks each node again by that node's answers (ask_due): once an answer is overdue, a poll
// period after an answer. From their records it can tell when the value is at a dead end: nobody has it and
// nobody will compute it again.
#pragma once

#include <cstdint>
#include <map>
#include <vector>

#include "protocol/link.h"
#include "protocol/node/bulk_pulling.h"
#include "protocol/node/pushing.h"

namespace protocol {

class Pulling {
public:
	Pulling(const NodeFacts &node, NodeCounts &counts, NodeLog &log, Transport &transport, Pushing &pushing, BulkPulling &bulk,
		const Downlink &down)
		: node(node), counts(counts), log(log), transport(transport), pushing(pushing), bulk(bulk), down(down)
	{
	}

	// a value came, as a push or an answer; node x made n (what it says of it)
	void value_came(NodeRequest &c, const ValueName &n, const Msg &m, const ReturnPath &from);
	void made_by_in(NodeRequest &c, int x, const ValueName &n, const Msg &m);

	// what a step waits for: made (and by whom), asked for, answered
	bool made(const NodeRequest &c, const ValueName &n) const;
	bool all_made(const NodeRequest &c) const;
	int sender_passed(const NodeRequest &c, const ValueName &t) const;
	PullStage stage_of(const NodeRequest &c, const ValueName &n) const;
	void ask(NodeRequest &c);
	void answer_in(NodeRequest &c, const ReturnPath &from, int32_t q, bool usable, const std::vector<ValueName> &names, int32_t coming);
	void round(NodeRequest &c);
	void pull_pieces(NodeRequest &c);
	void pull_lost(NodeRequest &c);

	// whom to ask: the evidence of who has it (asked in the one order: NodeFacts::ask_order); a dead end
	std::vector<int> targets(const NodeRequest &c, const ValueName &n, bool wide) const;
	bool dead_end(const NodeRequest &c, const ValueName &n) const;

private:
	bool value_dead_end(const NodeRequest &c, const ValueName &n) const;
	// the evidence that a value is made (made)
	bool counts_for(const NodeRequest &c, const ValueName &n, bool by_pushers, int x) const;
	bool head_input_asked(const NodeRequest &c, const ValueName &n, bool by_pushers) const;
	bool allreduce_told(const NodeRequest &c, const ValueName &n) const;
	bool passed_by_maker(const NodeRequest &c, const ValueName &n, bool by_pushers) const;
	bool sum_slice_here(const NodeRequest &c, const ValueName &n) const;
	bool input_told_of(const NodeRequest &c, const ValueName &n) const;
	bool done_by_records(const NodeRequest &c, const ValueName &n, bool by_pushers) const;
	// the steps of ask and pull_pieces (and pull_lost: of the values known lost alone), and their pulls sent
	void whom_to_ask(NodeRequest &c, std::map<int, std::vector<PullItem>> &by, std::map<ValueName, std::vector<int>> &due);
	void ask_one(NodeRequest &c, const ValueName &grp, std::vector<int> &xs, std::map<int, std::vector<PullItem>> &by);
	void pull_pieces_of(NodeRequest &c, std::vector<ValueName> names, bool lost_only);
	bool known_lost(const NodeRequest &c, const ValueName &t) const;
	void pieces_pull(NodeRequest &c, const ValueName &n, const ValueName &t, std::map<int, std::vector<PullItem>> &by);
	bool parity_coming(const NodeRequest &c, const ValueName &t, const IncomingValue &k) const;
	std::vector<int> piece_givers(const NodeRequest &c, const ValueName &n, const IncomingValue *k, int shown) const;
	void send_pulls(NodeRequest &c, const std::map<int, std::vector<PullItem>> &by, bool pieces);

	const NodeFacts &node;
	NodeCounts &counts;
	NodeLog &log;
	Transport &transport;
	Pushing &pushing;		// with_parity: what a node pushes with its parity
	BulkPulling &bulk;		// a checkpoint waited for: whom it is asked of, and a dead end of it
	const Downlink &down;		// this node's link down: whether it is quiet
};

}	// namespace protocol
