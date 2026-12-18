// When a value a request waits for is pulled (PullTiming, pull_timing.cpp; docs/protocol.md, "Pulling a missing
// value"): by the evidence of where it is, worked out each time and not kept (PullStage): what shows it made, what
// shows it missing, how long a value is waited for before it is asked about. A rule: it holds no KV cache, reads the
// request's things and the node's facts, and sends nothing; Pulling (pulling.h) asks and pulls by it.
#pragma once
#include <cstdint>

#include "protocol/msg.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/node/delivery/pushing.h"
#include "protocol/settings.h"
#include "protocol/value_roles.h"

namespace protocol {

// Where a value waited for, or coming in pieces, is in its pulling, by what this node knows of it (PullTiming::stage_of).
// The two rounds take theirs: Pulling::ask asks about ASK and ROUND, Pulling::pull_pieces pulls the pieces of PIECES
// and ROUND.
//   WAY     a node said it is in flight here, until when (MissingValue::in_flight_until): waited for
//   PUSH    nothing of it came, no node said it has it, nothing shows it missing, and it is neither known made nor
//           waited for its time (PullTiming::wait_of): its push waited for
//   ASK     as PUSH, but known made or waited for: asked about
//   PIECES  pieces of it came (as pulled: PullTiming::pulled_as), or a node said it has it, or what came after it from
//           the nodes that send it shows it missing (PullTiming::sender_passed): what is missing pulled from one node (a
//           checkpoint's or a KV cache's at this node's pace: BulkPulling::tick)
//   ROUND   as PIECES, pulled by piece from every node that can have it with none of it coming (PiecePull::round), no
//           node saying it has it, and known made or waited for: asked about too, as of everyone; the answers show
//           whether it is lost
enum class PullStage : uint8_t { way, push, ask, pieces, round };

class PullTiming {
public:
	PullTiming(const NodeContext &node, const Pushing &pushing) : node(node), pushing(pushing) {}

	// What a step waits for is made (and by whom); each value waited for is, nothing of it coming; the node that sends
	// it here and has passed it (missing by what came after it); where it is in its pulling; what is missing of it known
	// missing; its parity still to come
	bool made(const NodeRequest &c, const ValueName &n) const;
	bool all_made(const NodeRequest &c) const;
	int sender_passed(const NodeRequest &c, const ValueName &t) const;
	PullStage stage_of(const NodeRequest &c, const ValueName &n) const;
	bool known_missing(const NodeRequest &c, const ValueName &t) const;
	bool parity_incoming(const NodeRequest &c, const ValueName &t, const IncomingValue &k) const;
	// Something of a value waited for, or of the all-reduce one is of, came within missing_timeout_ms: what is behind it on
	// the link down may be the value of which nothing came yet
	bool still_incoming(const NodeRequest &c) const;
	// How long a value of which nothing came is waited for before it is asked about, unless known to be made: a
	// partial sum, Settings::missing_timeout_ms (the stage's nodes come to an all-reduce at about the same time); a
	// stage's input, a token, a checkpoint, Settings::ask_after_ms (the stage before computes a whole step meanwhile)
	static uint64_t wait_of(const ValueName &n, const Settings &set)
	{
		return ms_ns(ValueRoles::of_allreduce(n) ? set.missing_timeout_ms : set.ask_after_ms);
	}
	// what is pulled for value n waited for: a partial sum whose all-reduce's sum is coming in pieces, the sum (a slice
	// of one, that slice of the sum), which stands for it, until the sum has been pulled by piece from every node that
	// can have it, none of it coming (PiecePull::round); then the partial sum itself. A node of the shard that makes a
	// slice of the sum, given part of it by another node of its shard that is then failed, so makes it of its own
	// inputs: waiting for the slice, it would wait for what it makes, and its "not yet" would hold the stage.
	static ValueName pulled_as(const ValueName &n, const ValueStore &values, const ValueRoles &r);

private:
	// the evidence that a value is made (made)
	bool counts_for(const NodeRequest &c, const ValueName &n, bool by_pushers, int x) const;
	bool asked_by_producer(const NodeRequest &c, const ValueName &n, bool by_pushers) const;
	bool allreduce_told(const NodeRequest &c, const ValueName &n) const;
	bool passed_by_producer(const NodeRequest &c, const ValueName &n, bool by_pushers) const;
	bool made_after_here(const NodeRequest &c, const ValueName &n) const;
	bool input_told_of(const NodeRequest &c, const ValueName &n) const;
	bool done_by_records(const NodeRequest &c, const ValueName &n, bool by_pushers) const;

	const NodeContext &node;
	const Pushing &pushing;		// with_parity: what a node pushes with its parity
};

}	// namespace protocol
