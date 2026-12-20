// When a value a request waits for is pulled (PullTiming, pull_timing.cpp; docs/protocol.md, "Pulling a missing
// value"): by the evidence of where it is, worked out each time and not kept (PullStage): what shows it made, what
// shows it missing, how long a value is waited for before it is asked about. A rule: it holds no KV cache, reads the
// request's things and the node's facts, and sends nothing; Pulling (pulling.h) asks and pulls by it.
#pragma once
#include <cstdint>

#include "protocol/msg.h"
#include "protocol/node/delivery/request_delivery.h"
#include "protocol/node/delivery/pushes.h"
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
//           the nodes that send it shows it missing (Pushes::missed): what is missing pulled from one node (a
//           checkpoint's or a KV cache's at this node's pace: BulkPacing::tick)
//   ROUND   as PIECES, pulled by piece from every node that can have it with none of it coming (PiecePull::round), no
//           node saying it has it, and known made or waited for: asked about too, as of everyone; the answers show
//           whether it is lost
enum class PullStage : uint8_t { way, push, ask, pieces, round };

// What pull timing uses of the node (the node holds one, and each PullTiming is made of it and a request)
struct PullTimingParts {
	const NodeContext &node;
	const Pushes &pushes;	// what should have come unasked and is missed: pulled at once
};

// The pulling of one request's values, as the evidence shows it (made where it is used, of the node's part and the
// request): it reads the request (NodeRequest), what of its values is coming (Receiving) and what came straight from
// the others (PeerArrivals), and asks pushing.
class PullTiming : private PullTimingParts {
public:
	PullTiming(const PullTimingParts &p, const RequestDelivery &d) : PullTimingParts(p), c(d.request), receiving(d.receiving), arrivals(d.arrivals)
	{
	}

	// What a step waits for is made (and by whom); each value waited for is, nothing of it coming; where it is in its
	// pulling; what is missing of it known missing
	bool made(const ValueName &n) const;
	bool all_made() const;
	PullStage stage_of(const ValueName &n) const;
	bool known_missing(const ValueName &t) const;
	// Something of a value waited for, or of the all-reduce one is of, came within missing_timeout_ms: what is behind it
	// on the link down may be the value of which nothing came yet
	bool still_incoming() const;
	// what is pulled for value n waited for: a value of an all-reduce whose sum whole is coming in pieces, or comes here
	// unasked in place of the partial sums (Pushes::sum_comes: a hot standby), that sum, which stands for it; a partial
	// sum whose all-reduce's sum is coming in pieces, the sum (a slice of one, that slice of the sum); in either case
	// until the sum has been pulled by piece from every node that can have it, none of it coming (PiecePull::round);
	// then the value itself. A node of the shard that makes a slice of the sum, given part of it by another node of its
	// shard that is then failed, so makes it of its own inputs: waiting for the slice, it would wait for what it makes,
	// and its "not yet" would hold the stage.
	ValueName pulled_as(const ValueName &n) const;

	// How long a value of which nothing came is waited for before it is asked about, unless known to be made: a
	// partial sum or a slice of a sum, Settings::missing_timeout_ms (the stage's nodes come to an all-reduce at about
	// the same time); a stage's input (ValueRoles::step_input: what the stage before hands on and its partial sums of
	// the handoff), a token, a checkpoint, Settings::ask_after_ms (the stage before computes a whole step meanwhile)
	static uint64_t wait_of(const ValueName &n, const Settings &set)
	{
		return ms_ns(ValueRoles::of_allreduce(n) && !ValueRoles::step_input(n) ? set.missing_timeout_ms : set.ask_after_ms);
	}

private:
	// what its makers make after value n is here (or coming), so they had it (ValueRoles::made_after: of a slice of
	// shard q's partial sum, the slice of the sum q's nodes make)
	bool made_after_here(const ValueName &n) const;
	enum class HasSaid : uint8_t { no, not_yet, yes };
	HasSaid has_said(const ValueName &n, const ValueName &t) const;

	const NodeRequest &c;
	const Receiving &receiving;
	const PeerArrivals &arrivals;
};

}	// namespace protocol
