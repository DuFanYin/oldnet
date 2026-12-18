// The trace's lines (NodeNetwork::trace): one for each transition of the protocol's state, named by the
// specification's action (spec/integrated/), or, for what the specification does not have, a verb and a noun of
// the code's. Whoever follows a run step by step reads them, and checks them against the specification: nothing
// is decided by them, and nothing is made for them unless the network traces.
#pragma once
#include <cstdarg>
#include <cstdint>
#include <string>

#include "protocol/io.h"
#include "protocol/msg.h"

namespace protocol {

// A transition's line: action=<action> node=<the endpoint that made it> req=<the request it is of>
// attempt=<the count of the attempt that endpoint follows (attempt_count)>, then the action's fields, key=value with spaces between (fmt). req 0:
// of no request (a node's own, as its view of another node): neither req nor attempt is written. Without fmt: an
// action of no fields.
void trace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt);
void trace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt, const char *fmt,
		      ...) __attribute__((format(printf, 6, 7)));
void vtrace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt, const char *fmt,
		       va_list ap);

// A value's name in the trace: kind:at:step, then :allreduce for a partial sum or a sum (the head's is 255), then
// :slice for a slice of one (from 0). The kinds: token, hidden, partial, sum, request, checkpoint, kv_cache.
std::string trace_name(const ValueName &n);

}	// namespace protocol
