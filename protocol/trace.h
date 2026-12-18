// The trace's lines (NodeNetwork::trace): one for each transition of the protocol's state, named by the
// specification's action (spec/integrated/), or, for what the specification does not have, a verb and a noun of
// the code's. Whoever follows a run step by step reads them, and checks them against the specification: nothing
// is decided by them, and nothing is made for them unless the network traces.
#pragma once
#include <cstdint>
#include <format>
#include <iterator>
#include <string>

#include "protocol/io.h"
#include "protocol/msg.h"

namespace protocol {

// A transition's line: action=<action> node=<the endpoint that made it> req=<the request it is of>
// attempt=<the count of the attempt that endpoint follows (attempt_count)>, then the action's fields, key=value with
// spaces between (fields). req 0: of no request (a node's own, as its view of another node): neither req nor attempt
// is written. Without fields: an action of no fields.
std::string transition_head(int endpoint, const char *action, uint32_t req, uint64_t attempt);
void trace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt);
template <class... Args>
void trace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt,
		      std::format_string<Args...> fields, Args &&...args)
{
	if (!net.tracing())
		return;
	std::string line = transition_head(endpoint, action, req, attempt) + " ";
	std::format_to(std::back_inserter(line), fields, std::forward<Args>(args)...);
	net.trace(line);
}

// A value's name in the trace: kind:at:step, then :allreduce for a partial sum or a sum (the head's is 255), then
// :slice for a slice of one (from 0). The kinds: token, hidden, partial, sum, request, checkpoint, kv_cache.
std::string trace_name(const ValueName &n);

}	// namespace protocol
