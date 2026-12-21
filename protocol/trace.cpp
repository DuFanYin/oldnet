// The trace's lines (trace.h).
#include "protocol/trace.h"

namespace protocol {

std::string transition_head(int endpoint, const char *action, uint32_t req, uint64_t attempt)
{
	if (req)
		return std::format("action={} node={} req={} attempt={}", action, endpoint, req, attempt_count(attempt));
	return std::format("action={} node={}", action, endpoint);
}

void trace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt)
{
	if (net.tracing())
		net.trace(transition_head(endpoint, action, req, attempt));
}

std::string trace_name(const ValueName &n)
{
	static const char *kind[] = { "?", "token", "hidden", "partial", "request", "sum", "checkpoint", "kv_cache", "shard", "rows" };
	std::string s = std::format("{}:{}:{}", n.kind <= v_rows ? kind[n.kind] : "?", n.at, n.step);
	if (n.kind == v_partial || n.kind == v_sum) {
		std::format_to(std::back_inserter(s), ":{}", (int)n.allreduce);
		if (n.slice)
			std::format_to(std::back_inserter(s), ":{}", n.slice - 1);
	}
	return s;
}

}	// namespace protocol
