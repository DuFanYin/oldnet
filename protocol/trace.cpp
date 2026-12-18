// The trace's lines (trace.h).
#include "protocol/trace.h"

#include <algorithm>
#include <cstdio>

namespace protocol {

void vtrace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt, const char *fmt,
		       va_list ap)
{
	if (!net.tracing())
		return;
	char head[160];
	if (req)
		snprintf(head, sizeof(head), "action=%s node=%d req=%u attempt=%llu", action, endpoint, req,
			 (unsigned long long)attempt_count(attempt));
	else
		snprintf(head, sizeof(head), "action=%s node=%d", action, endpoint);
	std::string line = head;
	if (fmt) {
		va_list again;
		va_copy(again, ap);
		const int k = vsnprintf(nullptr, 0, fmt, again);
		va_end(again);
		std::string fields((size_t)std::max(k, 0) + 1, '\0');
		vsnprintf(fields.data(), fields.size(), fmt, ap);
		fields.pop_back();
		line += " " + fields;
	}
	net.trace(line);
}

void trace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vtrace_transition(net, endpoint, action, req, attempt, fmt, ap);
	va_end(ap);
}

void trace_transition(NodeNetwork &net, int endpoint, const char *action, uint32_t req, uint64_t attempt)
{
	va_list none{};
	vtrace_transition(net, endpoint, action, req, attempt, nullptr, none);
}

std::string trace_name(const ValueName &n)
{
	static const char *kind[] = { "?", "token", "hidden", "partial", "request", "sum", "checkpoint", "kv_cache" };
	char buf[96];
	int k = snprintf(buf, sizeof(buf), "%s:%d:%d", n.kind <= V_STATE ? kind[n.kind] : "?", n.at, n.step);
	if (n.kind == V_PARTIAL || n.kind == V_SUM) {
		k += snprintf(buf + k, sizeof(buf) - k, ":%d", (int)n.allreduce);
		if (n.slice)
			snprintf(buf + k, sizeof(buf) - k, ":%d", n.slice - 1);
	}
	return buf;
}

}	// namespace protocol
