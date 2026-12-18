// The node's log (node_log.h).
#include "protocol/node/base/node_log.h"

#include <cstdio>

namespace protocol {

void NodeLog::vlogf(const char *fmt, va_list ap)
{
	char buf[512];
	int k = snprintf(buf, sizeof(buf), "node %d: ", id);
	vsnprintf(buf + k, sizeof(buf) - k, fmt, ap);
	net.log(buf);
}

void NodeLog::logf(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vlogf(fmt, ap);
	va_end(ap);
}

void NodeLog::transition(const char *action, uint32_t req, uint64_t attempt, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vtrace_transition(net, id, action, req, attempt, fmt, ap);
	va_end(ap);
}

}	// namespace protocol
