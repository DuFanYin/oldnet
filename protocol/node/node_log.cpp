// The node's log (node_log.h).
#include "protocol/node/node_log.h"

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

void NodeLog::tracef(const char *fmt, ...)
{
	if (!net.tracing())
		return;
	char buf[512];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	net.trace(buf);
}

}	// namespace protocol
