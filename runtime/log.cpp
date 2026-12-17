#include "runtime/log.h"

#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <mutex>

#include "base/clock.h"

using namespace base;

namespace runtime {

namespace {

std::mutex mu;
uint64_t t0 = device_ns();

} // namespace

void log_since(uint64_t t)
{
	std::lock_guard<std::mutex> g(mu);
	t0 = t;
}

void log_line(const std::string &line)
{
	std::lock_guard<std::mutex> g(mu);
	char head[32];
	const int n = snprintf(head, sizeof(head), "%10.3f ", (double)(int64_t)(device_ns() - t0) / 1e9);
	std::string s;
	s.reserve((size_t)n + line.size() + 1);
	s.append(head, (size_t)n);
	s += line;
	s += '\n';
	const char *p = s.data();
	size_t left = s.size();
	while (left) {
		const ssize_t w = write(2, p, left);
		if (w < 0 && errno == EINTR)
			continue;
		if (w <= 0)
			return;
		p += w;
		left -= (size_t)w;
	}
}

}	// namespace runtime
