#include "runtime/log.h"

#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <format>
#include <mutex>

#include "device/clock.h"

using namespace device;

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

namespace {
std::string owner;	// set once, before any thread but the main one
}

void log_owner(std::string whose)
{
	owner = std::move(whose);
}

void log_own(const std::string &line)
{
	log_line(owner + line);
}

void log_line(const std::string &line)
{
	std::lock_guard<std::mutex> g(mu);
	std::string s = std::format("{:10.3f} ", (double)(int64_t)(device_ns() - t0) / 1e9);
	s.reserve(s.size() + line.size() + 1);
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
