#include "runtime/log.h"

#include <unistd.h>

#include <cerrno>
#include <mutex>
#include <utility>

#include "common/line.h"
#include "common/numbers.h"
#include "device/clock.h"

namespace runtime {

namespace {

std::mutex log_mutex;
uint64_t origin = device::device_ns();
std::string line_owner;

}  // namespace

void set_log_origin(uint64_t t)
{
	const std::lock_guard<std::mutex> lock(log_mutex);
	origin = t;
}

void set_log_owner(std::string owner)
{
	const std::lock_guard<std::mutex> lock(log_mutex);
	line_owner = std::move(owner);
}

void log_own(const std::string &line) { log_own_at_once({ line }); }

void log_own_at_once(const std::vector<std::string> &lines)
{
	const std::lock_guard<std::mutex> lock(log_mutex);
	const double seconds = common::ns_to_s(static_cast<int64_t>(device::device_ns() - origin));
	std::string text;
	for (const std::string &line : lines)
		text += common::line_at(seconds, line_owner + line) + '\n';
	for (size_t written = 0; written < text.size();) {
		const ssize_t size = write(STDERR_FILENO, text.data() + written, text.size() - written);
		if (size < 0 && errno == EINTR)
			continue;
		if (size <= 0)
			return;
		written += static_cast<size_t>(size);
	}
}

}  // namespace runtime
