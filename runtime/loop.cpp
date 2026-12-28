#include "runtime/loop.h"

#include <signal.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/signalfd.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <ctime>
#include <format>
#include <system_error>
#include <utility>

#include "device/clock.h"
#include "runtime/log.h"

using namespace device;

namespace runtime {

namespace {

constexpr int max_events = 256;

[[noreturn]] void throw_errno(const char *what)
{
	throw std::system_error(errno, std::generic_category(), std::format("the loop: {}", what));
}

void log_if_slow(uint64_t held_ns, const char *what)
{
	if (held_ns >= Loop::slow_event_ns)
		log_own(std::format("the loop's thread held {:.3f} s by one {}", held_ns / 1e9, what));
}

}  // namespace

Loop::Loop()
	: epoll_(epoll_create1(EPOLL_CLOEXEC)),
	  wakeup_fd_(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC))
{
	if (epoll_ < 0 || wakeup_fd_ < 0)
		throw_errno("making it");
	add_to_epoll(wakeup_fd_);
}

Loop::~Loop()
{
	for (const int file : { signal_fd_, wakeup_fd_, epoll_ })
		if (file >= 0)
			close(file);
}

void Loop::add_to_epoll(int file)
{
	epoll_event event{};
	event.events = EPOLLIN | EPOLLET;
	event.data.fd = file;
	if (epoll_ctl(epoll_, EPOLL_CTL_ADD, file, &event) != 0)
		throw_errno("adding to its epoll");
}

void Loop::post(std::move_only_function<void()> function)
{
	{
		const std::lock_guard<std::mutex> lock(posted_mutex_);
		posted_.push_back(std::move(function));
		has_posted_.store(true, std::memory_order_release);
	}
	const uint64_t one = 1;
	(void)!write(wakeup_fd_, &one, sizeof(one));
}

void Loop::on_signal(std::function<void(int)> callback)
{
	sigset_t blocked;
	pthread_sigmask(SIG_BLOCK, nullptr, &blocked);
	signal_fd_ = signalfd(-1, &blocked, SFD_NONBLOCK | SFD_CLOEXEC);
	if (signal_fd_ < 0)
		throw_errno("signalfd");
	add_to_epoll(signal_fd_);
	on_signal_ = std::move(callback);
}

void Loop::watch(int socket, std::function<void()> on_readable)
{
	add_to_epoll(socket);
	sockets_[socket] = Watched{ .on_readable = std::move(on_readable) };
}

void Loop::read_again(int socket, uint64_t t) { sockets_.at(socket).read_at = t; }

void Loop::unwatch(int socket)
{
	if (sockets_.erase(socket) > 0)
		epoll_ctl(epoll_, EPOLL_CTL_DEL, socket, nullptr);
}

void Loop::run(uint64_t tick_interval, const std::function<void()> &tick)
{
	is_stopped_ = false;
	uint64_t next_tick = device_ns() + tick_interval;
	while (!is_stopped_) {
		run_pass(std::min(next_tick, next_due_at()));
		if (const uint64_t began = device_ns(); !is_stopped_ && began >= next_tick) {
			tick();
			const uint64_t ended = device_ns();
			log_if_slow(ended - began, "tick");
			next_tick = ended + tick_interval;
		}
	}
}

// When there is something to do although nothing comes: 0 if there is now.
uint64_t Loop::next_due_at() const
{
	if (has_posted_.load(std::memory_order_acquire))
		return 0;
	uint64_t due_at = calls_.empty() ? never : calls_.begin()->first;
	for (const auto &[socket, watched] : sockets_)
		due_at = std::min(due_at, watched.read_at);
	return due_at;
}

// Waits until something comes, or until a time that may have gone by. Returns the signals that came.
std::vector<int> Loop::wait_for_events(uint64_t until)
{
	const uint64_t now = device_ns();
	const uint64_t wait_ns =
		until > now ? host_duration(until - now) : 0;  // the device's time, as the kernel waits it
	const timespec timeout{ (time_t)(wait_ns / 1000000000), (long)(wait_ns % 1000000000) };
	epoll_event events[max_events];
	const int count = epoll_pwait2(epoll_, events, max_events, &timeout, nullptr);
	if (count < 0 && errno != EINTR)
		throw_errno("epoll");
	std::vector<int> signals;
	for (int i = 0; i < count; i++) {
		const int file = events[i].data.fd;
		if (file == wakeup_fd_) {
			uint64_t posts;
			(void)!read(wakeup_fd_, &posts, sizeof(posts));
		} else if (file == signal_fd_) {
			signalfd_siginfo info;
			while (read(signal_fd_, &info, sizeof(info)) == (ssize_t)sizeof(info))
				signals.push_back((int)info.ssi_signo);
		} else if (Watched &watched = sockets_.at(file); watched.read_at == never)
			watched.read_at = 0;  // (one that is to read again later reads this then too)
	}
	return signals;
}

void Loop::run_pass(uint64_t until)
{
	const std::vector<int> signals = wait_for_events(until);
	const uint64_t now = device_ns();
	// The clock is read once after each event, and not before it too.
	uint64_t last_ended = now;
	const auto on_event_ended = [&] {
		const uint64_t ended = device_ns();
		log_if_slow(ended - last_ended, "event");
		last_ended = ended;
	};

	while (!calls_.empty() && calls_.begin()->first <= now) {
		const std::function<void()> callback = std::move(calls_.begin()->second);
		calls_.erase(calls_.begin());
		callback();
		on_event_ended();
	}

	if (has_posted_.load(std::memory_order_acquire)) {
		{
			const std::lock_guard<std::mutex> lock(posted_mutex_);
			running_.swap(posted_);
			has_posted_.store(false, std::memory_order_relaxed);
		}
		for (auto &function : running_) {
			function();
			on_event_ended();
		}
		running_.clear();
	}

	for (const int signal : signals)
		on_signal_(signal);

	for (auto &[socket, watched] : sockets_)
		if (watched.read_at <= now) {
			watched.read_at = never;
			watched.on_readable();
			on_event_ended();
		}
}

}  // namespace runtime
