#include "runtime/loop.h"

#include <signal.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/signalfd.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>

#include "base/clock.h"
#include "base/util.h"

using namespace base;
using namespace protocol;

namespace runtime {

namespace {

constexpr int MAX_EVENTS = 256;

// the epoll's data of the loop's own descriptors (gen 0) and of a socket (its gen, never 0)
uint64_t key(uint32_t gen, int fd) { return (uint64_t)gen << 32 | (uint32_t)fd; }

} // namespace

Loop::Loop()
{
	ep = epoll_create1(EPOLL_CLOEXEC);
	efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
	if (ep < 0 || efd < 0)
		die("the loop: %s", strerror(errno));
	epoll_event e{};
	e.events = EPOLLIN | EPOLLET;
	e.data.u64 = key(0, efd);
	if (epoll_ctl(ep, EPOLL_CTL_ADD, efd, &e) != 0)
		die("the loop: %s", strerror(errno));
}

Loop::~Loop()
{
	for (int fd : { sfd, efd, ep })
		if (fd >= 0)
			close(fd);
}

void Loop::post(std::function<void()> f)
{
	{
		std::lock_guard<std::mutex> g(mu);
		posted.push_back(std::move(f));
		any_posted.store(true, std::memory_order_release);
	}
	const uint64_t one = 1;
	(void)!write(efd, &one, sizeof(one));
}

void Loop::on_signal(std::function<void(int)> f)
{
	sigset_t blocked;
	pthread_sigmask(SIG_BLOCK, nullptr, &blocked);
	sfd = signalfd(-1, &blocked, SFD_NONBLOCK | SFD_CLOEXEC);
	if (sfd < 0)
		die("the loop: signalfd: %s", strerror(errno));
	epoll_event e{};
	e.events = EPOLLIN | EPOLLET;
	e.data.u64 = key(0, sfd);
	if (epoll_ctl(ep, EPOLL_CTL_ADD, sfd, &e) != 0)
		die("the loop: %s", strerror(errno));
	signal_f = std::move(f);
}

void Loop::add(int fd)
{
	LoopFd &f = fds[fd];
	f.gen = ++gens ? gens : ++gens;
	epoll_event e{};
	e.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP | EPOLLET;
	e.data.u64 = key(f.gen, fd);
	if (epoll_ctl(ep, EPOLL_CTL_ADD, fd, &e) != 0)
		die("the loop: adding socket %d: %s", fd, strerror(errno));
}

void Loop::remove(int fd)
{
	auto it = fds.find(fd);
	if (it == fds.end())
		return;
	epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
	const LoopFd f = std::move(it->second);
	fds.erase(it);
	if (f.rd)
		wake(f.rd, false);
	if (f.wr)
		wake(f.wr, false);
}

LoopAwait Loop::wait(const LoopWatch &w)
{
	auto added = [&](int fd) -> LoopFd & {
		auto it = fds.find(fd);
		if (it == fds.end())
			die("the loop: a wait for socket %d, not added", fd);
		return it->second;
	};
	// A socket's reader waits for it again and again: its last wait, which nothing but what this wait is for holds any
	// more (it was woken, and its coroutine resumed), is this one, not one made anew
	std::shared_ptr<LoopWait> wt;
	LoopFd *rd = w.readable >= 0 ? &added(w.readable) : nullptr;
	LoopFd *too = w.readable_too >= 0 ? &added(w.readable_too) : nullptr;
	if (rd && rd->rd &&
	    rd->rd.use_count() == 1 + (too && too->rd == rd->rd) + (w.event && w.event->w == rd->rd)) {
		wt = rd->rd;
		*wt = LoopWait{};
	} else {
		wt = std::make_shared<LoopWait>();
	}
	if (rd)
		rd->rd = wt;
	if (too)
		too->rd = wt;
	if (w.writable >= 0)
		added(w.writable).wr = wt;
	if (w.event)
		w.event->w = wt;
	if (w.until)
		timers.push({ w.until, seq++, wt });
	if (w.yield)
		ready_now(wt);
	return LoopAwait{ wt };
}

void Loop::notify(LoopEvent &e)
{
	if (e.w)
		wake(e.w, false);
}

void Loop::wake(const std::shared_ptr<LoopWait> &w, bool timed_out)
{
	if (!w->h || w->woken)	// not waiting (any more), or woken already
		return;
	w->timed_out = timed_out;
	ready_now(w);
}

void Loop::ready_now(const std::shared_ptr<LoopWait> &w)
{
	w->woken = true;
	ready.push_back(w);
}

// waits for events until `until` (0: does not wait), and handles what came
void Loop::pass(uint64_t until)
{
	epoll_event evs[MAX_EVENTS];
	uint64_t now = now_ns();
	timespec ts{ 0, 0 };
	if (until > now) {
		const uint64_t h = base::host_span(until - now);	// the device's time, as the kernel waits it
		ts = { (time_t)(h / 1000000000ULL), (long)(h % 1000000000ULL) };
	}
	int n = epoll_pwait2(ep, evs, MAX_EVENTS, &ts, nullptr);
	if (n < 0) {
		if (errno != EINTR)
			die("the loop: epoll: %s", strerror(errno));
		n = 0;
	}
	std::vector<int> sigs;
	for (int i = 0; i < n; i++) {
		const uint32_t gen = (uint32_t)(evs[i].data.u64 >> 32);
		const int fd = (int)(uint32_t)evs[i].data.u64;
		const uint32_t ev = evs[i].events;
		if (!gen) {
			if (fd == efd) {
				uint64_t c;
				(void)!read(efd, &c, sizeof(c));
			} else if (fd == sfd) {
				signalfd_siginfo si;
				while (read(sfd, &si, sizeof(si)) == (ssize_t)sizeof(si))
					sigs.push_back((int)si.ssi_signo);
			}
			continue;
		}
		auto it = fds.find(fd);
		if (it == fds.end() || it->second.gen != gen)	// closed since
			continue;
		const LoopFd &f = it->second;
		if (f.rd && (ev & (EPOLLIN | EPOLLRDHUP | EPOLLHUP | EPOLLERR)))
			wake(f.rd, false);
		if (f.wr && (ev & (EPOLLOUT | EPOLLHUP | EPOLLERR)))
			wake(f.wr, false);
	}
	// The time once, then once after each handler: how long each held the thread (held) is the time between
	now = now_ns();
	for (; !timers.empty() && timers.top().t <= now; timers.pop())
		wake(timers.top().w, true);
	uint64_t t = now;
	auto handled = [&] {
		const uint64_t e = now_ns();
		held(e - t, false);
		t = e;
	};
	while (!calls.empty() && calls.begin()->first <= now) {
		std::function<void()> f = std::move(calls.begin()->second);
		calls.erase(calls.begin());
		f();
		handled();
	}
	if (any_posted.load(std::memory_order_acquire)) {
		{
			std::lock_guard<std::mutex> g(mu);
			running.swap(posted);
			any_posted.store(false, std::memory_order_relaxed);
		}
		for (auto &f : running) {
			f();
			handled();
		}
		running.clear();
	}
	for (int s : sigs)
		if (signal_f)
			signal_f(s);
	resuming.swap(ready);
	for (auto &w : resuming) {
		if (!w->h) {	// gone meanwhile
			w.reset();
			continue;
		}
		const std::coroutine_handle<> h = w->h;
		w->h = nullptr;
		w.reset();	// held now by what it waited on alone: the coroutine's next wait on it may reuse it
		h.resume();
		handled();
	}
	resuming.clear();
}

void Loop::run(uint64_t every, const std::function<void()> &tick)
{
	stopped = false;
	uint64_t next = now_ns() + every;
	while (!stopped) {
		uint64_t until = next;
		if (!timers.empty())
			until = std::min(until, timers.top().t);
		if (!calls.empty())
			until = std::min(until, calls.begin()->first);
		if (!ready.empty() || any_posted.load(std::memory_order_acquire))
			until = 0;
		pass(until);
		if (const uint64_t t = now_ns(); !stopped && t >= next) {
			tick();
			const uint64_t e = now_ns();
			held(e - t, true);
			next = e + every;
		}
	}
}

void Loop::log_slow(const std::string &who, std::function<void(const std::string &)> log)
{
	slow_ns = SLOW_NS;
	on_slow = [who, log = std::move(log)](uint64_t ns, bool tick) {
		char buf[96];
		snprintf(buf, sizeof(buf), "the loop's thread held %.3f s by one %s", ns / 1e9, tick ? "tick" : "event");
		log(who + buf);
	};
}

// ---------------------------------------------------------------- tasks

void LoopTasks::spawn(LoopTask t)
{
	t.h.promise().owner = this;
	live.insert(t.h.address());
	auto w = std::make_shared<LoopWait>();
	w->h = t.h;
	t.h.promise().start = w;
	loop.ready_now(w);
}

void LoopTasks::clear()
{
	const std::vector<void *> all(live.begin(), live.end());
	live.clear();
	for (void *a : all)
		std::coroutine_handle<LoopTask::promise_type>::from_address(a).destroy();
}

}	// namespace runtime
