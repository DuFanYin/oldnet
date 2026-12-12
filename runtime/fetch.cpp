#include "runtime/fetch.h"

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <deque>
#include <thread>
#include <vector>

#include "base/clock.h"
#include "runtime/net.h"

namespace {

constexpr uint32_t MAGIC = 0x48534e4f;	// "ONSH"
constexpr int GIVE_UP_MS = 200;		// a fetch asks give_up() at least this often
// the answer to a fetch its source cannot serve yet (SERVE_MAX others under way), told every WAIT_MS until it
// can: the fetch, which gives up when nothing has come from its source for stall_s, waits for its turn
constexpr uint32_t WAIT = 2;
constexpr uint64_t WAIT_MS = 1000;

struct Ask {
	uint32_t magic, shard;
	uint64_t bytes;
};

// A fetch fills whatever buffers its connection has, and the kernel charges them to the node's memory (its
// cgroup's sock): FETCH_BUF
void small_buffers(int fd)
{
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &FETCH_BUF, sizeof(FETCH_BUF));
	setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &FETCH_BUF, sizeof(FETCH_BUF));
}

bool write_all(int fd, const void *p, size_t n)
{
	const char *c = (const char *)p;
	while (n) {
		const ssize_t w = send(fd, c, n, MSG_NOSIGNAL);
		if (w < 0 && errno == EINTR)
			continue;
		if (w <= 0)
			return false;
		c += w;
		n -= (size_t)w;
	}
	return true;
}

// n bytes, waiting no longer than ms for each piece; false on an error, the end, a wait too long,
// or give_up() (asked every GIVE_UP_MS while waiting)
bool read_all(int fd, void *p, size_t n, int ms, const std::function<bool()> &give_up = [] { return false; })
{
	char *c = (char *)p;
	while (n) {
		pollfd q = { fd, POLLIN, 0 };
		int waited = 0, r0;
		while ((r0 = poll(&q, 1, std::min(GIVE_UP_MS, ms - waited))) == 0 || (r0 < 0 && errno == EINTR)) {
			waited += r0 == 0 ? std::min(GIVE_UP_MS, ms - waited) : 0;
			if (waited >= ms || give_up())
				return false;
		}
		if (r0 < 0)
			return false;
		const ssize_t r = recv(fd, c, n, 0);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			return false;
		c += r;
		n -= (size_t)r;
	}
	return true;
}

} // namespace

ShardServer::ShardServer(const std::string &ip_, int port_, double pace, std::function<bool(int)> h)
	: ip(ip_), port(port_), pace_mbs(pace), holds(std::move(h))
{
}

void ShardServer::start()
{
	lfd = listen_on(ip, port);
	acceptor = std::thread([this] {
		std::deque<int> waiting;	// fetches taken, not served yet, in the order they came
		uint64_t told = 0;
		for (;;) {
			pollfd q = { lfd, POLLIN, 0 };
			const bool ready = poll(&q, 1, GIVE_UP_MS) == 1;	// the destructor's shutdown too
			if (stopping) {
				for (const int fd : waiting)
					close(fd);
				return;
			}
			if (ready) {
				const int fd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
				if (fd >= 0) {
					tune(fd);
					small_buffers(fd);
					waiting.push_back(fd);
				}
			}
			std::lock_guard<std::mutex> g(mu);
			for (auto it = serving.begin(); it != serving.end();)	// those over, joined
				if (it->done) {
					it->t.join();
					it = serving.erase(it);
				} else
					++it;
			for (; !waiting.empty() && serving.size() < (size_t)SERVE_MAX; waiting.pop_front()) {
				Serving &s = serving.emplace_back();
				s.fd = waiting.front();
				s.t = std::thread([this, &s] {
					serve(s.fd);
					std::lock_guard<std::mutex> l(mu);
					close(s.fd);
					s.done = true;
				});
			}
			if (!waiting.empty() && now_ns() - told >= WAIT_MS * 1000000) {
				told = now_ns();
				for (auto it = waiting.begin(); it != waiting.end();)
					if (send(*it, &WAIT, sizeof(WAIT), MSG_NOSIGNAL | MSG_DONTWAIT) == sizeof(WAIT))
						++it;
					else {	// gone, or not reading: given up
						close(*it);
						it = waiting.erase(it);
					}
			}
		}
	});
}

ShardServer::~ShardServer()
{
	if (lfd < 0)
		return;
	stopping = true;
	shutdown(lfd, SHUT_RDWR);	// the acceptor's wait ends
	acceptor.join();
	close(lfd);
	{
		std::lock_guard<std::mutex> g(mu);
		for (Serving &s : serving)
			if (!s.done)
				shutdown(s.fd, SHUT_RDWR);	// its reads and writes end
	}
	for (Serving &s : serving)
		s.t.join();
}

uint64_t ShardServer::reserve(uint64_t bytes)
{
	if (pace_mbs <= 0)
		return 0;
	std::lock_guard<std::mutex> g(mu);
	paced = std::max(paced, now_ns()) + (uint64_t)(bytes / (pace_mbs * 1e6) * 1e9);
	return paced;
}

// one fetch; its socket closed by the caller
void ShardServer::serve(int fd)
{
	Ask ask;
	if (!read_all(fd, &ask, sizeof(ask), 10000) || ask.magic != MAGIC)
		return;
	const uint32_t yes = holds((int)ask.shard) ? 1 : 0;
	if (!write_all(fd, &yes, sizeof(yes)) || !yes)
		return;
	std::vector<char> buf(FETCH_CHUNK, 0);
	uint64_t sent = 0;
	while (sent < ask.bytes && !stopping) {
		const size_t n = (size_t)std::min<uint64_t>(FETCH_CHUNK, ask.bytes - sent);
		const uint64_t due = reserve(n);
		if (!write_all(fd, buf.data(), n))
			break;
		sent += n;
		if (const uint64_t now = now_ns(); due > now)
			sleep_ns(due - now);
	}
	shutdown(fd, SHUT_WR);
	char c;
	read_all(fd, &c, 1, 1000);	// the other side closes once it has them all
}

bool fetch_shard(const std::string &ip, int port, int shard, uint64_t bytes, double stall_s,
		const std::function<bool()> &give_up)
{
	const int ms = (int)(stall_s * 1000);
	// a source whose process is gone refuses (asked again until 3 s are over); one whose machine is gone does not
	// answer for 3 s; give_up is asked meanwhile
	const int fd = connect_to(ip, port, 3000, give_up);
	if (fd < 0)
		return false;
	small_buffers(fd);
	const Ask ask = { MAGIC, (uint32_t)shard, bytes };
	uint32_t yes = 0;
	bool ok = write_all(fd, &ask, sizeof(ask));
	while (ok && (ok = read_all(fd, &yes, sizeof(yes), ms, give_up)) && yes == WAIT)
		;	// its turn has not come
	ok = ok && yes == 1;
	std::vector<char> buf(FETCH_CHUNK);
	uint64_t got = 0, last = now_ns();
	while (ok && got < bytes) {
		if (give_up()) {
			ok = false;
			break;
		}
		pollfd q = { fd, POLLIN, 0 };
		const int r = poll(&q, 1, GIVE_UP_MS);
		if (r < 0 && errno == EINTR)
			continue;
		if (r == 0) {
			ok = now_ns() - last < (uint64_t)(stall_s * 1e9);
			continue;
		}
		const ssize_t n = recv(fd, buf.data(), (size_t)std::min<uint64_t>(buf.size(), bytes - got), 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			ok = false;
			break;
		}
		got += (uint64_t)n;
		last = now_ns();
	}
	close(fd);
	return ok && got == bytes;
}
