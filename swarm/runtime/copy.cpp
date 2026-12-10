#include "swarm/runtime/copy.h"

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <thread>
#include <vector>

#include "model/util.h"
#include "swarm/net/net.h"

namespace {

constexpr uint32_t MAGIC = 0x50435753;	// "SWCP"
constexpr size_t CHUNK = 64 << 10;

// A bulk copy fills whatever buffers its connection has, and the kernel charges them to the node's
// memory (its cgroup's sock): the 8 MB every connection of the protocol gets (net.cpp, doubled by
// the kernel) came to 15.5 MiB on a source in step 4's E0, of a Duo's 200. 1 MB still holds far
// more than the link's bandwidth-delay product (100 Mbit x 1 ms is 12.5 KB; 1 Gbit x 8 ms, 1 MB).
constexpr int COPY_BUF = 1 << 20;

void small_buffers(int fd)
{
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &COPY_BUF, sizeof(COPY_BUF));
	setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &COPY_BUF, sizeof(COPY_BUF));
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

// n bytes, waiting no longer than ms for each piece; false on an error, the end, or a wait too long
bool read_all(int fd, void *p, size_t n, int ms)
{
	char *c = (char *)p;
	while (n) {
		pollfd q = { fd, POLLIN, 0 };
		if (poll(&q, 1, ms) != 1)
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

ShareServer::ShareServer(const std::string &ip_, int port_, double pace, std::function<bool(int)> h)
	: ip(ip_), port(port_), pace_mbs(pace), holds(std::move(h))
{
}

void ShareServer::start()
{
	const int lfd = listen_on(ip, port);
	std::thread([this, lfd] {
		for (;;) {
			const int fd = accept_one(lfd);
			if (fd >= 0) {
				small_buffers(fd);
				std::thread([this, fd] { serve(fd); }).detach();
			} else
				usleep(10000);
		}
	}).detach();
}

void ShareServer::serve(int fd)
{
	struct {
		uint32_t magic, seat;
		uint64_t bytes;
	} ask;
	if (!read_all(fd, &ask, sizeof(ask), 10000) || ask.magic != MAGIC) {
		close(fd);
		return;
	}
	const uint32_t yes = holds((int)ask.seat) ? 1 : 0;
	if (!write_all(fd, &yes, sizeof(yes)) || !yes) {
		close(fd);
		return;
	}
	std::vector<char> buf(CHUNK, 0);
	const uint64_t t0 = now_ns();
	uint64_t sent = 0;
	while (sent < ask.bytes) {
		const size_t n = (size_t)std::min<uint64_t>(CHUNK, ask.bytes - sent);
		if (!write_all(fd, buf.data(), n))
			break;
		sent += n;
		if (pace_mbs > 0) {	// no sooner than at pace_mbs
			const uint64_t due = t0 + (uint64_t)(sent / (pace_mbs * 1e6) * 1e9), now = now_ns();
			if (due > now)
				sleep_ns(due - now);
		}
	}
	shutdown(fd, SHUT_WR);
	char c;
	read_all(fd, &c, 1, 1000);	// the other side closes once it has them all
	close(fd);
}

bool copy_share(const std::string &ip, int port, int seat, uint64_t bytes, double stall_s,
		const std::function<bool()> &give_up)
{
	const int ms = (int)(stall_s * 1000);
	const int fd = connect_to(ip, port, 3000);	// a source whose process is gone refuses at once
	if (fd < 0)
		return false;
	small_buffers(fd);
	struct {
		uint32_t magic, seat;
		uint64_t bytes;
	} ask = { MAGIC, (uint32_t)seat, bytes };
	uint32_t yes = 0;
	bool ok = write_all(fd, &ask, sizeof(ask)) && read_all(fd, &yes, sizeof(yes), ms) && yes == 1;
	std::vector<char> buf(CHUNK);
	uint64_t got = 0, last = now_ns();
	while (ok && got < bytes) {
		if (give_up()) {
			ok = false;
			break;
		}
		pollfd q = { fd, POLLIN, 0 };
		const int r = poll(&q, 1, 200);	// give_up is asked at least this often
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
