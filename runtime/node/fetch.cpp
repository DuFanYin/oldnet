#include "runtime/node/fetch.h"

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <deque>
#include <thread>
#include <vector>

#include "device/clock.h"
#include "runtime/net.h"

using namespace device;
using namespace protocol;

namespace runtime {

namespace {

constexpr uint32_t fetch_magic = 0x48534e4f;	// "ONSH"
// the answer to a fetch its source cannot serve yet (serve_max others under way), told every wait_ms until it
// can: the fetch, which gives up when nothing has come from its source for stall_s, waits for its turn
constexpr uint32_t answer_wait = 2;
constexpr uint64_t wait_ms = 1000;

struct ShardFetch {
	uint32_t magic, shard;
	uint64_t bytes;
};

// A fetch fills whatever buffers its connection has, and the kernel charges them to the node's memory (its
// cgroup's sock): socket_buf (fetch_buf)
void small_buffers(int fd, int socket_buf)
{
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &socket_buf, sizeof(socket_buf));
	setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &socket_buf, sizeof(socket_buf));
}

} // namespace

int fetch_buf(const protocol::Link &link, const protocol::Settings &set)
{
	return (int)std::max<double>((double)fetch_chunk, link.up_mbit * 1e6 / 8 * 2 * set.trip_ms / 1e3);
}

ShardServer::ShardServer(const std::string &ip_, int port_, int socket_buf_, SharedDevice &shared_, double link, std::function<bool(int)> h)
	: ip(ip_), port(port_), socket_buf(socket_buf_), shared(shared_), link_mbs(link), holds(std::move(h))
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
			const bool ready = poll(&q, 1, host_ms(give_up_ms)) == 1;	// the destructor's shutdown too
			if (stopping) {
				for (const int fd : waiting)
					close(fd);
				return;
			}
			if (ready) {
				const int fd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
				if (fd >= 0) {
					tune(fd);
					small_buffers(fd, socket_buf);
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
			for (; !waiting.empty() && serving.size() < (size_t)serve_max; waiting.pop_front()) {
				Serving &s = serving.emplace_back();
				s.fd = waiting.front();
				s.t = std::thread([this, &s] {
					serve(s.fd);
					std::lock_guard<std::mutex> l(mu);
					close(s.fd);
					s.done = true;
				});
			}
			if (!waiting.empty() && device_ns() - told >= wait_ms * 1000000) {
				told = device_ns();
				for (auto it = waiting.begin(); it != waiting.end();)
					if (send(*it, &answer_wait, sizeof(answer_wait), MSG_NOSIGNAL | MSG_DONTWAIT) == sizeof(answer_wait))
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
	if (link_mbs <= 0)
		return 0;
	std::lock_guard<std::mutex> g(mu);
	paced = std::max(paced, device_ns()) + (uint64_t)((double)bytes / (link_mbs * 1e6) * 1e9);
	return paced;
}

// one fetch; its socket closed by the caller
void ShardServer::serve(int fd)
{
	ShardFetch ask;
	if (!recv_all(fd, &ask, sizeof(ask), 10000) || ask.magic != fetch_magic)
		return;
	const uint32_t yes = holds((int)ask.shard) ? 1 : 0;
	if (!send_all(fd, &yes, sizeof(yes)) || !yes)
		return;
	std::vector<char> buf(fetch_chunk, 0);
	auto chunk = [&](uint64_t at) { return std::min<uint64_t>(fetch_chunk, ask.bytes - at); };
	// each chunk read from the storage before it goes, the next read meanwhile; the first read waits the latency
	uint64_t sent = 0, read = shared.storage_reserve(device_ns(), shared.storage.ns(1, chunk(0)));
	while (sent < ask.bytes && !stopping) {
		const size_t n = (size_t)chunk(sent);
		SharedDevice::sleep_until(read);
		if (sent + n < ask.bytes)
			read = shared.storage_reserve(device_ns(), shared.storage.ns(0, chunk(sent + n)));
		const uint64_t due = reserve(n);
		if (!send_all(fd, buf.data(), n))
			break;
		sent += n;
		if (const uint64_t now = device_ns(); due > now)
			sleep_ns(due - now);
	}
	shutdown(fd, SHUT_WR);
	char c;
	recv_all(fd, &c, 1, 1000);	// the other side closes once it has them all
}

bool fetch_shard(const std::string &ip, int port, int socket_buf, int shard, uint64_t bytes, double stall_s, SharedDevice &shared,
		const std::function<bool()> &give_up)
{
	const int ms = (int)(stall_s * 1000);
	// a source whose process is gone refuses (asked again until 3 s are over); one whose machine is gone does not
	// answer for 3 s; give_up is asked meanwhile
	const int fd = connect_to(ip, port, 3000, give_up);
	if (fd < 0)
		return false;
	small_buffers(fd, socket_buf);
	const ShardFetch ask = { fetch_magic, (uint32_t)shard, bytes };
	uint32_t yes = 0;
	bool ok = send_all(fd, &ask, sizeof(ask));
	while (ok && (ok = recv_all(fd, &yes, sizeof(yes), ms, give_up)) && yes == answer_wait)
		;	// its turn has not come
	ok = ok && yes == 1;
	std::vector<char> buf(fetch_chunk);
	// what came, written to the storage a chunk at a time in its turn, each after the one before; the first with the
	// latency
	uint64_t got = 0, last = device_ns(), unwritten = 0, written = 0;
	auto write = [&] {
		written = shared.storage_reserve(std::max(device_ns(), written), shared.storage.ns(got == unwritten ? 1 : 0, unwritten));
		unwritten = 0;
	};
	while (ok && got < bytes) {
		if (give_up()) {
			ok = false;
			break;
		}
		pollfd q = { fd, POLLIN, 0 };
		const int r = poll(&q, 1, host_ms(give_up_ms));
		if (r < 0 && errno == EINTR)
			continue;
		if (r == 0) {
			ok = device_ns() - last < s_ns(stall_s);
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
		unwritten += (uint64_t)n;
		if (unwritten >= fetch_chunk || got == bytes)
			write();
		last = device_ns();
	}
	close(fd);
	if (ok && got == bytes)
		SharedDevice::sleep_until(written);
	return ok && got == bytes;
}

}	// namespace runtime
