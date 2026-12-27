// What the runtime's tests share: the fixtures of several files' tests.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <print>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

#include "device/clock.h"
#include "gguf.h"
#include "runtime/node/budget.h"
#include "model/model.h"
#include "protocol/base/reduce.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/run_plan.h"
#include "tests/check.h"

using namespace model;
using namespace protocol;
using namespace runtime;

inline const std::string lo = "127.0.0.1";

inline auto never = [] { return false; };

// A port of the loopback that the system gives this program and no other while it runs, so that two
// runtime-tests at once do not collide: a TCP socket bound to port 0, the port read back, the socket kept,
// bound and not listening. It is bound with SO_REUSEADDR, as listen_on binds, so a socket of this program
// can still listen on the port; until one does, a connect to it is refused. An endpoint binds UDP on its port
// too: a port taken there is left.
inline int free_port()
{
	for (;;) {
		const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
		const int one = 1;
		setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		sockaddr_in a{};
		a.sin_family = AF_INET;
		a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		socklen_t n = sizeof(a);
		if (fd < 0 || bind(fd, (sockaddr *)&a, n) != 0 || getsockname(fd, (sockaddr *)&a, &n) != 0)
			throw std::system_error(errno, std::generic_category(), "no port");
		const int u = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
		const bool udp_free = u >= 0 && bind(u, (sockaddr *)&a, n) == 0;
		close(u);
		if (udp_free)
			return ntohs(a.sin_port);
	}
}

inline double since(uint64_t t0) { return (device::device_ns() - t0) / 1e9; }

// a run's directory, gone with the test (declared before the stores in it)
struct RunDir {
	std::string d;
	RunDir()
	{
		char t[] = "/tmp/store-test-XXXXXX";
		d = mkdtemp(t) ? t : "";
	}
	~RunDir()
	{
		if (!d.empty())
			(void)!system(("rm -rf '" + d + "'").c_str());
	}
};

// a plan of a node for each of `devices`, the name of its kind (empty: none said), with these lines after them
inline std::string plan_with(const std::string &lines, const std::vector<std::string> &devices = { "" })
{
	static int k = 0;
	const std::string path = "/tmp/runtime-tests-plan-" + std::to_string(getpid()) + "-" + std::to_string(k++);
	std::ofstream f(path);
	f << "model m.gguf\ndir /tmp\nlayout 1 1 " << devices.size() << "\n";
	for (size_t n = 0; n < devices.size(); n++)
		f << "node " << n << " 127.0.0.1 " << 9000 + n << (devices[n].empty() ? "" : " ") << devices[n] << "\n";
	f << lines;
	return path;
}

// whether read_plan refuses the plan at path (throws a runtime_error); the file is removed
inline bool plan_refused(const std::string &path)
{
	bool refused = false;
	try {
		read_plan(path);
	} catch (const std::runtime_error &) {
		refused = true;
	}
	unlink(path.c_str());
	return refused;
}

// a plan of a node at each port, in order (a layout of as many: node k at ports[k]); requesters from N
inline RunPlan plan_of(const std::vector<int> &ports)
{
	RunPlan p;
	p.layout.N = (int)ports.size();
	for (int pt : ports)
		p.addr.push_back({ lo, pt });
	return p;
}
// endpoint id of plan p, as a process that hosts it binds it (Endpoint::At)
inline Endpoint::At at_of(const RunPlan &p, int id)
{
	Endpoint::At a{ id, "", 0 };
	plan_address(p, id, a.ip, a.port);
	return a;
}
// a process's buffers (a requester's, a test's)
inline planning::UdpBuffers test_bufs(const RunPlan &p)
{
	return planning::udp_room(p.net, p.set, p.layout.N, p.dev.sock);
	return planning::udp_room(p.net, p.set, p.layout, p.devices.nominal().sock);
}

// the loop run until done() or s seconds: whether done
inline bool run_until(Loop &loop, double s, const std::function<bool()> &done)
{
	const uint64_t end = device::device_ns() + (uint64_t)(s * 1e9);
	bool ok = false;
	loop.run(1000000, [&] {
		if (done()) {
			ok = true;
			loop.stop();
		} else if (device::device_ns() > end)
			loop.stop();
	});
	return ok;
}

// datagram k's bytes, of its own pattern (not the protocol's datagram: its first byte is no version of it, for any k
// below 8)
inline std::vector<char> numbered(int k, size_t bytes)
{
	std::vector<char> d(bytes);
	for (size_t i = 0; i < bytes; i++)
		d[i] = (char)(k * 31 + i * 7 + 2);
	return d;
}

inline bool intact(const std::vector<char> &d, int k, size_t bytes)
{
	if (d.size() != bytes)
		return false;
	for (size_t i = 0; i < bytes; i++)
		if (d[i] != (char)(k * 31 + i * 7 + 2))
			return false;
	return true;
}
