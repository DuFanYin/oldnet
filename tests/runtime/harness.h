// What the runtime's tests (tests/runtime/main.cpp) share: CHECK, and the fixtures of several files' tests.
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
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "gguf.h"
#include "layout/node_budget.h"
#include "model/model.h"
#include "protocol/reduce.h"
#include "protocol/relay.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/fetch.h"
#include "runtime/node/rows.h"
#include "runtime/run_plan.h"

using namespace base;
using namespace model;
using namespace protocol;
using namespace runtime;

inline int failed = 0;

#define CHECK(c)                                                              \
	do {                                                                  \
		if (!(c)) {                                                   \
			printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
			failed++;                                             \
			return;                                               \
		}                                                             \
	} while (0)

inline const std::string LO = "127.0.0.1";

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
			die("no port: %s", strerror(errno));
		const int u = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
		const bool udp_free = u >= 0 && bind(u, (sockaddr *)&a, n) == 0;
		close(u);
		if (udp_free)
			return ntohs(a.sin_port);
	}
}

inline double since(uint64_t t0) { return (now_ns() - t0) / 1e9; }

// the storage's checkpoints (disk_storage.h): written by a thread of their own, read from memory until then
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

// a plan of one node with these lines after the layout
inline std::string plan_with(const std::string &lines)
{
	static int k = 0;
	const std::string path = "/tmp/runtime-tests-plan-" + std::to_string(getpid()) + "-" + std::to_string(k++);
	std::ofstream(path) << "model m.gguf\ndir /tmp\nlayout 1 1 1\nnode 0 127.0.0.1 9000\n" << lines;
	return path;
}

// read_plan(path) ends the program (die) or not, in a child
inline bool plan_refused(const std::string &path)
{
	fflush(stdout);		// the child's exit would write what is buffered again
	const pid_t pid = fork();
	if (pid == 0) {
		if (!freopen("/dev/null", "w", stderr))
			_exit(2);
		read_plan(path);
		_exit(0);
	}
	int st = 0;
	waitpid(pid, &st, 0);
	unlink(path.c_str());
	return !(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

// a plan of a node at each port, in order (a layout of as many: endpoint k at ports[k])
inline RunPlan plan_of(const std::vector<int> &ports)
{
	RunPlan p;
	p.lay.N = (int)ports.size();
	for (int pt : ports)
		p.addr.push_back({ LO, pt });
	return p;
}

// the loop run until done() or s seconds: whether done
inline bool run_until(Loop &loop, double s, const std::function<bool()> &done)
{
	const uint64_t end = now_ns() + (uint64_t)(s * 1e9);
	bool ok = false;
	loop.run(1000000, [&] {
		if (done()) {
			ok = true;
			loop.stop();
		} else if (now_ns() > end)
			loop.stop();
	});
	return ok;
}

inline Msg numbered(int k, size_t bytes)
{
	Msg m = make_msg(1, (uint32_t)k, 0, 0, 0);
	m.data.resize(bytes);
	for (size_t i = 0; i < bytes; i++)
		m.data[i] = (char)(k * 31 + i * 7);
	return m;
}

inline bool intact(const Msg &m, int k, size_t bytes)
{
	if (m.h.req_id != (uint32_t)k || m.data.size() != bytes || m.h.bytes != bytes)
		return false;
	for (size_t i = 0; i < bytes; i++)
		if (m.data[i] != (char)(k * 31 + i * 7))
			return false;
	return true;
}
