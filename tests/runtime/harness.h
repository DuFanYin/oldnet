// What the runtime's tests share.
#pragma once
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "device/clock.h"
#include "planning/sockets.h"
#include "runtime/loop.h"
#include "runtime/run_plan.h"
#include "tests/check.h"

using namespace protocol;
using namespace runtime;

inline const std::string loopback = "127.0.0.1";

// A port of the loopback for an endpoint of this program, which binds UDP on it. No other call gives the same one, in
// this program or in another that calls this at the same time: a TCP socket holds the number until the program ends.
// Nothing connects to it.
inline int free_port()
{
	for (;;) {
		const int holder = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
		sockaddr_in address{};
		address.sin_family = AF_INET;
		address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		socklen_t size = sizeof(address);
		if (holder < 0 || bind(holder, (sockaddr *)&address, size) != 0 ||
			getsockname(holder, (sockaddr *)&address, &size) != 0)
			throw std::system_error(errno, std::generic_category(), "no port");
		const int udp = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
		const bool is_free = udp >= 0 && bind(udp, (sockaddr *)&address, size) == 0;
		close(udp);
		if (is_free)  // (else some other program has the UDP port of that number: another number is tried)
			return ntohs(address.sin_port);
	}
}

// The directory of a run, which goes with the test. It is declared before the storages in it.
struct RunDir {
	std::string path;
	RunDir()
	{
		char name[] = "/tmp/store-test-XXXXXX";
		if (!mkdtemp(name))
			throw std::system_error(errno, std::generic_category(), "no directory");
		path = name;
	}
	~RunDir()
	{
		std::error_code error;
		std::filesystem::remove_all(path, error);
	}
	RunDir(const RunDir &) = delete;
	RunDir &operator=(const RunDir &) = delete;
};

// Writes a plan of a node for each of `kinds`, its kind of device ("": the nominal one), with these lines after them.
// Returns the file's path.
inline std::string plan_with(const std::string &lines, const std::vector<std::string> &kinds = { "" })
{
	static int count = 0;
	const std::string path = "/tmp/runtime-tests-plan-" + std::to_string(getpid()) + "-" + std::to_string(count++);
	std::ofstream file(path);
	file << "model m.gguf\ndir /tmp\nlayout 1 1 " << kinds.size() << "\n";
	for (size_t node = 0; node < kinds.size(); node++)
		file << "node " << node << " " << loopback << " " << 9000 + node << (kinds[node].empty() ? "" : " ")
		     << kinds[node] << "\n";
	file << lines;
	return path;
}

// The plan of a file, which is removed.
inline RunPlan take_plan(const std::string &path)
{
	struct Removed {
		const std::string &path;
		~Removed() { unlink(path.c_str()); }
	} const removed{ path };
	return read_plan(path);
}

// Whether read_plan refuses the plan of a file, which is removed.
inline bool plan_refused(const std::string &path)
{
	try {
		take_plan(path);
	} catch (const std::runtime_error &) {
		return true;
	}
	return false;
}

// A plan of a node at each of these ports of the loopback. The requesters' numbers follow the nodes'.
inline RunPlan plan_of(const std::vector<int> &ports)
{
	RunPlan plan;
	plan.layout.N = (int)ports.size();
	for (const int port : ports)
		plan.node_addresses.push_back({ loopback, port });
	return plan;
}

inline planning::UdpBuffers test_buffers(const RunPlan &plan)
{
	return planning::udp_room(plan.net, plan.set, plan.layout, plan.devices.nominal().sock);
}

// Runs the loop until done() or for so many seconds. Returns whether it is done.
inline bool run_until(Loop &loop, double seconds, const std::function<bool()> &done)
{
	const uint64_t end = device::device_ns() + (uint64_t)(seconds * 1e9);
	bool is_done = false;
	loop.run(1000000, [&] {
		is_done = done();
		if (is_done || device::device_ns() > end)
			loop.stop();
	});
	return is_done;
}

// The bytes of the k-th datagram of a test. None is of the protocol, for a k below 8: the first byte is no version of
// it.
inline std::vector<char> numbered(int k, size_t size)
{
	std::vector<char> bytes(size);
	for (size_t i = 0; i < size; i++)
		bytes[i] = (char)(k * 31 + i * 7 + 2);
	return bytes;
}

inline bool intact(const std::vector<char> &bytes, int k, size_t size) { return bytes == numbered(k, size); }
