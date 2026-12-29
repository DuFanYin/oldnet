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

#include "common/numbers.h"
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
inline uint16_t free_port()
{
	for (;;) {
		const int holder = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
		sockaddr_in address{};
		address.sin_family = AF_INET;
		address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		socklen_t size = sizeof(address);
		if (holder < 0 || bind(holder, reinterpret_cast<sockaddr *>(&address), size) != 0 ||
			getsockname(holder, reinterpret_cast<sockaddr *>(&address), &size) != 0)
			throw std::system_error(errno, std::generic_category(), "no port");
		const int udp = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
		const bool is_free = udp >= 0 && bind(udp, reinterpret_cast<sockaddr *>(&address), size) == 0;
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
inline RunPlan plan_of(const std::vector<uint16_t> &ports)
{
	RunPlan plan;
	plan.layout.N = common::narrow<int>(ports.size());
	for (const uint16_t port : ports)
		plan.node_addresses.push_back({ loopback, port });
	return plan;
}

inline planning::UdpBuffers test_buffers(const RunPlan &plan)
{
	return planning::udp_room(plan.network, plan.settings, plan.layout, plan.devices.nominal().socket_limits);
}

// A minute of the host's, as the device's clock counts it. Only a test that fails waits for so long.
inline uint64_t a_minute() { return device::device_at(device::host_ns() + 60'000'000'000) - device::device_ns(); }

// Runs the loop until done(), which each tick asks. Returns whether it is done.
inline bool run_until(Loop &loop, const std::function<bool()> &done)
{
	const uint64_t end = device::device_ns() + a_minute();
	bool is_done = false;
	loop.run(1000000, [&] {
		is_done = done();
		if (is_done || device::device_ns() > end)
			loop.stop();
	});
	return is_done;
}

// Runs the loop until something that it runs stops it. No tick wakes it before. Returns whether it was stopped so.
inline bool run_to_stop(Loop &loop)
{
	bool is_stopped = true;
	loop.run(a_minute(), [&] {
		is_stopped = false;
		loop.stop();
	});
	return is_stopped;
}

// Runs so many passes of the loop, one after the other without a wait. What is to be read by then is read.
inline void run_passes(Loop &loop, int count)
{
	for (int i = 0; i < count; i++) {
		loop.post([&] { loop.stop(); });
		CHECK(run_to_stop(loop));
	}
}

// While it lives, the device's clock stands still, however long the host takes: a second of the host's is a nanosecond
// of it. Then it is the host's again. For a test whose process has no other thread at work.
struct FrozenClock {
	FrozenClock() { device::set_run_clock(device::device_ns(), 1e9); }
	~FrozenClock() { device::set_run_clock(0, 1); }
	FrozenClock(const FrozenClock &) = delete;
	FrozenClock &operator=(const FrozenClock &) = delete;
};

// The bytes of the k-th datagram of a test. None is of the protocol, for a k below 8: the first byte is no version of
// it.
inline std::vector<char> numbered(int k, size_t size)
{
	std::vector<char> bytes(size);
	for (size_t i = 0; i < size; i++)
		bytes[i] = static_cast<char>(static_cast<size_t>(k) * 31 + i * 7 + 2);
	return bytes;
}

inline bool intact(const std::vector<char> &bytes, int k, size_t size) { return bytes == numbered(k, size); }
