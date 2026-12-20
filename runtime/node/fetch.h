// Fetching a shard into a node's storage from a node whose storage holds it, read as it comes (the protocol's
// load with from >= 0: shard.h). Each node serves the shards its storage holds over TCP, on its plan port +
// fetch_port_offset. As many bytes go as the shard has, at the rate the network and the source's storage allow:
// what a fetch puts on the links and how long it takes are a real fetch's. Their content is not the shard's: every
// shard is read from the plan's one model file (compute.h), so a node that fetches it reads it from there.
//
//   asked:    "ONSH", u32 shard, u64 bytes
//   answered: u32 1 (the bytes follow) or 0 (not stored here), after u32 2 (wait) every second while the
//             source serves serve_max others
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <thread>

#include "device/shared_device.h"
#include "protocol/link.h"
#include "protocol/settings.h"

namespace runtime {

constexpr int fetch_port_offset = 1000;
constexpr size_t fetch_chunk = 64 << 10;	// what a fetch sends or receives at once
constexpr int serve_max = 2;			// fetches a node serves at once; the others are told to wait
// A fetch's socket buffers, each way (doubled by the kernel, charged to the node's memory: runtime/node/budget.h). A
// fetch has one source, whose link up is the narrowest on its way (the node's link down takes five such): the window
// that keeps it full is that link up for a round trip at the latest (twice Settings::trip_ms: 20 Mbit for 48 ms is
// 120 KB), and at least what a fetch sends at once. More is charged for nothing: what every connection had, 8 MB, came
// to 15.5 MiB on a source in a run of 240 nodes, of a node's 200.
int fetch_buf(const protocol::Link &link, const protocol::Settings &set);

// The shards this node's storage holds, given to whoever asks: one thread accepting, one per fetch, serve_max
// at once (a fetch asked meanwhile is told to wait until one of them is over, then served, in the order they
// came).
// holds(shard) is asked from those threads. Each chunk it sends is read from the device's storage first, in its turn,
// the next one read while it goes out (device/shared_device.h); link_mbs > 0: no faster than that in all, however
// many fetches it serves at once (on one host with no emulated links, the link); each fetch's socket buffers
// socket_buf (fetch_buf). Destroyed, it takes no more and cuts the fetches it serves short; its threads end first.
struct ShardServer {
	ShardServer(const std::string &ip, int port, int socket_buf, device::SharedDevice &shared, double link_mbs,
		    std::function<bool(int)> holds);
	~ShardServer();
	void start();

private:
	struct Serving {
		std::thread t;
		int fd = -1;
		bool done = false;	// under mu: its socket closed
	};
	std::string ip;
	int port;
	int socket_buf;
	device::SharedDevice &shared;
	double link_mbs;
	std::function<bool(int)> holds;
	int lfd = -1;
	std::atomic<bool> stopping{ false };
	std::thread acceptor;
	std::mutex mu;
	std::list<Serving> serving;	// under mu
	uint64_t paced = 0;		// when the bytes reserved so far have left, at link_mbs (under mu)
	uint64_t reserve(uint64_t bytes);	// when these bytes, sent after those, have left
	void serve(int fd);
};

// bytes of shard from the node serving at ip:port, written to this device's storage as they come (a chunk at a time,
// in its turn), and done once the last is written; the connection's socket buffers socket_buf (fetch_buf). False when it does
// not hold it, the connection could not be made or broke, nothing came for stall_s seconds, or give_up() said so (asked
// now and then).
bool fetch_shard(const std::string &ip, int port, int socket_buf, int shard, uint64_t bytes, double stall_s, device::SharedDevice &shared,
		const std::function<bool()> &give_up);

}	// namespace runtime
