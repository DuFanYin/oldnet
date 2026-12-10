// Copying a share from a node whose storage holds it to one whose storage does not (copy first,
// then take the seat: the core's load with from >= 0). Each node serves the shares its storage
// holds over TCP, on its plan port + COPY_PORT_OFFSET. As many bytes go as the share has, at the
// rate the network and the source's storage allow: what a copy puts on the links and how long it
// takes are a real copy's. Their content is not the share's: every share is read from the plan's
// one model file (compute.h), so a node that copied reads it from there.
//
//   asked:    "SWCP", u32 seat, u64 bytes
//   answered: u32 1 (the bytes follow) or 0 (not stored here)
#pragma once
#include <cstdint>
#include <functional>
#include <string>

constexpr int COPY_PORT_OFFSET = 1000;

// The shares this node's storage holds, given to whoever asks: one thread accepting, one a copy.
// holds(seat) is asked from those threads. pace_mbs > 0: no faster than that (the source's storage
// read; on one host with no emulated links, the link too).
struct ShareServer {
	ShareServer(const std::string &ip, int port, double pace_mbs, std::function<bool(int)> holds);
	void start();

private:
	std::string ip;
	int port;
	double pace_mbs;
	std::function<bool(int)> holds;
	void serve(int fd);
};

// bytes of seat's share from the node serving at ip:port. False when it does not hold it, the
// connection could not be made or broke, nothing came for stall_s seconds, or give_up() said so
// (asked now and then).
bool copy_share(const std::string &ip, int port, int seat, uint64_t bytes, double stall_s,
		const std::function<bool()> &give_up);
