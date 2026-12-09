// The client's rules (the design notes), as the protocol core's: no I/O, no clock. Requests go
// to a node, which passes them to the owner (seat 0's primary); the owner pushes the tokens, each
// with its index; a token that came already is dropped. When the owner changes, the new one says so
// (MSG_HERE) and the client tells it what it has (MSG_RESUME); if nothing (no token, no keepalive)
// comes for a while, the client asks 16 nodes picked at random for seat 0's entry, goes to the
// primary of the greatest one it hears of, and tells it what it has (a lost output or link is slower,
// never stuck). Up to `concurrency` requests are in flight. After the last, the run is told to stop.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "swarm/core/core.h"

struct ClientCore {
	struct Req {
		std::vector<int32_t> prompt;
		uint64_t sent = 0;
		std::vector<int32_t> toks;
		std::vector<uint64_t> at;
		bool done = false;
	};
	Net &io;
	int nodes;			// the run's nodes: 0 .. nodes - 1
	std::vector<Req> reqs;
	int n_gen, concurrency;
	uint64_t stall_ns;
	std::string ip;			// where the owner reaches this client
	int port;
	int owner;			// the node requests go to: the owner once known
	size_t next = 0, finished = 0;
	uint64_t now = 0, heard = 0;
	uint64_t rng;
	// looking for the owner: the answers, until when
	uint32_t asking = 0;
	uint64_t ask_until = 0;
	Entry best;
	bool found = false;
	bool stopped = false;

	ClientCore(Net &io_, int nodes_, int first, std::vector<std::vector<int32_t>> prompts, int n_gen_, int conc,
		   uint64_t stall, std::string ip_, int port_, uint64_t seed);
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	bool all_done() const { return finished == reqs.size(); }

	void send_next();
	void resume();
	void go_to(int n);
	void address(std::vector<char> &d) const;
};
