// A node's trace (docs/lab.md, Measuring): every message received and sent and every step, on
// the clock all nodes of the host share; lab/analyze.py reads it.
#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

enum EventKind : uint16_t {
	EV_RECV = 1,	// a whole message read as it arrives, by the receiver thread (a = message type, b = the sender's sent_ns)
	EV_COMPUTE,	// traces before 12-08: EV_STEP with a = build ns (wraps at 4.3 s)
	EV_SEND_START,	// the sender thread starts writing (a = message type)
	EV_SEND_DONE,	// ... and has written it all
	EV_SYNC,	// with the step's EV_STEP (split layers; every node since 12-08): a = graphs computed,
			// b = ns waiting for the other nodes' partial results (t: the step's start)
	EV_CPU,		// emulating a slower CPU, with the step's EV_STEP: a = us of padding added, b = ns
			// memory bound (products reading weights, ops on data beyond a core's cache)
	EV_STEP,	// a step computed (StepTimes): t = start; a = build us (alloc, inputs, reading back
			// and the host's work between graphs included), b = compute ns
	EV_REPLAY,	// a copy standing by followed its primary's step (Runner::replay): t = start, a = us
			// in all (the cache rows written included), b = compute ns
	EV_PACK,	// a primary packed its step for its copies (Runner::pack): t = start, a = bytes, b = ns
	EV_DOWN,	// a node found gone (its connection closed without a bye, or no heartbeats): a = the node
	EV_TAKEOVER,	// this node became a seat's primary: a = the seat, b = the primary before it (all
			// ones: it claimed the seat, its members all gone)
	EV_RESTART,	// the owner computes a sequence again: seq = it, a = the old round, b = tokens given
	EV_LOAD,	// this node loaded a seat's share: a = the seat, b = ns (from storage after the first)
	EV_VIEW,	// a seat's entry adopted: a = the seat, b = its generation
};

struct Event {
	uint64_t t;
	uint64_t b;
	uint32_t seq, step;
	uint32_t a;
	uint16_t kind, node;
};

struct Trace {
	int node = 0;
	std::mutex mu;
	std::vector<Event> ev;

	void add(EventKind k, uint32_t seq, uint32_t step, uint32_t a, uint64_t b, uint64_t t = 0);
	void write(const std::string &path);
};
