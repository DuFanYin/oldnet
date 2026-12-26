// A run's record: every event mixed into the hash (FNV-1a); the lines logged, said with --verbose, those that say WRONG
// kept, and those that are events of its timeline written there when it has one; the oracle's notes, which are no event.
#pragma once
#include <cstdint>
#include <print>
#include <string>
#include <vector>

#include "simulator/base/event_queue.h"
#include "simulator/base/timeline.h"

namespace simulator {

struct Record {
	explicit Record(const EventQueue &queue) : queue(queue) {}
	uint64_t hash = 1469598103934665603ULL;
	std::vector<std::string> wrong;
	bool verbose = false;
	Timeline *timeline = nullptr;	// (none: not written)
	void mix(uint64_t x)
	{
		for (int i = 0; i < 8; i++) {
			hash ^= (x >> (8 * i)) & 0xff;
			hash *= 1099511628211ULL;
		}
	}
	// a protocol's, a coordinator's or the simulation's line
	void log(const std::string &line)
	{
		const bool failed = line.find("WRONG") != std::string::npos;
		if (failed)
			wrong.push_back(line);
		if (timeline)
			failed ? timeline->wrong(line) : timeline->said(line);
		if (verbose)
			std::println("{:10.3f} {}", queue.now / 1e9, line);
	}
	// the oracle's: no event
	void note(const std::string &line) const
	{
		if (verbose)
			std::println("{:10.3f} simulation: {}", queue.now / 1e9, line);
	}

private:
	const EventQueue &queue;
};

}	// namespace simulator
