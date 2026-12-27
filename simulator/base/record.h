// A run's record: every event of the simulation mixed into the hash (FNV-1a); and what the run says as it goes, which is
// no part of the hash. That is of two sorts. Events (device/line.h: something happened, in a form programs read), each
// said by whoever knows it: with --verbose on the screen, with --events in that file. And the oracle's notes, sentences
// for a person, with --verbose alone. A check that failed is an event said through failed(), which keeps it for the
// run's verdict.
#pragma once
#include <cstdint>
#include <cstdio>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "device/line.h"
#include "simulator/base/event_queue.h"

namespace simulator {

struct Record {
	explicit Record(const EventQueue &queue) : queue(queue) {}
	uint64_t hash = 1469598103934665603ULL;
	std::vector<std::string> wrong;	// the checks that failed, each as "<who>: WRONG: <what>"
	bool verbose = false;
	std::FILE *events = nullptr;	// --events: the file the events are written to (none: not written)
	uint64_t written = 0;		// ... and how many were
	void mix(uint64_t x)
	{
		for (int i = 0; i < 8; i++) {
			hash ^= (x >> (8 * i)) & 0xff;
			hash *= 1099511628211ULL;
		}
	}
	// someone reads the events: one who says many asks first, and makes none when no one does
	bool read() const { return verbose || events; }
	// an event, now: who says it ("node 3", "requester 20", "run": the simulation itself), and its line
	void event(std::string_view who, const device::Line &l)
	{
		if (!read())
			return;
		const std::string s = device::line_at(queue.now / 1e9, who, l);
		if (events) {
			std::println(events, "{}", s);
			written++;
		}
		if (verbose)
			std::println("{}", s);
	}
	// a check failed, by what `who` did
	void failed(std::string_view who, const std::string &what)
	{
		wrong.push_back(std::format("{}: WRONG: {}", who, what));
		event(who, device::Line("wrong").put("text", what));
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
