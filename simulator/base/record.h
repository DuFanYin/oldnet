// What a run records:
// - a hash of every tick and datagram that a node or a requester takes, which tells whether two runs were the same;
// - events (common/line.h), lines that programs read: to the screen with --verbose, to a file with --events;
// - notes, sentences for a person: to the screen with --verbose;
// - the failed checks.
#pragma once
#include <cstdint>
#include <cstdio>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "common/line.h"
#include "common/numbers.h"
#include "common/time.h"
#include "simulator/base/event_queue.h"

namespace simulator {

struct RunRecord {
	// The offset of FNV-1a without its last digit. Do not correct it: every recorded hash of a run starts from it.
	static constexpr uint64_t fnv_offset = 1469598103934665603ULL;
	static constexpr uint64_t fnv_prime = 1099511628211ULL;

	explicit RunRecord(const EventQueue &queue)
		: queue_(queue)
	{
	}
	uint64_t hash = fnv_offset;
	std::vector<std::string> failed_checks;  // each "<who>: WRONG: <what>"
	bool verbose = false;
	std::FILE *events_file = nullptr;  // --events (null: none)
	void mix_into_hash(uint64_t value)
	{
		for (int i = 0; i < 8; i++) {
			hash ^= (value >> (8 * i)) & 0xff;
			hash *= fnv_prime;
		}
	}
	// A datagram of so many bytes that an endpoint takes.
	void mix_datagram_into_hash(int endpoint, int from, size_t bytes)
	{
		mix_into_hash(static_cast<uint64_t>(endpoint) << 32 ^
			static_cast<uint64_t>(static_cast<uint32_t>(from)) << 8 ^ bytes);
	}
	// Whether anyone reads the events. A caller that writes many asks first, and builds none if nobody does.
	bool has_reader() const { return verbose || events_file; }
	// who: "node 3", "requester 20", or "run" for the simulation itself.
	void write_event(std::string_view who, const common::Line &line) { write_event_at(queue_.now, who, line); }
	// Writes an event of an earlier time, for what is known only later.
	void write_event_at(Time at, std::string_view who, const common::Line &line)
	{
		if (!has_reader())
			return;
		const std::string text = common::line_at(common::ns_to_s(at.ns()), who, line);
		if (events_file)
			std::println(events_file, "{}", text);
		if (verbose)
			std::println("{}", text);
	}
	// It is an event too.
	void record_failed_check(std::string_view who, const std::string &what)
	{
		failed_checks.push_back(std::format("{}: WRONG: {}", who, what));
		write_event(who, common::Line("wrong").put("text", what));
	}
	void write_note(const std::string &line) const
	{
		if (verbose)
			std::println("{:10.3f} simulation: {}", common::ns_to_s(queue_.now.ns()), line);
	}

private:
	const EventQueue &queue_;
};

}  // namespace simulator
