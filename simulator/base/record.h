// What a run records. Every tick and every datagram that a node or a requester takes is mixed into a hash (FNV-1a),
// which tells whether two runs were the same.
// A run also writes two kinds of output, which are no part of the hash:
// - events (common/line.h), lines that programs read: to the screen with --verbose, to a file with --events;
// - the oracle's notes, sentences for a person: to the screen with --verbose.
// record_failed_check() writes a failed check as an event and keeps it for the run's verdict.
#pragma once
#include <cstdint>
#include <cstdio>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "common/line.h"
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
	std::vector<std::string> failed_checks;  // the failed checks, each "<who>: WRONG: <what>"
	bool verbose = false;
	std::FILE *events_file = nullptr;  // --events: the file the events go to (null: none)
	uint64_t written_event_count = 0;  // how many events went there
	void mix_into_hash(uint64_t value)
	{
		for (int i = 0; i < 8; i++) {
			hash ^= (value >> (8 * i)) & 0xff;
			hash *= fnv_prime;
		}
	}
	// Whether anyone reads the events. A caller with many events asks first and builds none if nobody does.
	bool has_reader() const { return verbose || events_file; }
	// Writes an event at the current time. who: "node 3", "requester 20", or "run" for the simulation itself.
	void write_event(std::string_view who, const common::Line &line) { write_event_at(queue_.now, who, line); }
	// Writes an event of an earlier time, for what is known only later.
	void write_event_at(uint64_t at, std::string_view who, const common::Line &line)
	{
		if (!has_reader())
			return;
		const std::string text = common::line_at(at / 1e9, who, line);
		if (events_file) {
			std::println(events_file, "{}", text);
			written_event_count++;
		}
		if (verbose)
			std::println("{}", text);
	}
	// Records a failed check that `who` caused.
	void record_failed_check(std::string_view who, const std::string &what)
	{
		failed_checks.push_back(std::format("{}: WRONG: {}", who, what));
		write_event(who, common::Line("wrong").put("text", what));
	}
	// Writes a note of the oracle's. It is not an event.
	void write_note(const std::string &line) const
	{
		if (verbose)
			std::println("{:10.3f} simulation: {}", queue_.now / 1e9, line);
	}

private:
	const EventQueue &queue_;
};

}  // namespace simulator
