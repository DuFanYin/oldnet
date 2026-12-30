// The order in which the device's storage does its jobs, one at a time.
//
// The storage goes to the job of the lowest priority number, for one turn, which is at most as long as the largest job
// that the storage takes. Then the queue chooses again: a job waits at most one turn for a job of a higher number. Jobs
// of one priority are done in the order they were added, or, if they take turns, one turn each.
//
// The queue only decides. Whoever runs it (the runtime's StorageThread, the simulator's SimulatedDevice) gives the
// times, ns on one clock.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <utility>

#include "device/spec.h"

namespace device {

// Linux's SD host driver (sdhci) caps a job at 512 KiB.
inline constexpr uint64_t max_storage_turn_bytes = 512 << 10;

// 0: the storage has no rate, and no job is cut into turns.
inline uint64_t max_storage_turn_ns(const StorageSpec &spec) { return spec.duration_ns(0, max_storage_turn_bytes); }

class StorageQueue {
public:
	explicit StorageQueue(uint64_t max_turn_ns)
		: max_turn_ns_(max_turn_ns)
	{
	}

	// Adds a job that may start at `ready_at`, which may be later than now. Returns the job's id. How long it takes
	// is said when it first has the storage (begin). step: of one priority, the jobs of the lowest go first.
	[[nodiscard]] uint64_t push(int priority, bool takes_turns, uint64_t ready_at, int step = 0)
	{
		jobs_[++last_id_] = Job{ priority, step, takes_turns, ready_at, next_queue_order_++ };
		return last_id_;
	}
	// A turn of it that is under way still takes its whole time.
	void cancel(uint64_t id) { jobs_.erase(id); }
	void clear() { jobs_.clear(); }
	bool is_pending(uint64_t id) const { return jobs_.contains(id); }

	struct NextTurn {
		uint64_t id = 0;  // its job
		// When the storage is free and the job may start, by the times given, not when whoever runs the queue
		// gets to it.
		uint64_t starts_at = 0;
		bool has_begun = false;  // its job has had a turn
	};
	// What goes next at `now`, the storage free from `free_at` on: of the jobs that may start by the later of the
	// two, the one of the lowest priority number whose turn it is. If none may, the one that may start first.
	std::optional<NextTurn> find_next_turn(uint64_t now, uint64_t free_at) const
	{
		std::optional<uint64_t> ready, later;  // ids
		for (const auto &[id, job] : jobs_)
			if (job.ready_at <= std::max(now, free_at)) {
				if (!ready || job.goes_before(jobs_.at(*ready)))
					ready = id;
			} else if (!later || job.ready_at < jobs_.at(*later).ready_at)
				later = id;
		const std::optional<uint64_t> chosen = ready ? ready : later;
		if (!chosen)
			return std::nullopt;
		const Job &job = jobs_.at(*chosen);
		return NextTurn{ *chosen, std::max(free_at, job.ready_at), job.has_begun };
	}
	// The job has the storage for the first time. total_ns: how long all its turns take.
	void begin(uint64_t id, uint64_t total_ns)
	{
		if (const auto job = jobs_.find(id); job != jobs_.end()) {
			job->second.has_begun = true;
			job->second.left_ns = job->second.total_ns = total_ns;
		}
	}
	struct Turn {
		uint64_t ends_at = 0;
		bool is_last = false;  // the job is done, and is no longer in the queue
	};
	// The job has begun (begin).
	[[nodiscard]] Turn take_turn(uint64_t id, uint64_t starts_at)
	{
		Job &job = jobs_.at(id);
		const uint64_t turn_ns = max_turn_ns_ ? std::min(job.left_ns, max_turn_ns_) : job.left_ns;
		job.left_ns -= turn_ns;
		if (job.takes_turns)
			job.queue_order = next_queue_order_++;  // the others of its priority go before its next turn
		counts_.turns += turn_ns > 0;
		const Turn turn{ starts_at + turn_ns, job.left_ns == 0 };
		if (turn.is_last) {
			counts_.waited_ns += turn.ends_at - std::min(turn.ends_at, job.ready_at + job.total_ns);
			jobs_.erase(id);
		}
		return turn;
	}
	// How many turns there were, and how long the jobs waited for one another.
	struct Counts {
		uint64_t turns = 0, waited_ns = 0;
	};
	const Counts &counts() const { return counts_; }

private:
	struct Job {
		int priority = 0, step = 0;
		bool takes_turns = false;
		uint64_t ready_at = 0;
		uint64_t queue_order = 0;  // of one priority and step, the lowest is next
		uint64_t left_ns = 0, total_ns = 0;
		bool has_begun = false;
		bool goes_before(const Job &other) const
		{
			return std::tie(priority, step, queue_order) <
				std::tie(other.priority, other.step, other.queue_order);
		}
	};
	const uint64_t max_turn_ns_;
	uint64_t last_id_ = 0, next_queue_order_ = 0;
	std::map<uint64_t, Job> jobs_;  // by id
	Counts counts_;
};

}  // namespace device
