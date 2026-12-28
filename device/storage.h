// The device's storage does one job at a time. All jobs are in one queue, whoever asks.
//
// The queue gives the storage to the job of the lowest priority number. A job holds the storage for a turn at
// a time, which lasts at most as long as the largest job that the storage takes. Then the queue chooses again. So a
// job waits at most one turn for a job of a higher number.
//
// Jobs of one priority are done in the order they were asked. If they take turns, each has one turn, and then the
// next of them has one.
//
// The queue only decides. What runs it is the runtime's StorageThread and the simulator's SimulatedDevice. Times are ns
// on one clock, the clock of the core's times (core.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>

#include "device/spec.h"

namespace device {

// The most that one job to the storage carries: Linux's SD host driver (sdhci) caps a job at 512 KiB.
inline constexpr uint64_t max_storage_turn_bytes = 512 << 10;

// How long the longest turn of a read or a write lasts: the largest job, at the storage's rate (0: the storage has
// no rate, and nothing is cut).
inline uint64_t max_storage_turn_ns(const StorageSpec &spec) { return spec.duration_ns(0, max_storage_turn_bytes); }

class StorageQueue {
public:
	explicit StorageQueue(uint64_t max_turn_ns)
		: max_turn_ns_(max_turn_ns)
	{
	}

	// Adds a job that may start at `ready_at`: an asker's time may run ahead of the clock. Returns the job's
	// id. How long it takes is said when it first has the storage (begin).
	uint64_t push(int priority, bool takes_turns, uint64_t ready_at)
	{
		jobs_[++last_id_] = Job{ priority, takes_turns, ready_at, next_queue_order_++ };
		return last_id_;
	}
	// Nothing more of the job is done, or of any job. A turn that is under way ends.
	void cancel(uint64_t id) { jobs_.erase(id); }
	void clear() { jobs_.clear(); }
	bool is_pending(uint64_t id) const { return jobs_.contains(id); }

	// The turn that goes next.
	struct NextTurn {
		uint64_t id = 0;  // its job
		// Once the storage is free and the job may start. It is the device's time, not the time when what
		// runs the queue gets to it.
		uint64_t starts_at = 0;
		bool has_begun = false;  // its job has had a turn
	};
	// What goes next at `now`, when the storage is free from `free_at` on. If any job may start by then, it
	// is the one of the lowest priority number whose turn it is. Else it is the one that may start first. None:
	// nothing is asked.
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
	// The job has the storage for the first time. total_ns: how much of its time it takes in all.
	void begin(uint64_t id, uint64_t total_ns)
	{
		if (const auto job = jobs_.find(id); job != jobs_.end()) {
			job->second.has_begun = true;
			job->second.left_ns = job->second.total_ns = total_ns;
		}
	}
	struct Turn {
		uint64_t ends_at = 0;
		bool is_last = false;  // the job is done with it, and is no longer in the queue
	};
	// Takes the job's next turn, which starts at `starts_at`.
	Turn take_turn(uint64_t id, uint64_t starts_at)
	{
		Job &job = jobs_.at(id);
		const uint64_t turn_ns = max_turn_ns_ ? std::min(job.left_ns, max_turn_ns_) : job.left_ns;
		job.left_ns -= turn_ns;
		if (job.takes_turns)
			job.queue_order =
				next_queue_order_++;  // the others of its priority have one each before its next
		counts_.turns += turn_ns > 0;
		const Turn turn{ starts_at + turn_ns, job.left_ns == 0 };
		if (turn.is_last) {
			counts_.waited_ns += turn.ends_at - std::min(turn.ends_at, job.ready_at + job.total_ns);
			jobs_.erase(id);
		}
		return turn;
	}
	// How many turns there were, and how many ns the jobs waited for one another's.
	struct Counts {
		uint64_t turns = 0, waited_ns = 0;
	};
	const Counts &counts() const { return counts_; }

private:
	struct Job {
		int priority = 0;
		bool takes_turns = false;
		uint64_t ready_at = 0;
		uint64_t queue_order = 0;  // of one priority, the lowest is next
		uint64_t left_ns = 0, total_ns = 0;
		bool has_begun = false;
		bool goes_before(const Job &other) const
		{
			return std::pair(priority, queue_order) < std::pair(other.priority, other.queue_order);
		}
	};
	const uint64_t max_turn_ns_;
	uint64_t last_id_ = 0, next_queue_order_ = 0;
	std::map<uint64_t, Job> jobs_;  // by id
	Counts counts_;
};

}  // namespace device
