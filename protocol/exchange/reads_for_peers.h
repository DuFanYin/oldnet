// What a node reads from its storage for other nodes: values of its logs and headers, table rows, and ranges of weights
// and tables.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "protocol/base/memory.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/serving/run_values.h"

namespace protocol {

// Reads wait in a queue per priority, first asked first. Each priority has its own quota of bytes, and what is read for
// it is provided only to its askers; a value asked for at two priorities is held for each. With a shared quota or a
// shared copy, values of a low priority, whose pieces leave last, would keep values of a higher priority from being
// read.
//
// A value is held while a piece of it waits on the uplink, and for Timing::peer_read_retention after that, so that a
// lost piece can be sent again without another read.
class ReadsForPeers {
public:
	// max_value_bytes: the bytes of the longest value it reads for each priority. The quota of a priority is three
	// of these: one is being sent, the next is read and waits, and the one before is held for its lost pieces. Of
	// shorter values there are as many as fit in the same bytes.
	static constexpr uint64_t values_per_priority = 3;
	// What drop_unused comes to for a range of weights: how many seconds it is held, from when its read starts.
	// While it is read; until the last scan that finds a piece of it waiting for the uplink, which the range leaves
	// sent_s after the read; and from then, or from the read's end if no scan finds one, for two retry intervals
	// and a tick, until the first scan after that. Scans are a tick apart and the read starts at one (tick_s 0:
	// there are no scans, and it is held just that long).
	static double range_held_s(double read_s, double sent_s, double retry_interval_s, double tick_s);
	// arrived_values: the name of each value read is appended here.
	ReadsForPeers(const ByPriority<uint64_t> &max_value_bytes, std::vector<ValueName> &arrived_values)
		: max_value_bytes_(max_value_bytes),
		  arrived_values_(arrived_values)
	{
	}
	// The quota of a priority whose longest value has this many bytes.
	static uint64_t max_bytes(uint64_t max_value_bytes)
	{
		return values_per_priority * (max_value_bytes + value_overhead_bytes);
	}

	// Queues a read for this priority, unless the value is already being read or held for it. If it is queued
	// already, this is its last ask.
	void queue_read(const ValueName &name, Priority priority, Time now);
	// Drops what is no longer needed, then starts the reads that fit. read(name, priority) hands one to the
	// storage; it returns false if the value is not stored any more. A read that nobody has asked for within
	// Timing::ask_expires_after is not started.
	template <class Read> void start_reads(Time now, const Timing &timing, const Link &link, Read &&read)
	{
		drop_unused(now, timing.peer_read_retention(link), timing.tick_interval);
		start_reads_that_fit([&](const ValueName &name, Priority priority, Time last_asked_at) {
			return now - last_asked_at <= timing.ask_expires_after(link) && read(name, priority);
		});
	}
	// Starts the reads that fit the quotas, those of a higher priority first. One that waits for room in its quota
	// holds up none of another priority.
	// read(name, priority, last_asked_at) hands one to the storage. It returns false if the value is not to be
	// read, and the read is forgotten. A value being read counts as the priority's longest one until it arrives.
	// One that is already being read for a higher priority is not read again. For a lower one it is: that read may
	// wait long for the storage. Whichever comes first serves all.
	template <class Read> void start_reads_that_fit(Read &&read)
	{
		for (Priority priority : all_priorities)
			while (has_room(priority)) {
				const auto first = by_order_.lower_bound({ priority, 0 });
				if (first == by_order_.end() || first->first.first != priority)
					break;
				const ValueName name = first->second;
				by_order_.erase(first);
				const Time last_asked_at = queued_.extract({ priority, name }).mapped().last_asked_at;
				if (!is_being_read(name, priority) && !read(name, priority, last_asked_at))
					continue;
				started_[{ priority, name }];
				used_bytes_[priority] += bytes_while_read(priority);
			}
	}
	// The storage read the value: it is held for each priority it was being read for, and its name is appended to
	// arrived_values. No effect if it was not being read here.
	void finish_read(const ValueName &name, const SharedBytes &bytes, Time now);
	void fail_read(const ValueName &name);                                   // the storage could not read it
	SharedBytes find_bytes(const ValueName &name, Priority priority) const;  // nullptr: not held for this priority
	bool has_bytes(const ValueName &name) const;                             // for any priority
	// Whether a read of this priority waits for this node's uplink: the quota has no room, and a piece of every
	// value in it waits there. One that is still being read, or is only held for its lost pieces, makes room by
	// itself.
	bool is_waiting_for_room(Priority priority) const;
	void record_provided(const ValueName &name, Priority priority, Time now);  // pieces of it were provided
	// Drops the values no piece of which waits on the uplink: at once if nothing of them was provided, else
	// `retention` + `interval` after the last use. A piece waits as long as somebody else shares the bytes. This
	// scans once per `interval`: a piece found waiting by one scan may have left just after it, which is why
	// `interval` is added.
	void drop_unused(Time now, Duration retention, Duration interval);
	uint64_t memory_bytes() const;

	// Memory budget of the reads that wait, at most this many: their entries in queued_ and in by_order_.
	static uint64_t max_queued_bytes(uint64_t reads)
	{
		return reads *
			(tree_entry_bytes<decltype(queued_)::value_type> +
				tree_entry_bytes<decltype(by_order_)::value_type>);
	}

private:
	using ReadKey = std::pair<Priority, ValueName>;
	struct QueuedRead {
		uint64_t order = 0;
		Time last_asked_at;
	};
	struct StartedRead {
		SharedBytes bytes;  // nullptr: it is being read
		// When it arrived, or a piece of it was last provided or found waiting on the uplink.
		Time last_used_at;
		bool was_provided = false;  // a piece of it was provided
		// Whether somebody besides this entry has the bytes: a piece that waits on the uplink, or a slice cut
		// from them. For as long they stay in memory, whoever has them, and count in the quota.
		bool is_shared() const { return is_held_by_others(bytes); }
	};
	// What a value takes of its priority's quota until it arrives.
	uint64_t bytes_while_read(Priority priority) const { return max_value_bytes_[priority] + value_overhead_bytes; }
	bool has_room(Priority priority) const
	{
		return used_bytes_[priority] + bytes_while_read(priority) <= max_bytes(max_value_bytes_[priority]);
	}
	bool is_being_read(const ValueName &name, Priority priority) const;  // for this priority or a higher one
	// The entries of this name that are being read, at most one per priority.
	std::vector<std::map<ReadKey, StartedRead>::iterator> unfinished_reads_of(const ValueName &name);

	const ByPriority<uint64_t> max_value_bytes_;
	std::map<ReadKey, QueuedRead> queued_;
	std::map<std::pair<Priority, uint64_t>, ValueName> by_order_;  // the queue: by priority, first asked first
	std::map<ReadKey, StartedRead> started_;
	// a read's bytes have a control block of their own
	static_assert(tree_entry_bytes<std::pair<const ReadKey, StartedRead>> +
			2 * allocated_bytes(2 * sizeof(void *) + sizeof(std::vector<char>)) + 16 <=
		value_overhead_bytes);
	ByPriority<uint64_t> used_bytes_;  // what started_ takes of each quota
	Time scanned_at_;                  // when drop_unused last scanned
	uint64_t ask_count_ = 0;
	std::vector<ValueName> &arrived_values_;
};

}  // namespace protocol
