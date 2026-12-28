// How far each node's log of one request is, as the nodes say. One index answers who holds the values of any step.
#pragma once
#include <climits>
#include <compare>
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/base/memory.h"
#include "protocol/base/names.h"

namespace protocol {

// For each stage, its nodes ordered by how far their log is (LogProgress::shared_through) and then by id. A node
// reports one step for all the values that every node of its stage logs, so this one index serves every value name.
class PeerLogProgress {
public:
	PeerLogProgress(int stages, int32_t nodes)
		: by_stage_((size_t)stages),
		  by_node_((size_t)nodes)
	{
	}
	bool operator==(const PeerLogProgress &) const = default;

	// The node says it is on this stage and its log is complete through this step (no_stage: it says nothing now).
	void set_progress(int32_t node, int stage, int32_t step)
	{
		LogPosition &log_position = by_node_[(size_t)node];
		if (log_position.stage == stage && log_position.step == step)
			return;
		if (log_position.stage != no_stage)
			by_stage_[(size_t)log_position.stage].erase({ log_position.step, node });
		if (stage != no_stage)
			by_stage_[(size_t)stage].insert({ step, node });
		log_position = { stage, step };
	}

	// The farthest log step of the stage (no_step: no node reports one, or there is no stage).
	int32_t max_step(int stage) const
	{
		if (stage == no_stage || by_stage_[(size_t)stage].empty())
			return no_step;
		return by_stage_[(size_t)stage].rbegin()->step;
	}

	// A node of the stage whose log has this step and for which is_suitable(node) is true (no_node: none). The logs
	// that just reached the step come first, the farthest last. Among logs that are equally far the search starts
	// at first_node and goes round by id, so that askers with different first nodes find different ones.
	template <class Suitable>
	int32_t find_holder(int stage, int32_t step, int32_t first_node, Suitable is_suitable) const
	{
		if (max_step(stage) < step)
			return no_node;
		const std::set<LogEntry> &logs = by_stage_[(size_t)stage];
		const auto find_among = [&](auto log, auto end) {
			while (log != end && !is_suitable(log->node))
				++log;
			return log;
		};
		for (auto first = logs.lower_bound({ step, INT_MIN }); first != logs.end();) {
			const auto start = logs.lower_bound({ first->step, first_node });
			const auto end = logs.upper_bound({ first->step, INT_MAX });
			if (const auto log = find_among(start, end); log != end)
				return log->node;
			if (const auto log = find_among(first, start); log != start)
				return log->node;
			first = end;
		}
		return no_node;
	}

	// A node of the stage whose log does not have this step yet: the farthest for which is_suitable(node) is true
	// (no_node: none).
	template <class Suitable> int32_t find_closest_behind(int stage, int32_t step, Suitable is_suitable) const
	{
		if (stage == no_stage)
			return no_node;
		const std::set<LogEntry> &logs = by_stage_[(size_t)stage];
		for (auto log = logs.lower_bound({ step, INT_MIN }); log != logs.begin();) {
			--log;
			if (is_suitable(log->node))
				return log->node;
		}
		return no_node;
	}

	// Memory budget. Per node: its LogPosition and its LogEntry. Per stage: the set.
	static uint64_t max_memory_bytes(int stages, int32_t nodes)
	{
		return allocated_bytes((uint64_t)nodes * sizeof(LogPosition)) +
			(uint64_t)nodes * tree_entry_bytes<LogEntry> +
			allocated_bytes((uint64_t)stages * sizeof(std::set<LogEntry>));
	}

private:
	struct LogPosition {
		int stage = no_stage;
		int32_t step = no_step;
		bool operator==(const LogPosition &) const = default;
	};
	struct LogEntry {
		int32_t step;
		int32_t node;
		auto operator<=>(const LogEntry &) const = default;
	};
	std::vector<std::set<LogEntry>> by_stage_;
	std::vector<LogPosition> by_node_;
};

}  // namespace protocol
