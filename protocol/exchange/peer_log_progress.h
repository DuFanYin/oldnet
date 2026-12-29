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
		: by_stage_(stages),
		  by_node_(nodes)
	{
	}
	bool operator==(const PeerLogProgress &) const = default;

	// The node says it is on this stage and its log is complete through this step (no_stage: it says nothing now).
	void set_progress(int32_t node, int32_t stage, int32_t step)
	{
		LogPosition &log_position = by_node_[node];
		if (log_position.stage == stage && log_position.step == step)
			return;
		if (log_position.stage != no_stage)
			by_stage_[log_position.stage].erase({ log_position.step, node });
		if (stage != no_stage)
			by_stage_[stage].insert({ step, node });
		log_position = { stage, step };
	}

	// The farthest log step of the stage (no_step: no node reports one, or there is no stage).
	int32_t max_step(int32_t stage) const
	{
		if (stage == no_stage || by_stage_[stage].empty())
			return no_step;
		return by_stage_[stage].rbegin()->step;
	}

	// Whether the node says it is on this stage and its log has this step.
	bool has_step(int32_t node, int32_t stage, int32_t step) const
	{
		const LogPosition &log_position = by_node_[node];
		return stage != no_stage && log_position.stage == stage && log_position.step >= step;
	}
	// A node of the stage whose log has this step and for which is_suitable(node) is true (no_node: none). Of the
	// first `limit` such nodes, the nearest logs first, it is the one at `offset` modulo their number, so that
	// askers with different offsets take different ones. It is never just the first: every asker sees the same
	// order, and a node that all of them ask falls behind and comes first all the more.
	template <class Suitable>
	int32_t find_holder(int32_t stage, int32_t step, uint32_t offset, size_t limit, Suitable is_suitable) const
	{
		if (max_step(stage) < step)
			return no_node;
		const std::set<LogEntry> &logs = by_stage_[stage];
		std::vector<int32_t> holders;
		for (auto log = logs.lower_bound({ step, INT_MIN }); log != logs.end() && holders.size() < limit; ++log)
			if (is_suitable(log->node))
				holders.push_back(log->node);
		return holders.empty() ? no_node : holders[offset % holders.size()];
	}
	// A node of the stage whose log does not have this step yet: the farthest for which is_suitable(node) is true
	// (no_node: none).
	template <class Suitable> int32_t find_closest_behind(int32_t stage, int32_t step, Suitable is_suitable) const
	{
		if (stage == no_stage)
			return no_node;
		const std::set<LogEntry> &logs = by_stage_[stage];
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
		return allocated_bytes(static_cast<uint64_t>(nodes) * sizeof(LogPosition)) +
			static_cast<uint64_t>(nodes) * tree_entry_bytes<LogEntry> +
			allocated_bytes(static_cast<uint64_t>(stages) * sizeof(std::set<LogEntry>));
	}

private:
	struct LogPosition {
		int32_t stage = no_stage;
		int32_t step = no_step;
		bool operator==(const LogPosition &) const = default;
	};
	struct LogEntry {
		int32_t step;
		int32_t node;
		auto operator<=>(const LogEntry &) const = default;
	};
	IndexedVector<std::set<LogEntry>> by_stage_;
	IndexedVector<LogPosition> by_node_;
};

}  // namespace protocol
