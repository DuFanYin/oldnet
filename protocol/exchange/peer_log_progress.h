// How far each node's log of one request is, as the nodes say. One index answers who holds the values of any step.
#pragma once
#include <algorithm>
#include <array>
#include <climits>
#include <compare>
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/base/memory.h"
#include "protocol/base/names.h"

namespace protocol {

// How far a node says that it has a stage's log.
struct LogPosition {
	int32_t stage = no_stage;  // no_stage: it says nothing
	int32_t step = no_step;
	bool operator==(const LogPosition &) const = default;
};

// For each stage, the nodes that say how far they have its log, ordered by how far that is and then by id. A node
// reports one step for all the values that every node of a stage logs, so this one index serves every value name. It
// says so of the stage it is on (LogProgress::shared_through) and, to a node of another stage, of that one if it has a
// part of its log.
class PeerLogProgress {
public:
	PeerLogProgress(int stages, int32_t nodes)
		: by_stage_(stages),
		  by_node_(nodes)
	{
	}
	bool operator==(const PeerLogProgress &) const = default;

	// The node says that its log of the stage it is on is complete through this step, and its log of another stage.
	void set_progress(int32_t node, const LogPosition &own, const LogPosition &other = {})
	{
		const LogPositions said{ own, other };
		LogPositions &log_positions = by_node_[node];
		if (log_positions == said)
			return;
		for (const LogPosition &position : log_positions)
			if (position.stage != no_stage)
				by_stage_[position.stage].erase({ position.step, node });
		for (const LogPosition &position : said)
			if (position.stage != no_stage)
				by_stage_[position.stage].insert({ position.step, node });
		log_positions = said;
	}

	// The farthest log step of the stage (no_step: no node reports one, or there is no stage).
	int32_t max_step(int32_t stage) const
	{
		if (stage == no_stage || by_stage_[stage].empty())
			return no_step;
		return by_stage_[stage].rbegin()->step;
	}

	// Whether the node says that its log of this stage has this step.
	bool has_step(int32_t node, int32_t stage, int32_t step) const
	{
		return stage != no_stage && std::ranges::any_of(by_node_[node], [&](const LogPosition &position) {
			return position.stage == stage && position.step >= step;
		});
	}
	// Whether so many nodes say that their logs of this stage have this step.
	bool have_step(int count, int32_t stage, int32_t step) const
	{
		const std::set<LogEntry> &logs = by_stage_[stage];
		auto log = logs.lower_bound({ step, INT_MIN });
		for (; count > 0 && log != logs.end(); count--)
			++log;
		return count == 0;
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

	// Memory budget. Per node: its LogPositions and a LogEntry for each. Per stage: the set.
	static uint64_t max_memory_bytes(int stages, int32_t nodes)
	{
		return allocated_bytes(static_cast<uint64_t>(nodes) * sizeof(LogPositions)) +
			2 * static_cast<uint64_t>(nodes) * tree_entry_bytes<LogEntry> +
			allocated_bytes(static_cast<uint64_t>(stages) * sizeof(std::set<LogEntry>));
	}

private:
	using LogPositions = std::array<LogPosition, 2>;  // of its own stage, of another
	struct LogEntry {
		int32_t step;
		int32_t node;
		auto operator<=>(const LogEntry &) const = default;
	};
	IndexedVector<std::set<LogEntry>> by_stage_;
	IndexedVector<LogPositions> by_node_;
};

}  // namespace protocol
