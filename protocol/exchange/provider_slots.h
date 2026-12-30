// The provider slots: one for each node that was lately asked for a value that needs one (needs_slot). At most
// Env::max_providers nodes have a slot at one time, as many as this node's downlink takes uplinks.
//
// Only time frees a slot: Timing::provider_slot_expires_after its node was last asked, when nothing the node sends for
// that ask is still on its way. An answer does not free it, and neither does the value when it is complete or not
// wanted any more.
//
// The limit holds within one incarnation. After a restart this node does not know which nodes it asked before, and
// those may still be sending.
//
// Also counted here: how many values are asked from each node at a priority that no step waits for. All of the node's
// FetchTables add to the same counts, and Holders::choose_holder spreads new asks by them.
#pragma once
#include "common/numbers.h"
#include "protocol/base/memory.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace protocol {

class ProviderSlots {
public:
	explicit ProviderSlots(int max_providers)
		: max_providers_(max_providers)
	{
		slots_.reserve(static_cast<size_t>(max_providers));
	}
	// Whether the node has a slot or can get one.
	bool can_ask(int32_t node, Time now) const { return has_slot(node, now) || taken_count(now) < max_providers_; }
	int taken_count(Time now) const
	{
		return common::narrow<int>(std::count_if(
			slots_.begin(), slots_.end(), [&](const Slot &slot) { return slot.is_taken(now); }));
	}
	// Call it when the node is asked, and only if can_ask(): the limit is not checked here. expires_at: now plus
	// Timing::provider_slot_expires_after.
	void take_slot(int32_t node, Time now, Time expires_at)
	{
		std::erase_if(slots_, [&](const Slot &slot) { return !slot.is_taken(now); });
		const auto existing =
			std::find_if(slots_.begin(), slots_.end(), [&](const Slot &slot) { return slot.node == node; });
		if (existing == slots_.end())
			slots_.push_back(Slot{ .node = node, .expires_at = expires_at });
		else
			existing->expires_at = expires_at;
	}
	// delta: how many more values (below 0: fewer) that need a slot are asked from the node.
	void add_asked_count(int32_t node, int delta)
	{
		int &count = asked_counts_[node];
		count += delta;
		if (count == 0)
			asked_counts_.erase(node);
	}
	int asked_count(int32_t node) const
	{
		const auto found = asked_counts_.find(node);
		return found != asked_counts_.end() ? found->second : 0;
	}
	// only nodes with a count above 0
	const std::map<int32_t, int> &asked_counts() const { return asked_counts_; }
	// Memory budget: the slots and the counts. names: the most values asked for at once (Fetcher::max_asked_names).
	// Each is asked from one node at a time, so no more nodes than that have a count.
	static uint64_t max_memory_bytes(int max_providers, uint64_t names)
	{
		return allocated_bytes(static_cast<uint64_t>(max_providers) * sizeof(Slot)) +
			names * tree_entry_bytes<decltype(asked_counts_)::value_type>;
	}

private:
	struct Slot {
		int32_t node;
		Time expires_at;
		bool is_taken(Time now) const { return now < expires_at; }
	};

	bool has_slot(int32_t node, Time now) const
	{
		return std::any_of(slots_.begin(), slots_.end(),
			[&](const Slot &slot) { return slot.node == node && slot.is_taken(now); });
	}

	const int max_providers_;
	std::vector<Slot> slots_;
	std::map<int32_t, int> asked_counts_;
};

}  // namespace protocol
