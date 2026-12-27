// The nodes this node asks for ranges of weights or tables and for values that fill a log, one slot each. At most
// Link::max_providers nodes have a slot at one time, because the downlink takes no more uplinks than that. The limit is
// hard: a value whose next node cannot get a slot is asked from nobody until one is free (Holders::next_candidate).
//
// Only time frees a slot: Timing::provider_slot_expires_after its node was last asked. By then nothing the node sent is
// still on its way. A node keeps its slot even if the value is no longer wanted or is fetched from another node. No
// answer frees a slot either. After "not held", pieces sent before may still arrive; after a restart, the node may
// still receive the last ask.
//
// The limit holds within one incarnation. A node that restarts knows none of the nodes it asked before, and those go on
// sending for up to Timing::ask_expires_after, in addition to the ones it asks anew.
//
// Also counted here, for each node: the values being asked from it at a priority no step waits for, over all local
// stores. Holders::choose_holder spreads new asks by this count.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace protocol {

class ProviderSlots {
	struct Slot {
		int32_t node;
		uint64_t expires_at;
		bool is_taken(uint64_t now) const { return now < expires_at; }
	};

public:
	explicit ProviderSlots(int max_providers)
		: max_providers_(max_providers)
	{
		slots_.reserve((size_t)max_providers);
	}
	// Whether the node has a slot or can get one.
	bool can_ask(int32_t node, uint64_t now) const
	{
		return has_slot(node, now) || taken_count(now) < max_providers_;
	}
	int taken_count(uint64_t now) const
	{
		return (int)std::count_if(
			slots_.begin(), slots_.end(), [&](const Slot &slot) { return slot.is_taken(now); });
	}
	// Call it when the node is asked. expires_at: now plus Timing::provider_slot_expires_after.
	void take_slot(int32_t node, uint64_t now, uint64_t expires_at)
	{
		std::erase_if(slots_, [&](const Slot &slot) { return !slot.is_taken(now); });
		const auto existing =
			std::find_if(slots_.begin(), slots_.end(), [&](const Slot &slot) { return slot.node == node; });
		if (existing == slots_.end())
			slots_.push_back(Slot{ .node = node, .expires_at = expires_at });
		else
			existing->expires_at = expires_at;
	}
	// delta: how many more values (or fewer, below 0) are asked from the node at a priority no step waits for.
	void add_asked_count(int32_t node, int delta)
	{
		int &count = asked_counts_[node];
		count += delta;
		if (count == 0)
			asked_counts_.erase(node);
	}
	// only nodes with a count above 0
	const std::map<int32_t, int> &asked_counts() const { return asked_counts_; }
	// Memory budget (max_memory_bytes): the slots and the counts. names: the most values asked for at once
	// (Fetcher::max_asked_names). Each of them is asked from one node at a time (FetchState::asked_node), so no
	// more nodes than that have a count.
	static constexpr uint64_t bytes_per_count = 48;  // an entry of asked_counts_
	static uint64_t max_memory_bytes(int max_providers, uint64_t names)
	{
		return (uint64_t)max_providers * sizeof(Slot) + names * bytes_per_count;
	}

private:
	bool has_slot(int32_t node, uint64_t now) const
	{
		return std::any_of(slots_.begin(), slots_.end(),
			[&](const Slot &slot) { return slot.node == node && slot.is_taken(now); });
	}

	const int max_providers_;
	std::vector<Slot> slots_;
	std::map<int32_t, int> asked_counts_;
};

}  // namespace protocol
