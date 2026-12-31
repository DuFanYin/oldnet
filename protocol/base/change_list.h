// What changed since a node last reconciled its state, in a list for each kind of thing that changes. A result that is
// repaired in part (base/cached.h) is told its changes from these lists.
#pragma once
#include <cstdint>
#include <utility>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// Whoever changes such state appends here; only Node::reconcile takes the lists.
struct ChangeList {
	std::vector<int32_t> changed_nodes;   // nodes whose record, freshness or liveness changed
	std::vector<ValueName> held_changed;  // values of the run that became held or were dropped
	// The request and tokens that came into the headers' memory. RequestHeaders empties it when it loads another
	// request.
	std::vector<ValueName> new_header_values;
	// Step values put into the run's memory, one entry for each put. One that was held before is only here, not in
	// held_changed.
	std::vector<ValueName> run_value_puts;
	// Read from storage for other nodes: ranges of weights, tables and snapshots; logged values, table rows, the
	// request and tokens.
	std::vector<ValueName> ranges_read_for_peers, logs_read_for_peers;
	template <class T> static std::vector<T> take(std::vector<T> &list) { return std::exchange(list, {}); }
	// Takes what the run's readers are told became held or was dropped: the run's values, then those that came
	// into its header's memory, then the table rows read for other nodes. The run is asked for those rows, though
	// they are read with the values of the logs: they stay in logs_read_for_peers too.
	std::vector<ValueName> take_held_changed_of_run()
	{
		std::vector<ValueName> names = take(held_changed);
		names.append_range(take(new_header_values));
		for (const ValueName &name : logs_read_for_peers)
			if (name.kind == ValueKind::table_rows)
				names.push_back(name);
		return names;
	}
	// For a run that is replaced (Lane::switch_request): its changes say nothing about the next one.
	void clear_run()
	{
		held_changed.clear();
		run_value_puts.clear();
	}
};

}  // namespace protocol
