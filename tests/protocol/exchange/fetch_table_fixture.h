// One value asked of a node, as Fetcher::ask_value does it. For tests of what becomes of an ask.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/exchange/fetch_table.h"

namespace fetch_table_fixture {

using namespace protocol;

// Asks the node for the value now, in this role. Returns the asks sent to it.
inline std::vector<Ask> ask_node(FetchTable &table, FetchState &fetch, int32_t node, uint64_t now,
	TargetRole role = TargetRole::holder, uint32_t window = 64 * 1024)
{
	table.set_asked_node(fetch, node, role, now);
	return table.make_asks(fetch, window, {});
}
// A missing value of this priority.
inline MissingValue with_priority(Priority priority, const ValueName &name)
{
	MissingValue missing_value{ name };
	missing_value.priority = priority;
	return missing_value;
}
// The nodes this round skips, of the ids below `node_count`.
inline std::vector<int32_t> skipped_nodes(const FetchState &fetch, int32_t node_count = 200)
{
	std::vector<int32_t> nodes;
	for (int32_t node = 0; node < node_count; node++)
		if (fetch.is_skipped(node))
			nodes.push_back(node);
	return nodes;
}
// Whether the known holder is skipped when the ask is next looked at. It works on a copy: the ask itself stays as it
// is.
inline bool skips_known_holder(FetchState fetch)
{
	const int32_t known_holder = fetch.known_holder();
	const bool was_skipped = fetch.is_skipped(known_holder);
	fetch.start_attempt(fetch.counterpart(), false, 1);
	return !was_skipped && fetch.is_skipped(known_holder);
}
// Whether the suspended asks stay suspended until exactly `until`, with `due` being due all along.
inline bool are_suspended_until(const FetchTable &table, uint64_t until, const std::vector<FetchState *> &due = {})
{
	const uint64_t retry_interval = 1'000'000;
	return table.verify_due(due, until - 1, retry_interval) && !table.verify_due(due, until, retry_interval);
}

}  // namespace fetch_table_fixture
