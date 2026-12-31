// Tests of the list of what changed (protocol/base/change_list.h).
#include "protocol/base/change_list.h"

#include <cstdint>
#include <vector>

#include "tests/check.h"
#include "tests/protocol/times.h"

using namespace protocol;

// A run that is replaced clears only its own changes.
TEST(change_list_is_empty_once_taken_and_a_replaced_run_clears_only_its_own)
{
	const RequestId request{ 9, 1 };
	ChangeList changes;
	changes.changed_nodes = { 3, 1 };
	changes.held_changed = { token_name(request, 1) };
	changes.new_header_values = { request_name(request) };
	changes.run_value_puts = { token_name(request, 3) };
	changes.logs_read_for_peers = { token_name(request, 4) };
	CHECK(ChangeList::take(changes.changed_nodes) == (std::vector<int32_t>{ 3, 1 }));
	CHECK(changes.changed_nodes.empty() && ChangeList::take(changes.changed_nodes).empty());
	changes.clear_run();
	CHECK(changes.held_changed.empty() && changes.run_value_puts.empty());
	CHECK(changes.new_header_values.size() == 1 && changes.logs_read_for_peers.size() == 1);
}
