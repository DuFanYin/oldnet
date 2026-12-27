// Tests of what a node's shard slot (runtime/node/shard.h) checks before it reads.
#include <stdexcept>

#include "runtime/node/shard.h"
#include "tests/check.h"

using namespace model;
using namespace runtime;

// A step's rows are each in their table, from the first to the last; one that is not is the program's fault, not a read
// that failed. A table this node does not read is not looked at
TEST(shard_rows_are_in_their_tables)
{
	TableInfo tables[tab_n];
	tables[tab_embd].there = true;
	tables[tab_embd].n_rows = 10;
	const auto refused = [&](std::vector<int32_t> rows, TableId of) {
		StepRows ids;
		ids.ids[of] = std::move(rows);
		try {
			check_rows(tables, ids);
		} catch (const std::logic_error &) {
			return true;
		}
		return false;
	};
	CHECK(!refused({ 0, 9 }, tab_embd) && refused({ 0, 10 }, tab_embd) && refused({ -1 }, tab_embd));
	CHECK(!refused({ 7 }, tab_ple));
}
