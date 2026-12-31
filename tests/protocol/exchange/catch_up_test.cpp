// Tests of what a node asks the others while it is behind (protocol/exchange/catch_up.h).
#include "protocol/exchange/catch_up.h"

#include <cstdint>
#include <utility>
#include <vector>

#include "tests/check.h"
#include "tests/protocol/exchange/peers_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using namespace peers_fixture;

// Node 1 lacks steps that the tokens are past. Those that may have its stage's log though they are on another are asked
// whether they do: node 4, which left the stage, and with snapshots node 6 too, which stores shard 1. Each once until
// it has had time to answer, none once enough say that they have it, and not again one that says it has none.
TEST(catch_up_asks_the_nodes_off_the_stage_that_may_have_its_log)
{
	const auto ask_at = [](bool with_snapshots) {
		World world(8, 1, 1, 1, with_snapshots ? 4 : 0);
		const auto hear = [&](int32_t node, std::vector<int32_t> former_shards, bool has_log, uint64_t now) {
			Datagram datagram;
			datagram.sender = node;
			datagram.stamp = Stamp{ incarnation_of(node), at(now) };
			datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(now - 50) };
			datagram.node_record.shard = 0;
			datagram.lane.request = world.request;
			if (has_log)
				datagram.lane.receiver_stage_log = OtherStageLog{ .stage = 1, .through = 9 };
			StorageDiff &stored = datagram.node_record.storage_diff;
			if (node == 6)
				stored.add_extra(1);
			datagram.roster_entries = { RosterEntry{ node, datagram.stamp.incarnation,
				static_cast<uint32_t>(now), 0, stored, std::move(former_shards) } };
			world.receive_datagram(datagram, now);
		};
		hear(4, { 1 }, false, 100);
		hear(6, {}, false, 100);
		hear(2, {}, false, 100);
		Datagram sent;
		world.membership.stamp_and_record(0, sent, at(150));  // what was heard before says nothing of now
		AskerAt asker(world, 200);
		const auto to_ask = [&](int32_t own_log_step, uint64_t now) {
			asker.holders.update_nodes({ 2, 4, 6 }, at(now));
			// its KV cache is at the step before the last token's: it asks nobody how far the others are
			return asker.catch_up.update(9, own_log_step, 10, at(now));
		};
		CHECK(to_ask(9, 200).empty(), "its log has the step before the last token's");
		const std::vector<int32_t> nodes = to_ask(3, 200);
		hear(4, { 1 }, true, 300);
		hear(6, {}, false, 300);
		CHECK(to_ask(3, 310).empty(), "both have answered");
		CHECK(asker.holders.max_stage_log_step() == 9);
		CHECK(to_ask(3, 300 + 2 * failure_timeout) == std::vector<int32_t>{ 4 },
			"what it said is no longer fresh; the other has none");
		return nodes;
	};
	CHECK(ask_at(false) == std::vector<int32_t>{ 4 });
	CHECK(ask_at(true) == (std::vector<int32_t>{ 4, 6 }));
}
