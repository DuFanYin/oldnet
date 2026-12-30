// Tests of the events between two states of a node (protocol/node/state.h), on states made by hand.
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "protocol/node/state.h"
#include "tests/check.h"

using namespace protocol;

namespace {

NodeState computing_state()
{
	NodeState state;
	state.shard = 3;
	state.is_loaded = true;
	state.stored_shards = { 3, 7 };
	state.request = RequestId{ 20, 2 };
	state.kv_cache_version = 6;
	state.lane_record.kv_cache_step = 4;
	state.lane_record.computing_step = 5;
	return state;
}

// The events between two states as text: "assigned shard=3 was=-1; storage shards=3,7" ("": none).
std::string events_text(const NodeState &before, const NodeState &after)
{
	std::string text;
	for (const NodeEvent &event : events_between(before, after)) {
		text += (text.empty() ? "" : "; ") + std::string(event.kind);
		for (const auto &[name, value] : event.values) {
			text += " " + std::string(name) + "=";
			if (const int64_t *number = std::get_if<int64_t>(&value))
				text += std::to_string(*number);
			else
				for (size_t index = 0; index < std::get<1>(value).size(); index++)
					text += (index ? "," : "") + std::to_string(std::get<1>(value)[index]);
		}
	}
	return text;
}

}  // namespace

TEST(state_gives_no_event_for_the_rest_of_the_lane_record)
{
	NodeState before = computing_state(), after = before;
	CHECK(events_text(before, before) == "");
	after.lane_record.first_missing_token_step = 3;
	after.lane_record.has_request = true;
	after.lane_record.log_progress = LogProgress{ 4, 4 };
	CHECK(!(before == after) && events_text(before, after) == "");
	// the empty KV cache is made: no step is done
	before.lane_record = after.lane_record = LaneRecord{};
	after.lane_record.kv_cache_step = before_first_step;
	CHECK(events_text(before, after) == "");
}

TEST(state_gives_the_shard_and_the_storage_when_a_process_starts)
{
	NodeState state;
	state.shard = 3;
	state.stored_shards = { 3, 7 };
	CHECK(events_text(NodeState{}, state) == "assigned shard=3 was=-1; storage shards=3,7 tables=");
	// with an empty storage there is no storage event, only the pull
	state.stored_shards.clear();
	state.pull = NodeState::PullState{ 3, 0, 40 };
	CHECK(events_text(NodeState{}, state) == "assigned shard=3 was=-1; pulled shard=3 done=0 of=40");
}

TEST(state_gives_an_event_when_the_node_moves_and_when_it_has_loaded)
{
	NodeState before = computing_state(), after = before;
	after.shard = 5;
	after.is_loaded = false;
	after.kv_cache_version = 7;
	after.lane_record = LaneRecord{};
	CHECK(events_text(before, after) == "assigned shard=5 was=3; dropped cache=4");
	NodeState next = after;
	next.is_loaded = true;
	CHECK(events_text(after, next) == "ready shard=5");
	// back on a shard whose weights are still loaded: it is ready there at once
	next.shard = 3;
	CHECK(events_text(after, next) == "assigned shard=3 was=5; ready shard=3");
}

TEST(state_gives_an_event_for_each_tenth_of_a_pull)
{
	NodeState before = computing_state(), after;
	before.stored_shards = { 7 };
	before.is_loaded = false;
	before.request = {};
	before.kv_cache_version = 0;
	before.lane_record = {};
	after = before;
	after.pull = NodeState::PullState{ 3, 0, 40 };
	CHECK(events_text(before, after) == "pulled shard=3 done=0 of=40");
	// each tenth of the ranges is reported once
	size_t tenths = 0;
	for (int done = 1; done < 40; done++) {
		before = after;
		after.pull->written_count = done;
		CHECK(events_between(before, after).size() == (done % 4 == 0 ? 1u : 0u));
		tenths += events_between(before, after).size();
	}
	CHECK(tenths == 9);
	// The last range is written: the storage holds the shard, and the next pull begins.
	before = after;
	after.stored_shards = { 3, 7 };
	after.pull = NodeState::PullState{ 9, 0, 40 };
	CHECK(events_text(before, after) ==
		"pulled shard=3 done=40 of=40; storage shards=3,7 tables=; pulled shard=9 done=0 of=40");
	// a pull given up for another is not reported as done
	before = after;
	after.pull = NodeState::PullState{ 5, 0, 40 };
	CHECK(events_text(before, after) == "pulled shard=5 done=0 of=40");
	before = after;
	after.pull.reset();
	CHECK(events_text(before, after) == "");
	// the storage holds one shard fewer: a load found it missing
	before = after;
	after.stored_shards = { 3 };
	CHECK(events_text(before, after) == "storage shards=3 tables=");
	// a stage's tables came: the event says all that the storage holds
	before = after;
	after.stored_tables = { 0 };
	CHECK(events_text(before, after) == "storage shards=3 tables=0");
}

TEST(state_gives_an_event_for_each_request_and_step)
{
	NodeState before = computing_state(), after = before;
	// the step is done, and the next one begins at once
	after.lane_record.kv_cache_step = 5;
	after.lane_record.computing_step = 6;
	CHECK(events_text(before, after) == "step_done step=5; step_started step=6");
	// ... or not yet
	after.lane_record.computing_step = no_step;
	CHECK(events_text(before, after) == "step_done step=5");
	// the KV cache was made from a snapshot: the steps up to its step were not computed here
	after.lane_record.kv_cache_step = 7;
	after.installed_step = 7;
	CHECK(events_text(before, after) == "installed step=7");
	// another request: nothing more is said of the one before
	after = before;
	after.request = RequestId{ 21, 3 };
	after.kv_cache_version = 7;
	after.lane_record = LaneRecord{};
	CHECK(events_text(before, after) == "request_started requester=21 request=3");
	after.request = {};
	after.kv_cache_version = 0;
	CHECK(events_text(before, after) == "request_started requester=-1 request=0");
	// from a state with no request, the KV cache and the step are reported too
	after = before;
	before.request = {};
	before.kv_cache_version = 0;
	before.lane_record = {};
	CHECK(events_text(before, after) ==
		"request_started requester=20 request=2; step_done step=4; step_started step=5");
}

TEST(state_gives_an_event_when_the_step_waits_at_an_allreduce_and_when_it_has_the_sum)
{
	NodeState before = computing_state(), after = before;
	after.waiting_allreduce = handoff_allreduce;
	CHECK(events_text(before, after) == "allreduce_started step=5 allreduce=254");
	CHECK(events_text(after, after) == "");
	// it has the sum; later it waits at the next
	CHECK(events_text(after, before) == "allreduce_done step=5 allreduce=254");
	after.waiting_allreduce = 0;
	CHECK(events_text(before, after) == "allreduce_started step=5 allreduce=0");
	// the sum came and the step gave its next partial sum within one input
	before = after;
	after.waiting_allreduce = 1;
	CHECK(events_text(before, after) == "allreduce_done step=5 allreduce=0; allreduce_started step=5 allreduce=1");
	// a step that begins waiting: the one before is done first
	before = computing_state();
	after = before;
	after.lane_record.kv_cache_step = 5;
	after.lane_record.computing_step = 6;
	after.waiting_allreduce = handoff_allreduce;
	CHECK(events_text(before, after) ==
		"step_done step=5; step_started step=6; allreduce_started step=6 allreduce=254");
	// a wait that its step took with it says nothing: the step ended, or its KV cache was dropped
	before = computing_state();
	before.waiting_allreduce = 2;
	after = before;
	after.lane_record.kv_cache_step = 5;
	after.lane_record.computing_step = no_step;
	after.waiting_allreduce = NodeState::no_allreduce;
	CHECK(events_text(before, after) == "step_done step=5");
	after = before;
	after.kv_cache_version = 7;
	after.lane_record.kv_cache_step = before_first_step;
	after.lane_record.computing_step = 0;
	after.waiting_allreduce = handoff_allreduce;
	CHECK(events_text(before, after) ==
		"dropped cache=4; step_started step=0; allreduce_started step=0 allreduce=254");
}

// If the KV cache is dropped and the step begins again within one input, the lane record looks the same as before. Only
// the KV cache's version tells the two apart.
TEST(state_gives_an_event_for_each_dropped_kv_cache)
{
	NodeState before = computing_state(), after = before;
	after.kv_cache_version = 7;
	after.lane_record.kv_cache_step = before_first_step;
	after.lane_record.computing_step = 0;
	CHECK(events_text(before, after) == "dropped cache=4; step_started step=0");
	before = after;
	after.kv_cache_version = 8;
	CHECK(before.lane_record == after.lane_record &&
		events_text(before, after) == "dropped cache=-1; step_started step=0");
	// with no KV cache, nothing is dropped
	before.lane_record = after.lane_record = LaneRecord{};
	CHECK(events_text(before, after) == "");
}
