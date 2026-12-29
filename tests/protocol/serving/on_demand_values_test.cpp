// Tests of OnDemandValues: what a lane's run does only when another node asks.
#include "protocol/serving/on_demand_values.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using lane_fixture::OneLane;

// Two kinds of value: the current shard's partial sum for the head's all-reduce, at a stage before the last, and table
// rows that lack a token, of tables in the storage. No job is added before the request itself is here.
TEST(on_demand_values_adds_jobs_only_for_what_the_run_does_when_asked)
{
	OneLane fixture;
	fixture.begin_request();
	OnDemandValues on_demand_values(*fixture.lane.run(), fixture.hosted_shard, fixture.compute);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			prompt_rows = table_rows_name(fixture.request, 0, 0),
			rows = table_rows_name(fixture.request, 0, 1);  // of the first token generated
	on_demand_values.record_ask(head, 3, at(100));
	CHECK(!on_demand_values.can_produce(head) && !on_demand_values.all().contains(head) &&
		on_demand_values.version() == 0);
	fixture.put_request();
	CHECK(fixture.lane.loaded_request() != nullptr);
	CHECK(on_demand_values.can_produce(head) &&
		!on_demand_values.can_produce(partial_sum_name(fixture.request, 1, head_allreduce, 1)) &&
		!on_demand_values.can_produce(partial_sum_name(fixture.request, 0, 0, 1)));
	on_demand_values.record_ask(head, 3, at(100));
	CHECK(on_demand_values.all().contains(head) && on_demand_values.version() == 1 &&
		on_demand_values.all().at(head).last_asker == 3 &&
		on_demand_values.asked_head_steps() == std::vector<int32_t>{ 1 });
	on_demand_values.record_ask(head, 2, at(200));  // the same job, now of the node that asked last
	CHECK(on_demand_values.version() == 2 && on_demand_values.all().at(head).last_asked_at == at(200) &&
		on_demand_values.all().at(head).last_asker == 2);
	on_demand_values.record_ask(sum_name(fixture.request, 0, 0, 1), 3, at(100));
	CHECK(on_demand_values.all().size() == 1);
	CHECK(on_demand_values.inputs_of(head) == std::vector<ValueName>{ stage_output_name(fixture.request, 1, 1) });
	// Table rows: only once the storage holds the tables, and only if a token is missing. The others are read.
	on_demand_values.record_ask(rows, 3, at(300));
	CHECK(!on_demand_values.is_missing_row_tokens(rows) && !on_demand_values.all().contains(rows));
	fixture.stored_objects.restore({}, { 0 });
	on_demand_values.record_ask(rows, 3, at(300));
	on_demand_values.record_ask(prompt_rows, 3, at(300));
	on_demand_values.record_ask(table_rows_name(fixture.request, 1, 1), 3, at(300));
	CHECK(on_demand_values.all().contains(rows) && on_demand_values.all().size() == 2);
	CHECK(on_demand_values.inputs_of(rows) == std::vector<ValueName>{ token_name(fixture.request, 0) } &&
		on_demand_values.inputs_of(prompt_rows).empty());
}

// Table rows can be read once their tokens are here, or lack a token. Neither is true of another request's rows, of
// rows after the request's last step, of a stage whose tables the storage does not hold, or of another kind of value.
TEST(on_demand_values_says_which_table_rows_can_be_read)
{
	OneLane fixture;
	fixture.begin_request();
	OnDemandValues on_demand_values(*fixture.lane.run(), fixture.hosted_shard, fixture.compute);
	const auto rows = [&](int32_t step) { return table_rows_name(fixture.request, 0, step); };
	const auto says_neither = [&](const ValueName &name) {
		return !on_demand_values.can_read_rows(name) && !on_demand_values.is_missing_row_tokens(name);
	};
	fixture.stored_objects.restore({}, { 0 });
	CHECK(says_neither(rows(0)));  // the request itself is not here
	fixture.put_request();
	CHECK(on_demand_values.can_read_rows(rows(0)) && !on_demand_values.is_missing_row_tokens(rows(0)));
	CHECK(!on_demand_values.can_read_rows(rows(1)) && on_demand_values.is_missing_row_tokens(rows(1)));
	fixture.headers.put_value(token_name(fixture.request, 0), encode_token(5));
	CHECK(on_demand_values.can_read_rows(rows(1)) && on_demand_values.is_missing_row_tokens(rows(2)));
	CHECK(says_neither(table_rows_name(fixture.request, 1, 0)) &&
		says_neither(table_rows_name(RequestId{ 6, 1 }, 0, 0)) &&
		says_neither(rows(fixture.lane.loaded_request()->steps.step_count())) &&
		says_neither(partial_sum_name(fixture.request, 0, head_allreduce, 1)) &&
		says_neither(token_name(fixture.request, 0)));
}

// The inputs are the loaded weights and the last stage's output of the step. When the value is produced, the job ends.
// A job that the run can no longer produce is removed.
TEST(on_demand_values_starts_a_job_when_its_inputs_are_here)
{
	OneLane fixture;
	fixture.begin_request();
	OnDemandValues on_demand_values(*fixture.lane.run(), fixture.hosted_shard, fixture.compute);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	fixture.put_request();
	on_demand_values.record_ask(head, 3, at(100));
	on_demand_values.start_ready_jobs();
	CHECK(fixture.compute.heads.empty() && on_demand_values.all().contains(head));  // no weights are loaded
	fixture.load_weights();
	on_demand_values.start_ready_jobs();
	CHECK(fixture.compute.heads.empty() && on_demand_values.all().contains(head));  // its input is not here
	const std::vector<char> hidden{ 'h' };
	fixture.lane.run()->put_value(stage_output_name(fixture.request, 1, 1), encode_stage_output({ 7 }, hidden));
	on_demand_values.start_ready_jobs();
	on_demand_values.start_ready_jobs();
	CHECK(fixture.compute.heads == std::vector<int32_t>{ 1 } && on_demand_values.all().contains(head));
	const uint64_t version_before = on_demand_values.version();
	CHECK(on_demand_values.finish_head(1, at(200)) == head && !on_demand_values.all().contains(head) &&
		on_demand_values.version() == version_before + 1);
	// an ask for a produced value that is in memory keeps it for another timeout and adds no job
	const uint64_t timeout = 1000;
	fixture.lane.run()->put_on_demand_value(head, { 'm' });
	on_demand_values.record_ask(head, 2, at(450));
	CHECK(on_demand_values.all().empty() &&
		on_demand_values.take_expired(at(450 + timeout), ns(timeout), fixture.verify).empty());
	CHECK(on_demand_values.take_expired(at(451 + timeout), ns(timeout), fixture.verify) ==
		std::vector<ValueName>{ head });
	fixture.lane.run()->drop_on_demand_values({ head });
	// the node has moved to another shard: the job is removed
	on_demand_values.record_ask(head, 2, at(500));
	fixture.hosted_shard.move_to_shard(1);
	on_demand_values.start_ready_jobs();
	CHECK(on_demand_values.all().empty());
}

// They are handed over once, and what was asked after them stays.
TEST(on_demand_values_hands_over_table_rows_when_their_last_token_is_here)
{
	OneLane fixture;
	fixture.begin_request();
	OnDemandValues on_demand_values(*fixture.lane.run(), fixture.hosted_shard, fixture.compute);
	const ValueName rows = table_rows_name(fixture.request, 0, 1),
			next_rows = table_rows_name(fixture.request, 0, 2);
	fixture.put_request();
	fixture.stored_objects.restore({}, { 0 });
	on_demand_values.record_ask(rows, 3, at(100));
	on_demand_values.record_ask(next_rows, 3, at(100));
	on_demand_values.start_ready_jobs();  // nothing is computed for them
	uint64_t version = on_demand_values.version();
	CHECK(on_demand_values.take_readable_rows().empty() && on_demand_values.version() == version &&
		on_demand_values.all().size() == 2 && fixture.compute.heads.empty());
	fixture.headers.put_value(token_name(fixture.request, 0), encode_token(5));
	CHECK(on_demand_values.take_readable_rows() == std::vector<ValueName>{ rows } &&
		on_demand_values.version() == version + 1);
	CHECK(!on_demand_values.all().contains(rows) && on_demand_values.all().contains(next_rows) &&
		on_demand_values.take_readable_rows().empty());
}

TEST(on_demand_values_job_belongs_to_the_last_asker)
{
	OneLane fixture;
	fixture.begin_request();
	OnDemandValues on_demand_values(*fixture.lane.run(), fixture.hosted_shard, fixture.compute);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	fixture.put_request();
	on_demand_values.record_ask(head, 3, at(100));
	const uint64_t version_before = on_demand_values.version();
	on_demand_values.record_ask(head, 3, at(150));
	CHECK(on_demand_values.all().at(head).last_asker == 3 &&
		on_demand_values.all().at(head).last_asked_at == at(150) &&
		on_demand_values.version() == version_before);
	on_demand_values.record_ask(head, 4, at(200));
	CHECK(on_demand_values.all().at(head).last_asker == 4 && on_demand_values.version() == version_before + 1);
}

TEST(on_demand_values_job_expires_a_timeout_after_the_last_ask)
{
	OneLane fixture;
	fixture.begin_request();
	OnDemandValues on_demand_values(*fixture.lane.run(), fixture.hosted_shard, fixture.compute);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			rows = table_rows_name(fixture.request, 0, 1);  // of a token that does not come
	fixture.put_request();
	fixture.stored_objects.restore({}, { 0 });
	const uint64_t timeout = 1000;
	on_demand_values.record_ask(head, 3, at(100));
	on_demand_values.record_ask(rows, 3, at(100));
	on_demand_values.take_expired(at(500), ns(timeout), fixture.verify);
	on_demand_values.take_expired(at(1100), ns(timeout), fixture.verify);
	CHECK(on_demand_values.all().contains(head) && on_demand_values.all().contains(rows));
	on_demand_values.record_ask(head, 3, at(600));
	uint64_t version_before = on_demand_values.version();
	on_demand_values.take_expired(at(1101), ns(timeout), fixture.verify);
	CHECK(on_demand_values.all().contains(head) && !on_demand_values.all().contains(rows) &&
		on_demand_values.version() == version_before + 1);
	on_demand_values.take_expired(at(1600), ns(timeout), fixture.verify);
	CHECK(on_demand_values.all().contains(head));
	version_before = on_demand_values.version();
	on_demand_values.take_expired(at(1601), ns(timeout), fixture.verify);
	CHECK(!on_demand_values.all().contains(head) && on_demand_values.version() == version_before + 1);
}
