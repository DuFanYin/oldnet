// Tests of OnDemandValues: what a lane's run does only when another node asks.
#include "protocol/serving/on_demand_values.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

// Only two kinds of value become jobs: the current shard's partial sum for the head's all-reduce, at a stage before the
// last, and table rows that lack a token, of tables in the storage. No job is added before the request itself is here.
TEST(on_demand_values_adds_jobs_only_for_what_the_run_does_when_asked)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			prompt_rows = table_rows_name(fixture.request, 0, 0),
			rows = table_rows_name(fixture.request, 0, 1);  // of the first token generated
	fixture.begin_request();
	on_demand_values.record_ask(head, 3, 100);
	CHECK(!on_demand_values.can_produce(head) && !on_demand_values.has_job(head) &&
		on_demand_values.version() == 0);
	fixture.store_request();
	CHECK(fixture.lane.loaded_request() != nullptr);
	CHECK(on_demand_values.can_produce(head) &&
		!on_demand_values.can_produce(partial_sum_name(fixture.request, 1, head_allreduce, 1)) &&
		!on_demand_values.can_produce(partial_sum_name(fixture.request, 0, 0, 1)));
	on_demand_values.record_ask(head, 3, 100);
	CHECK(on_demand_values.has_job(head) && on_demand_values.version() == 1 &&
		on_demand_values.all().at(head).last_asker == 3 &&
		on_demand_values.asked_head_steps() == std::vector<int32_t>{ 1 });
	on_demand_values.record_ask(head, 2, 200);  // the same job, now of the node that asked last
	CHECK(on_demand_values.version() == 2 && on_demand_values.all().at(head).last_asked_at == 200 &&
		on_demand_values.all().at(head).last_asker == 2);
	on_demand_values.record_ask(sum_name(fixture.request, 0, 0, 1), 3, 100);
	CHECK(on_demand_values.all().size() == 1);
	CHECK(on_demand_values.inputs_of(head) == std::vector<ValueName>{ stage_output_name(fixture.request, 1, 1) });
	// Table rows: only once the storage holds the tables, and only if a token is missing. The others are read.
	on_demand_values.record_ask(rows, 3, 300);
	CHECK(!on_demand_values.lacks_row_tokens(rows) && !on_demand_values.has_job(rows));
	fixture.hosted_shard.restore({}, { 0 });
	on_demand_values.record_ask(rows, 3, 300);
	on_demand_values.record_ask(prompt_rows, 3, 300);
	on_demand_values.record_ask(table_rows_name(fixture.request, 1, 1), 3, 300);
	CHECK(on_demand_values.has_job(rows) && on_demand_values.all().size() == 2);
	CHECK(on_demand_values.inputs_of(rows) == std::vector<ValueName>{ token_name(fixture.request, 0) } &&
		on_demand_values.inputs_of(prompt_rows).empty());
}

// Table rows can be read once their tokens are here, or lack a token. Neither is true of another request's rows, of
// rows after the request's last step, of a stage whose tables the storage does not hold, or of a value of another kind.
TEST(on_demand_values_says_which_table_rows_can_be_read)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute);
	const auto rows = [&](int32_t step) { return table_rows_name(fixture.request, 0, step); };
	const auto says_neither = [&](const ValueName &name) {
		return !on_demand_values.can_read_rows(name) && !on_demand_values.lacks_row_tokens(name);
	};
	fixture.begin_request();
	fixture.hosted_shard.restore({}, { 0 });
	CHECK(says_neither(rows(0)));  // the request itself is not here
	fixture.store_request();
	CHECK(on_demand_values.can_read_rows(rows(0)) && !on_demand_values.lacks_row_tokens(rows(0)));
	CHECK(!on_demand_values.can_read_rows(rows(1)) && on_demand_values.lacks_row_tokens(rows(1)));
	fixture.headers.store_value(token_name(fixture.request, 0), encode_token(5));
	CHECK(on_demand_values.can_read_rows(rows(1)) && on_demand_values.lacks_row_tokens(rows(2)));
	CHECK(says_neither(table_rows_name(fixture.request, 1, 0)) &&
		says_neither(table_rows_name(RequestId{ 6, 1 }, 0, 0)) &&
		says_neither(rows(fixture.lane.loaded_request()->steps.step_count())) &&
		says_neither(partial_sum_name(fixture.request, 0, head_allreduce, 1)) &&
		says_neither(token_name(fixture.request, 0)));
}

// The compute side gets a partial sum for the head once the weights are loaded and the last stage's output of the step
// is here, one at a time. When it is made, the job ends. A job that the run can no longer make is removed.
TEST(on_demand_values_starts_a_job_when_its_inputs_are_here)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	fixture.begin_request();
	fixture.store_request();
	on_demand_values.record_ask(head, 3, 100);
	on_demand_values.start_ready_jobs();
	CHECK(fixture.compute.heads.empty() && on_demand_values.has_job(head));  // no weights are loaded
	fixture.load_weights();
	on_demand_values.start_ready_jobs();
	CHECK(fixture.compute.heads.empty() && on_demand_values.has_job(head));  // its input is not here
	const std::vector<char> hidden{ 'h' };
	fixture.lane.store_value(stage_output_name(fixture.request, 1, 1), encode_stage_output({ 7 }, hidden));
	on_demand_values.start_ready_jobs();
	on_demand_values.start_ready_jobs();
	CHECK(fixture.compute.heads == std::vector<int32_t>{ 1 } && on_demand_values.has_job(head));
	const uint64_t version_before = on_demand_values.version();
	CHECK(on_demand_values.finish_head(1, 200) == head && !on_demand_values.has_job(head) &&
		on_demand_values.version() == version_before + 1);
	// an ask for a made value that is in memory keeps it for another timeout and adds no job
	const uint64_t timeout = 1000;
	fixture.lane.store_on_demand_value(head, { 'm' });
	on_demand_values.record_ask(head, 2, 450);
	CHECK(on_demand_values.all().empty() &&
		on_demand_values.take_expired(450 + timeout, timeout, fixture.verify).empty());
	CHECK(on_demand_values.take_expired(451 + timeout, timeout, fixture.verify) == std::vector<ValueName>{ head });
	fixture.lane.drop_on_demand_values({ head });
	// the node has moved to another shard: the job is removed
	on_demand_values.record_ask(head, 2, 500);
	fixture.hosted_shard.move_to_shard(1);
	on_demand_values.start_ready_jobs();
	CHECK(on_demand_values.all().empty());
}

// Table rows that lack a token are a job until the token is here. Then the job is handed over, once, to be read, and
// what was asked after it stays.
TEST(on_demand_values_hands_over_table_rows_when_their_last_token_is_here)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute);
	const ValueName rows = table_rows_name(fixture.request, 0, 1),
			next_rows = table_rows_name(fixture.request, 0, 2);
	fixture.begin_request();
	fixture.store_request();
	fixture.hosted_shard.restore({}, { 0 });
	on_demand_values.record_ask(rows, 3, 100);
	on_demand_values.record_ask(next_rows, 3, 100);
	on_demand_values.start_ready_jobs();  // nothing is computed for them
	uint64_t version = on_demand_values.version();
	CHECK(on_demand_values.take_readable_rows().empty() && on_demand_values.version() == version &&
		on_demand_values.all().size() == 2 && fixture.compute.heads.empty());
	fixture.headers.store_value(token_name(fixture.request, 0), encode_token(5));
	CHECK(on_demand_values.take_readable_rows() == std::vector<ValueName>{ rows } &&
		on_demand_values.version() == version + 1);
	CHECK(!on_demand_values.has_job(rows) && on_demand_values.has_job(next_rows) &&
		on_demand_values.take_readable_rows().empty());
}

// A job's inputs are asked of the node that asked last. An earlier one may no longer want the value.
TEST(on_demand_values_job_belongs_to_the_last_asker)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	fixture.begin_request();
	fixture.store_request();
	on_demand_values.record_ask(head, 3, 100);
	const uint64_t version_before = on_demand_values.version();
	on_demand_values.record_ask(head, 3, 150);
	CHECK(on_demand_values.all().at(head).last_asker == 3 && on_demand_values.all().at(head).last_asked_at == 150 &&
		on_demand_values.version() == version_before);
	on_demand_values.record_ask(head, 4, 200);
	CHECK(on_demand_values.all().at(head).last_asker == 4 && on_demand_values.version() == version_before + 1);
}

// A job that no node has asked for within the timeout is removed.
TEST(on_demand_values_job_expires_a_timeout_after_the_last_ask)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			rows = table_rows_name(fixture.request, 0, 1);  // of a token that does not come
	fixture.begin_request();
	fixture.store_request();
	fixture.hosted_shard.restore({}, { 0 });
	const uint64_t timeout = 1000;
	on_demand_values.record_ask(head, 3, 100);
	on_demand_values.record_ask(rows, 3, 100);
	on_demand_values.take_expired(500, timeout, fixture.verify);
	on_demand_values.take_expired(1100, timeout, fixture.verify);
	CHECK(on_demand_values.has_job(head) && on_demand_values.has_job(rows));
	on_demand_values.record_ask(head, 3, 600);
	uint64_t version_before = on_demand_values.version();
	on_demand_values.take_expired(1101, timeout, fixture.verify);
	CHECK(on_demand_values.has_job(head) && !on_demand_values.has_job(rows) &&
		on_demand_values.version() == version_before + 1);
	on_demand_values.take_expired(1600, timeout, fixture.verify);
	CHECK(on_demand_values.has_job(head));
	version_before = on_demand_values.version();
	on_demand_values.take_expired(1601, timeout, fixture.verify);
	CHECK(!on_demand_values.has_job(head) && on_demand_values.version() == version_before + 1);
}
