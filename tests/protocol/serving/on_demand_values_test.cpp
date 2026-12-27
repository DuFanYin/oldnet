// Tests of OnDemandValues: what a lane's run makes when another node asks.
#include "protocol/serving/on_demand_values.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

// Only two kinds of value become jobs: the current shard's partial sum for the head's all-reduce, at a stage before the
// last, and table rows of tables in the storage. No job is added before the request itself is here.
TEST(on_demand_values_adds_jobs_only_for_values_the_run_makes_when_asked)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute, fixture.store);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			rows = table_rows_name(fixture.request, 0, 0);
	fixture.begin_request();
	on_demand_values.record_ask(head, 3, 100);
	CHECK(!on_demand_values.can_produce(head) && !on_demand_values.has_job(head) &&
		on_demand_values.version() == 0);
	fixture.store_request();
	CHECK(fixture.lane.loaded_request() != nullptr);
	CHECK(on_demand_values.can_produce(head) &&
		!on_demand_values.can_produce(partial_sum_name(fixture.request, 1, head_allreduce, 1)) &&
		!on_demand_values.can_produce(partial_sum_name(fixture.request, 0, 0, 1)) &&
		!on_demand_values.can_produce(rows));
	fixture.hosted_shard.restore({}, { 0 });
	CHECK(on_demand_values.can_produce(rows) &&
		!on_demand_values.can_produce(table_rows_name(fixture.request, 1, 0)));
	on_demand_values.record_ask(head, 3, 100);
	CHECK(on_demand_values.has_job(head) && on_demand_values.version() == 1 &&
		on_demand_values.all().at(head).last_asker == 3 &&
		on_demand_values.asked_head_steps() == std::vector<int32_t>{ 1 });
	on_demand_values.record_ask(head, 2, 200);  // the same job, now of the node that asked last
	CHECK(on_demand_values.version() == 2 && on_demand_values.all().at(head).last_asked_at == 200 &&
		on_demand_values.all().at(head).last_asker == 2);
	on_demand_values.record_ask(sum_name(fixture.request, 0, 0, 1), 3, 100);
	CHECK(on_demand_values.all().size() == 1);
	CHECK(on_demand_values.inputs_of(head) == std::vector<ValueName>{ stage_output_name(fixture.request, 1, 1) } &&
		on_demand_values.inputs_of(rows).empty());
}

// Where a value comes from: the storage reads table rows whose tokens are here; the partial sum for the head, and table
// rows with a missing token, are made from inputs; the run makes nothing else.
TEST(on_demand_values_tells_where_an_asked_value_comes_from)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute, fixture.store);
	const ValueName rows = table_rows_name(fixture.request, 0, 0),
			head = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	fixture.begin_request();
	fixture.hosted_shard.restore({}, { 0 });
	CHECK(on_demand_values.source_of(rows) == OnDemandValues::Source::none);
	fixture.store_request();
	CHECK(on_demand_values.source_of(rows) == OnDemandValues::Source::from_storage &&
		on_demand_values.source_of(head) == OnDemandValues::Source::from_inputs &&
		on_demand_values.source_of(table_rows_name(fixture.request, 0, 2)) ==
			OnDemandValues::Source::from_inputs);
	CHECK(on_demand_values.source_of(table_rows_name(fixture.request, 1, 0)) == OnDemandValues::Source::none &&
		on_demand_values.source_of(stage_output_name(fixture.request, 0, 3)) == OnDemandValues::Source::none);
}

// The compute side gets a partial sum for the head once the weights are loaded and the last stage's output of the step
// is here, one at a time. The storage reads table rows. When the value is made, the job ends.
TEST(on_demand_values_starts_a_job_when_its_inputs_are_here)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute, fixture.store);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			rows = table_rows_name(fixture.request, 0, 0);
	fixture.begin_request();
	fixture.store_request();
	fixture.hosted_shard.restore({}, { 0 });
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
	on_demand_values.record_ask(rows, 2, 300);
	on_demand_values.start_ready_jobs();
	on_demand_values.start_ready_jobs();
	CHECK(fixture.store.rows == (std::vector<std::pair<int, int32_t>>{ { 0, 0 } }) &&
		on_demand_values.all().at(rows).is_reading);
	on_demand_values.finish_job(rows, 420);
	CHECK(on_demand_values.all().empty());
	// an ask for a made value that is in memory keeps it for another timeout and adds no job
	const uint64_t timeout = 1000;
	fixture.lane.store_on_demand_value(rows, { 'r' });
	on_demand_values.record_ask(rows, 2, 450);
	CHECK(on_demand_values.all().empty() &&
		on_demand_values.take_expired(450 + timeout, timeout, fixture.verify) ==
			std::vector<ValueName>{ head });
	CHECK(on_demand_values.take_expired(451 + timeout, timeout, fixture.verify) == std::vector<ValueName>{ rows });
	fixture.lane.drop_on_demand_values({ rows });
	// a job that the run can no longer make is removed: the storage no longer holds the tables
	on_demand_values.record_ask(rows, 2, 500);
	fixture.hosted_shard.restore({}, {});
	on_demand_values.start_ready_jobs();
	CHECK(on_demand_values.all().empty());
}

// A job's inputs are asked of the node that asked last. An earlier one may no longer want the value.
TEST(on_demand_values_job_belongs_to_the_last_asker)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute, fixture.store);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	fixture.begin_request();
	fixture.store_request();
	fixture.hosted_shard.restore({}, { 0 });
	on_demand_values.record_ask(head, 3, 100);
	const uint64_t version_before = on_demand_values.version();
	on_demand_values.record_ask(head, 3, 150);
	CHECK(on_demand_values.all().at(head).last_asker == 3 && on_demand_values.all().at(head).last_asked_at == 150 &&
		on_demand_values.version() == version_before);
	on_demand_values.record_ask(head, 4, 200);
	CHECK(on_demand_values.all().at(head).last_asker == 4 && on_demand_values.version() == version_before + 1);
}

// A job that no node has asked for within the timeout is removed, unless the storage is reading it.
TEST(on_demand_values_job_expires_a_timeout_after_the_last_ask)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute, fixture.store);
	const ValueName head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			rows = table_rows_name(fixture.request, 0, 0);
	fixture.begin_request();
	fixture.store_request();
	fixture.hosted_shard.restore({}, { 0 });
	const uint64_t timeout = 1000;
	on_demand_values.record_ask(head, 3, 100);
	on_demand_values.record_ask(rows, 3, 100);
	on_demand_values.start_ready_jobs();  // the storage reads the rows
	on_demand_values.take_expired(500, timeout, fixture.verify);
	on_demand_values.take_expired(1100, timeout, fixture.verify);
	CHECK(on_demand_values.has_job(head) && on_demand_values.has_job(rows));
	on_demand_values.record_ask(head, 3, 600);
	on_demand_values.take_expired(1101, timeout, fixture.verify);
	on_demand_values.take_expired(1600, timeout, fixture.verify);
	CHECK(on_demand_values.has_job(head));
	const uint64_t version_before = on_demand_values.version();
	on_demand_values.take_expired(1601, timeout, fixture.verify);
	CHECK(!on_demand_values.has_job(head) && on_demand_values.has_job(rows) &&
		on_demand_values.version() == version_before + 1);
	on_demand_values.take_expired(5000, timeout, fixture.verify);
	CHECK(on_demand_values.has_job(rows));
}

// The lane's own next step lacks table rows that the storage can read: this becomes a job with the node itself as the
// asker. None is added if the storage does not hold the tables, or if the job is there already.
TEST(on_demand_values_adds_a_job_for_the_lanes_own_missing_table_rows)
{
	OneLane fixture;
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute, fixture.store);
	const ValueName rows = table_rows_name(fixture.request, 0, 0);
	fixture.begin_request();
	fixture.store_request();
	CHECK(!on_demand_values.start_own_rows_job(rows, 100) && !on_demand_values.has_job(rows));
	fixture.hosted_shard.restore({}, { 0 });
	CHECK(on_demand_values.start_own_rows_job(rows, 100) && on_demand_values.has_job(rows) &&
		on_demand_values.all().at(rows).last_asker == fixture.env.id && on_demand_values.version() == 1);
	CHECK(!on_demand_values.start_own_rows_job(rows, 200) && on_demand_values.version() == 1 &&
		on_demand_values.all().at(rows).last_asked_at == 100);
}
