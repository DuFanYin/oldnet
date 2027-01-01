// A lane alone, for tests. The compute side and the storage record what they are asked to do.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/change_list.h"
#include "protocol/base/env.h"
#include "protocol/base/formats.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/log.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/stored_objects.h"
#include "tests/protocol/null_storage.h"

namespace lane_fixture {

using namespace protocol;

struct Compute : ComputeSide {
	std::vector<int32_t> heads;  // the steps that compute_head was called for
	void compute_step(StepJob &&) override {}
	void compute_head(const RunId &, int32_t step, std::vector<char> &&) override { heads.push_back(step); }
	void give_allreduce_input(uint32_t, uint32_t, int32_t, uint8_t, AllreduceInput &&) override {}
	void add_slices(uint32_t, uint32_t, int32_t, uint8_t, int, std::vector<std::vector<char>> &&) override {}
	void drop_kv_cache(uint32_t) override {}
	void end_run(uint32_t) override {}
	void load_shard(int, uint32_t) override {}
	void drop_load() override { dropped_loads++; }
	int dropped_loads = 0;
	std::vector<ValueName> saved_snapshots, loaded_snapshots;  // what it was asked to save and to load
	void save_kv_cache(uint32_t, const ValueName &snapshot, uint64_t) override
	{
		saved_snapshots.push_back(snapshot);
	}
	void load_kv_cache(const RunId &, uint32_t, const ValueName &snapshot) override
	{
		loaded_snapshots.push_back(snapshot);
	}
};
struct Storage : tests::NullStorage {
	// What was asked to be read: table rows, with the tokens they are read by, and ranges.
	std::vector<std::pair<ValueName, std::vector<int32_t>>> rows;
	std::vector<ValueName> ranges;
	void read_range(const ValueName &range, uint64_t, size_t, Priority) override { ranges.push_back(range); }
	// The ranges asked to be written, each as the storage answers it; what was stored whole and dropped; and the
	// objects whose written ranges were dropped.
	std::vector<RangeWritten> writes;
	std::vector<ValueName> stored_objects, dropped_objects, given_up_objects;
	void write_range(const ValueName &range, uint64_t, std::vector<char> &&, uint64_t pull, Priority) override
	{
		writes.emplace_back(range, pull);
	}
	RangeWritten written(const ValueName &range) const { return tests::last_written(writes, range); }
	void record_object_stored(const ValueName &object) override { stored_objects.push_back(object); }
	void drop_object(const ValueName &object) override { dropped_objects.push_back(object); }
	void drop_written_ranges(const ValueName &object) override { given_up_objects.push_back(object); }
	RequestMark last_mark;  // the mark asked to be written last
	void write_mark(const RequestMark &mark) override { last_mark = mark; }
	// The values appended to logs, each with the priority it was given.
	std::vector<std::pair<ValueName, Priority>> appended;
	void append_log(const LogId &, const ValueName &name, SharedBytes, Priority priority) override
	{
		appended.emplace_back(name, priority);
	}
	std::vector<std::pair<LogId, ValueName>> log_reads;
	void read_log(const LogId &id, const ValueName &name, Priority) override { log_reads.emplace_back(id, name); }
	void read_table_rows(const ValueName &name, int, std::vector<int32_t> &&tokens, Priority) override
	{
		rows.emplace_back(name, std::move(tokens));
	}
};

// Node `id` on its home shard, by default of two stages of one shard each and five nodes: node 0 is on stage 0, node 1
// on stage 1, the last.
struct OneLane {
	const Layout layout;
	const GroupConfig group_config;
	const Env env;
	const Verifier verify{ true, {} };
	Compute compute;
	Storage storage;
	StoredObjects stored_objects;
	HostedShard hosted_shard;
	Logs logs;
	ChangeList changes;
	RequestHeaders headers;
	Lane lane;
	const RequestId request{ 5, 1 };
	explicit OneLane(int32_t id = 0, GroupConfig used_config = make_group_config(make_block_layout(2, 1, 5, 1)),
		Layout used_layout = make_block_layout(2, 1, 5, 1))
		: layout(std::move(used_layout)),
		  group_config(std::move(used_config)),
		  env(id, layout, group_config, Timing{}, 0, Duration{}),
		  stored_objects(env, storage),
		  hosted_shard(env, stored_objects),
		  headers(logs, storage, 2048, changes.new_header_values),
		  lane(env, verify, hosted_shard, compute, storage, logs, headers, stored_objects, changes)
	{
		hosted_shard.move_to_shard(layout.home_shard(id));
	}
	static GroupConfig make_group_config(const Layout &layout)
	{
		GroupConfig group_config;
		group_config.model = ModelShape(layout.G);
		return group_config;
	}
	void load_weights()
	{
		hosted_shard.start_load(compute);
		hosted_shard.finish_load(hosted_shard.load_epoch());
	}
	// The lane is told to compute `request`. Only the name of the request is here.
	void begin_request() { begin_request(request); }
	void begin_request(const RequestId &request_id)
	{
		const RequestReport reports[] = { { request_id, 0 } };
		headers.merge_reports(4, reports, 0, true, [](int32_t) { return true; });
		lane.switch_request(request_id);
	}
	// The request itself arrives and its mark is written: a prompt of one step, and four tokens to produce.
	void put_request() { put_request(request); }
	void put_request(const RequestId &request_id)
	{
		headers.put_value(request_name(request_id), encode_request(Request{ request_id, 4, 8, { 11 } }));
		headers.record_mark_written(storage.last_mark);
	}
};

// ---- a lane of a group that takes snapshots

constexpr int snapshot_every = 2;
constexpr uint64_t snapshot_bytes = 600 * 1024;  // two ranges

// Two stages of two shards and eight nodes, each storing two shards: node 0 is at home on shard 0 and stores shard 1
// too.
inline Layout two_by_two() { return make_block_layout(2, 2, 8, 2); }

// A snapshot after every second step.
inline GroupConfig with_snapshots(const Layout &layout)
{
	GroupConfig group_config = OneLane::make_group_config(layout);
	group_config.snapshot_every = snapshot_every;
	for (ModelShape::StageShape &stage_shape : group_config.model.stages)
		stage_shape.snapshot_bytes = snapshot_bytes;
	return group_config;
}

// The steps of the snapshots that the storage holds of a request on a shard, ascending.
inline std::vector<int32_t> held_snapshot_steps(
	const StoredObjects &stored_objects, const RequestId &request, int32_t shard)
{
	std::vector<int32_t> steps;
	for (const StoredObjects::HeldSnapshot &held : stored_objects.held_snapshots_of(request, shard))
		steps.push_back(held.object.step);
	return steps;
}

// A node, by default node 0 of two_by_two, with a request of a prompt of one step and eight tokens to produce in its
// lane, and its weights loaded.
struct SnapshotLane : OneLane {
	SnapshotLane()
		: SnapshotLane(0, with_snapshots(two_by_two()), two_by_two())
	{
	}
	SnapshotLane(int32_t id, const GroupConfig &used_config, const Layout &used_layout)
		: OneLane(id, used_config, used_layout)
	{
		stored_objects.restore(layout.assigned_shards(id), {});
		begin_request();
		headers.put_value(request_name(request), encode_request(Request{ request, 8, 8, { 11 } }));
		headers.record_mark_written(storage.last_mark);
		load_weights();
	}
	SharedBytes bytes = share(std::vector<char>(8, char{ 1 }));
	void log_output(int32_t step)
	{
		logs.put(LogId{ request, 0 }, stage_output_name(request, 0, step), bytes, storage);
	}
	void log_partial_sum(int32_t shard, int32_t step)
	{
		logs.put(
			LogId{ request, 0 }, partial_sum_name(request, shard, handoff_allreduce, step), bytes, storage);
	}
	void put_tokens_through(int32_t step)
	{
		for (int32_t at = 0; at <= step; at++)
			headers.put_value(token_name(request, at), encode_token(7));
	}
	void advance()
	{
		while (lane.run()->advance()) {
		}
	}
	ValueName snapshot(int32_t shard, int32_t step, int32_t range = 0) const
	{
		return snapshot_name(request, shard, step, range);
	}
};

}  // namespace lane_fixture
