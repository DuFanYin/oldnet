// A lane alone, for tests. The compute side and the storage record what they are asked to do.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/formats.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/log.h"
#include "protocol/serving/request_headers.h"
#include "tests/protocol/null_storage.h"

namespace lane_fixture {

using namespace protocol;

struct Compute : ComputeSide {
	std::vector<int32_t> heads;  // the steps that compute_head was called for
	void compute_step(StepJob &&) override {}
	void compute_head(const RunId &, int32_t step, std::vector<char> &&) override { heads.push_back(step); }
	void give_allreduce_input(uint32_t, uint32_t, int32_t, uint32_t, AllreduceInput &&) override {}
	void drop_kv_cache(uint32_t) override {}
	void end_run(uint32_t) override {}
	void load_shard(int, uint32_t) override {}
};
struct Storage : tests::NullStorage {
	// What was asked to be read: table rows, with the tokens they are read by, and ranges.
	std::vector<std::pair<ValueName, std::vector<int32_t>>> rows;
	std::vector<ValueName> ranges;
	void read_range(const ValueName &range, uint64_t, size_t) override { ranges.push_back(range); }
	std::vector<std::pair<LogId, ValueName>> log_reads;
	void read_log(const LogId &id, const ValueName &name, bool) override { log_reads.emplace_back(id, name); }
	void read_table_rows(const ValueName &name, int, std::vector<int32_t> &&tokens) override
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
	HostedShard hosted_shard;
	Compute compute;
	Storage storage;
	Logs logs;
	ChangeList changes;
	RequestHeaders headers;
	Lane lane;
	const RequestId request{ 5, 1 };
	explicit OneLane(int id = 0, GroupConfig used_config = make_group_config(make_block_layout(2, 1, 5, 1)),
		Layout used_layout = make_block_layout(2, 1, 5, 1))
		: layout(std::move(used_layout)),
		  group_config(std::move(used_config)),
		  env(id, layout, group_config, Timing{}, 0),
		  hosted_shard(env),
		  headers(logs, storage, 2048, changes.new_header_values),
		  lane(env, verify, hosted_shard, compute, storage, logs, headers, changes)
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
	// The request itself arrives: a prompt of one step, and four tokens to produce.
	void put_request() { put_request(request); }
	void put_request(const RequestId &request_id)
	{
		headers.put_value(request_name(request_id), encode_request(Request{ request_id, 4, 8, { 11 } }));
	}
};

}  // namespace lane_fixture
