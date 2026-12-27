// A lane alone, for the tests of what reads one: two stages of one shard, five nodes, unless the test says; a compute
// side and a storage that note what they are asked.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/formats.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/log.h"
#include "protocol/serving/residence.h"
#include "protocol/serving/run.h"

namespace lane_fixture {

using namespace protocol;

struct Compute : ComputeSide {
	std::vector<int32_t> heads;	// the steps whose head's part it was asked for
	void compute(StepJob &&) override {}
	void head(const RunId &, int32_t step, std::vector<char> &&) override { heads.push_back(step); }
	void allreduce_in(uint32_t, uint32_t, int32_t, uint32_t, AllreduceInput &&) override {}
	void drop_kv_cache(uint32_t) override {}
	void run_over(uint32_t) override {}
	void load(int, uint32_t) override {}
};
struct Store : NodeStorage {
	std::vector<std::pair<int, int32_t>> rows;	// the stage and the step of each read of rows asked
	std::vector<Name> ranges;			// each range asked to be read
	void range_read(const Name &range, uint64_t, size_t) override { ranges.push_back(range); }
	std::vector<std::pair<LogId, Name>> log_reads;	// each value of a log asked to be read
	void log_read(const LogId &id, const Name &n, bool) override { log_reads.emplace_back(id, n); }
	void rows_read(uint32_t, int g, int32_t step, int, std::vector<int32_t> &&) override { rows.emplace_back(g, step); }
};

// node `id` (0: on stage 0; 1: on stage 1, the last), on its home shard
struct OneLane {
	const Layout layout;
	const Terms terms;
	const Env env;
	const Verifier verify{ true, {} };
	Residence res;
	Compute cmp;
	Store store;
	Logs logs;
	Changes changes;
	Headers headers;
	Lane lane;
	const RequestId r{ 5, 1 };
	explicit OneLane(int id = 0, Terms t = terms_on(block_layout(2, 1, 5, 1)), Layout l = block_layout(2, 1, 5, 1))
		: layout(std::move(l)), terms(std::move(t)), env(id, layout, terms, Timing{}, 0), res(env), headers(logs, store, 2048, changes.header),
		  lane(env, verify, res, cmp, store, logs, headers, changes)
	{
		res.moves_to(layout.home(id));
	}
	static Terms terms_on(const Layout &l)
	{
		Terms t;
		t.model = ModelShape(l.G);
		return t;
	}
	void loads()	// its shard's weights are loaded
	{
		res.load(cmp);
		res.answered(res.epoch(), true);
	}
	void begins() { begins(r); }	// the lane is told to compute r, of which the name alone is here
	void begins(const RequestId &q)
	{
		const Headers::Said said[] = { { q, 0 } };
		headers.hear(4, said, 0, [](int32_t) { return true; });
		lane.tell(q);
	}
	void has_request() { has_request(r); }	// the request itself comes: a prompt of one step, four tokens to make
	void has_request(const RequestId &q) { headers.put(request_name(q), encode_request(Request{ q, 4, 8, { 11 } })); }
};

}	// namespace lane_fixture
