// Tests of the made-up compute side (simulator/node/compute.h): a step's time, as the profile gives it, with the head's rows
// beside the other shards'.
#include <memory>

#include "simulator/run/build.h"
#include "tests/check.h"

using namespace protocol;
using namespace simulator;

// a step's time on a stage: its weights read, its ops beyond that and each token more, as the profile gives them; and the
// last stage's rows of the head computed beside the other shards', not before them: with rows of 200 ms a token takes 200 ms
// more than with none, not 400
TEST(step_time_by_tokens)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 2;
	FakeModel &m = o.config.model;
	CHECK(m.ms_of(0) == 260 && m.ms_of(1, 8) == 260 + 7 * 13);
	m.stage_ms = { 100, 80 };
	m.stage_ops_ms = { 10, 5 };
	m.stage_token_ms = { 8, 7 };
	CHECK(m.ms_of(0) == 110 && m.ms_of(0, 8) == 166 && m.ms_of(1, 2) == 92);
	auto total = [&](double head_ms) {
		SimulateOptions x = o;
		x.config.model.head_ms = head_ms;
		x.n_gen = 9;
		const auto sim = build(x, 1);
		sim->run_until(s_ns(60), [&] { return sim->requester_of(1) && sim->requester_of(1)->done(); });
		return (double)sim->env.queue.now / 1e6;
	};
	const double more = (total(200) - total(0)) / 9;
	CHECK(more > 190 && more < 230);
}
