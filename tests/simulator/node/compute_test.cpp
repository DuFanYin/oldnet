// Tests of the made-up compute side (simulator/node/compute.h): a step's time, as the profile gives it, with the head's
// rows beside the other shards', and what the stage hands on given before the step's end.
#include <memory>
#include <print>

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
	CHECK(m.ms_of(0, 8, { .reads = 2 }) == 266 && m.ms_of(0, 8, { .reads = 2, .ops = 3 }) == 200 + 3 * 66);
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

// a stage gives what it hands on once that is made, and computes its partial sum of the handoff after it: the next stage
// has the one while the other is computed, so a token is sooner, by no more than what is left to compute. One shard a
// stage has no handoff, and nothing is left
TEST(handed_on_before_the_step_ends)
{
	const auto token_ms = [](int P, double tail_ms) {
		SimulateOptions o;
		o.G = 2;
		o.P = P;
		o.n_gen = 9;
		o.config.model.stage_tail_ms = { tail_ms, 0 };
		const auto sim = build(o, 1);
		sim->run_until(s_ns(60), [&] { return sim->requester_of(1) && sim->requester_of(1)->done(); });
		CHECK(sim->requester_of(1) && sim->requester_of(1)->done());
		return (double)sim->env.queue.now / 9 / 1e6;
	};
	const double sooner = token_ms(2, 0) - token_ms(2, 40);
	std::println("a token is {:.1f} ms sooner of 40", sooner);
	CHECK(sooner > 1 && sooner <= 40);
	CHECK(token_ms(1, 40) == token_ms(1, 0));
}
