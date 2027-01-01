// Tests of RecoveryPace (simulator/oracle/recovery_pace.h) on the small layout: 3 stages of 3 shards, 22 nodes, and
// three shards in each storage. Some are whole runs (TimedRun). In the others no event runs and the test sets what is
// true (HandSetCluster), so that the times are exact.
#include <algorithm>
#include <cmath>
#include <format>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "protocol/base/graph.h"
#include "protocol/serving/log.h"
#include "simulator/oracle/oracle.h"
#include "simulator/oracle/recovery_pace.h"
#include "simulator/oracle/recovery_rates.h"
#include "simulator/oracle/step_schedule.h"
#include "simulator/run/build.h"
#include "simulator/run/run_rates.h"
#include "tests/simulator/harness.h"
#include "tests/simulator/oracle/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// For how long at most a run is watched, and with rates how much faster than the real ones.
struct WatchOptions {
	double seconds = 150;
	double links_faster = 1;  // of the links and the storages
	double steps_faster = 1;  // of a step
};

// A run until its requests are done or its time is up.
struct TimedRun {
	std::unique_ptr<SimulatedCluster> sim;
	RecoveryRates rates;  // the real ones
	Oracle oracle;

	explicit TimedRun(const SimulateOptions &options, const WatchOptions &watching = {})
		: sim(build(options, options.seed)),
		  rates(rates_of(RunFacts(options))),
		  oracle(*sim, recovery_bound_of(RunFacts(options), rates), taken_to_be(rates, watching))
	{
		sim->watcher = &oracle;
		sim->run_until(Time::from_s(watching.seconds), [&] {
			for (int request = 1; request <= options.requests; request++)
				if (!sim->process_of_request(common::narrow<uint32_t>(request))->has_all_tokens())
					return false;
			return true;
		});
		oracle.pace.on_run_end();
	}
	static RecoveryRates taken_to_be(RecoveryRates rates, const WatchOptions &watching)
	{
		rates.uplink_bytes_per_s *= watching.links_faster;
		rates.downlink_bytes_per_s *= watching.links_faster;
		// An answer comes that much sooner too, and with it a provider lets go of the ranges it holds.
		rates.first_answer_s /= watching.links_faster;
		rates.tick_s /= watching.links_faster;
		for (RecoveryRates::Storage &storage : rates.storage_by_device_kind)
			storage.bytes_per_s *= watching.links_faster;
		for (RecoveryRates::Step *step : { &rates.token_step, &rates.chunk_step }) {
			step->head_waits_s /= watching.steps_faster;
			for (double &head_s : step->head_s)
				head_s /= watching.steps_faster;
			for (RecoveryRates::Step::Stage &stage : step->stages) {
				for (common::IndexedVector<double> *by_kind : { &stage.compute_s, &stage.replay_s })
					for (double &of_kind_s : *by_kind)
						of_kind_s /= watching.steps_faster;
				for (double *part_s : { &stage.wait_for_others_s, &stage.log_s })
					*part_s /= watching.steps_faster;
			}
		}
		return rates;
	}

	std::vector<MeasuredPart> measured(RecoveryPart part) const { return parts_of(oracle.pace, part); }
	std::string str() const { return simulator::str(oracle.pace); }
	// One slow part is reported with all of these words.
	bool reports_slow(const std::vector<std::string> &words) const
	{
		return std::ranges::any_of(find_slow_parts(oracle.pace), [&](const std::string &said) {
			return std::ranges::all_of(words, [&](const std::string &word) { return said.contains(word); });
		});
	}
};

}  // namespace

// ---- whole runs

// Shard 4 loses its nodes, and the other two shards of its stage all but one. A node of another stage moves there and
// pulls the weights from the two nodes left that have them (12 and 14): 32.7 MB at 5 MB/s. If links and storages are
// taken to be ten times as fast, only the pull is slow. The run still passes: what a pull is due is an average, and one
// run is not judged by it.
TEST(recovery_pace_times_each_part_of_a_recovery)
{
	const SimulateOptions options = with({ "kill:3-5,13,21@10" });
	const TimedRun run(options);
	for (RecoveryPart part : { RecoveryPart::replaced, RecoveryPart::pulled, RecoveryPart::loaded,
		     RecoveryPart::caught_up, RecoveryPart::resumed, RecoveryPart::core_steady,
		     RecoveryPart::core_steady_share, RecoveryPart::core_recovery })
		CHECK_EQ(run.measured(part).size(), 1, std::format("{}: {}", name_of(part), run.str()));
	CHECK(find_slow_parts(run.oracle.pace).empty(), run.str());
	const MeasuredPart replaced = run.measured(RecoveryPart::replaced)[0];
	const MeasuredPart pulled = run.measured(RecoveryPart::pulled)[0];
	CHECK(pulled.shard == 4 && pulled.node == replaced.node, run.str());
	CHECK(pulled.expected_s > 6 && pulled.expected_s < 7, run.str());
	// The failure timeout; twice the time in which news reaches 22 nodes, 3.94 gossip intervals of 0.25 s with a
	// one-way delay each; and an answer.
	CHECK(is_near(replaced.expected_s, 4 + 2 * 3.942 * 0.274 + run.rates.first_answer_s, 0.01), run.str());
	CHECK(replaced.ratio_to_expected() < 1, run.str());

	// It counts from when another node runs again, two seconds later, as that may be the one to move.
	const TimedRun back(with({ "kill:3-5,13,21@10", "restart:0@10-12" }));
	const std::vector<MeasuredPart> later = back.measured(RecoveryPart::replaced);
	CHECK(later.size() == 1 && later[0].ratio_to_expected() < 1, back.str());
	CHECK(is_near(later[0].expected_s, replaced.expected_s + 2, 0.1), back.str());

	const TimedRun fast(options, { .links_faster = 10 });
	CHECK_EQ(find_slow_parts(fast.oracle.pace).size(), 1, fast.str());
	CHECK(fast.reports_slow({ "on shard 4, pulled its weights in" }), fast.str());
	CHECK(fast.oracle.verify().problems.empty(), fast.str());
}

// Both nodes of a shard are killed, and the log is replayed on a third. If a replayed step is taken to be four times as
// fast, which is as a replay four times slower than it should be, the catch-up is slow.
TEST(recovery_pace_reports_a_replay_four_times_slower_than_due)
{
	const SimulateOptions options = with({ "kill:4,13@10" });
	const TimedRun run(options);
	const std::vector<MeasuredPart> caught_up = run.measured(RecoveryPart::caught_up);
	CHECK(caught_up.size() == 1 && caught_up[0].ratio_to_expected() > 0.8 && caught_up[0].ratio_to_expected() < 1.2,
		run.str());
	const TimedRun slow(options, { .steps_faster = 4 });
	CHECK(slow.reports_slow({ "caught up last", "(caught-up)" }), slow.str());
}

// Node 4 is alone on its shard and does not catch up. It was due to make the eleven steps of its log again in 2.75 s,
// and may take 1.5 times that. Where links have outages, the time that one of them may take is allowed beside the
// ratio.
TEST(recovery_pace_allows_a_catch_up_one_long_outage)
{
	for (const double outage_s : { 0, 5 }) {
		RecoveryRates rates = round_rates();
		rates.longest_outage_s = outage_s;
		HandSetCluster cluster(rates);
		cluster.kill({ 13 });
		cluster.pass(1);
		cluster.reach_step(cluster.truth.connected_nodes(), 10);
		cluster.restart(4);
		cluster.log_through({ 4 }, 10);
		cluster.finish_loading(4);
		cluster.pass(9);
		CHECK_EQ(find_slow_parts(cluster.pace).empty(), outage_s > 0, cluster.str());
		cluster.pass(5);
		CHECK(cluster.only_slow_is("(caught-up)"), cluster.str());
	}
}

// Node 13 is stopped and runs again between two looks. Its shard waited for it, so the steps count from the next look.
TEST(recovery_pace_counts_a_node_that_was_stopped_for_less_than_a_second)
{
	HandSetCluster cluster;
	cluster.reach_step(cluster.truth.connected_nodes(), 0);
	for (int32_t step = 1; step <= 5; step++) {
		cluster.pass(1);
		cluster.reach_step(cluster.truth.connected_nodes(), step);
	}
	cluster.sim->env.queue.now += Duration::from_ms(200);
	cluster.sim->stop(13);
	cluster.sim->env.queue.now += Duration::from_ms(600);
	cluster.sim->resume(13);
	cluster.sim->env.queue.now += Duration::from_ms(200);
	CHECK(cluster.measured(RecoveryPart::steady).empty(), cluster.str());
	cluster.look();
	CHECK(cluster.measured_once(RecoveryPart::steady, 5, 5 * 3), cluster.str());
}

// All six nodes of a shard are killed, and one node moves there. Alone, it is asked for its values by five nodes of
// each other shard. It gives them first to the ones that the step waits for, so the step is due no later.
TEST(recovery_pace_allows_a_step_no_more_time_when_one_node_sends_for_its_shard)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 2;
	options.replication = 5;
	options.extra_nodes = 2;
	options.shards_per_node = 3;
	options.n_gen = 40;
	options.faults = { "kill:1,5,9,13,17,21@10" };
	const TimedRun run(options);
	const RecoveryRates::Step &step = run.rates.token_step;
	const common::IndexedVector<int> nominal = { 0, 0 };
	const double expected_s = step.all_stages_s(nominal) + step.stages[0].log_s;
	const std::vector<MeasuredPart> resumed = run.measured(RecoveryPart::resumed);
	CHECK(resumed.size() == 1 && is_near(resumed[0].expected_s, expected_s),
		std::format("{:.4f}: {}", expected_s, run.str()));
	CHECK(find_slow_parts(run.oracle.pace).empty(), run.str());
}

// If a node is lost and its shard has another, the steady steps are cut in two, and the wait until the node is missed
// belongs to neither.
TEST(recovery_pace_times_steady_steps_when_no_shard_is_lost)
{
	const TimedRun without_faults(with({}));
	const std::vector<MeasuredPart> steady = without_faults.measured(RecoveryPart::steady);
	CHECK(steady.size() == 1 && steady[0].ratio_to_expected() > 0.9 && steady[0].ratio_to_expected() < 1.1,
		without_faults.str());
	const std::vector<MeasuredPart> core = without_faults.measured(RecoveryPart::core_steady);
	CHECK(core.size() == 1 && core[0].ratio_to_expected() < 1.3, without_faults.str());
	CHECK_EQ(without_faults.measured(RecoveryPart::prompt).size(), 1, without_faults.str());
	CHECK_EQ(without_faults.measured(RecoveryPart::core_steady_share).size(), 1, without_faults.str());
	CHECK_EQ(without_faults.oracle.pace.measured_parts().size(), 4, without_faults.str());

	const TimedRun one_lost(with({ "kill:4@15" }));
	CHECK(one_lost.measured(RecoveryPart::steady).size() == 2 &&
			one_lost.measured(RecoveryPart::steady)[1].ratio_to_expected() < 1.1,
		one_lost.str());
	CHECK(one_lost.measured(RecoveryPart::replaced).empty() && one_lost.measured(RecoveryPart::loaded).empty(),
		one_lost.str());
}

// A prompt of 32 chunks. The first is due when it has gone through every stage, and each further one after a step on
// the slowest stage. The request comes to the nodes in five ways. If a step is taken to be twice as fast, which is as a
// prompt read at half the pace, the prompt is slow, and the run passes all the same.
TEST(recovery_pace_times_the_steps_of_a_prompt_from_the_requests_start)
{
	SimulateOptions options = with({});
	options.prompt = 256;
	const TimedRun run(options);
	const RecoveryRates::Step &step = run.rates.chunk_step;
	const common::IndexedVector<int> nominal = { 0, 0, 0 };
	const double expected_s = 2.5 * run.rates.first_answer_s + step.all_stages_s(nominal) +
		31 * step.made_again_s(step.slowest_stage(nominal), nominal);
	const std::vector<MeasuredPart> prompt = run.measured(RecoveryPart::prompt);
	CHECK(prompt.size() == 1 && is_near(prompt[0].expected_s, expected_s), run.str());
	CHECK(prompt[0].ratio_to_expected() > 0.9 && prompt[0].ratio_to_expected() < 1.1, run.str());
	CHECK(find_slow_parts(run.oracle.pace).empty(), run.str());

	const TimedRun slow(options, { .steps_faster = 2 });
	CHECK(slow.reports_slow({ "request 1: read its prompt in", "(prompt)" }), slow.str());
	CHECK(slow.oracle.verify().problems.empty(), slow.str());
}

// The same, and the first of two nodes of a shard is killed as the prompt is read: the chunks that were begun by then
// may wait until it is missed, and the later ones are due as before. If both are killed, all chunks after the catch-up
// are. If the first nodes of a stage are gone long before the request, the prompt is due as if they were there, but for
// the time in which the requester asks each of them in turn.
TEST(recovery_pace_times_the_steps_of_a_prompt_beside_failures)
{
	SimulateOptions options = with({ "kill:4@14" });
	options.prompt = 256;
	const auto is_as_due = [](const std::vector<MeasuredPart> &prompt) {
		return prompt.size() == 1 && prompt[0].ratio_to_expected() > 0.7 &&
			prompt[0].ratio_to_expected() < 1.15;
	};
	const TimedRun one_lost(options);
	CHECK(is_as_due({ one_lost.measured(RecoveryPart::prompt).back() }), one_lost.str());
	CHECK_EQ(one_lost.measured(RecoveryPart::prompt).size(), 2, one_lost.str());
	CHECK(find_slow_parts(one_lost.oracle.pace).empty(), one_lost.str());

	options.faults = { "kill:4,13@14" };
	const TimedRun shard_lost(options);
	CHECK(is_as_due({ shard_lost.measured(RecoveryPart::prompt).back() }), shard_lost.str());
	CHECK_EQ(shard_lost.measured(RecoveryPart::prompt).size(), 2, shard_lost.str());
	CHECK(find_slow_parts(shard_lost.oracle.pace).empty(), shard_lost.str());

	options.faults = {};
	options.first_start_s = 10;
	const TimedRun before(options);
	options.faults = { "kill:0-2@2" };
	const TimedRun gone_before(options);
	const std::vector<MeasuredPart> prompt = gone_before.measured(RecoveryPart::prompt);
	CHECK(prompt.size() == 1 && prompt[0].ratio_to_expected() > 0.9 && prompt[0].ratio_to_expected() < 1.1,
		gone_before.str());
	CHECK(is_near(prompt[0].expected_s - before.measured(RecoveryPart::prompt)[0].expected_s,
		      3 * 4 * gone_before.rates.first_answer_s),
		before.str() + gone_before.str());
}

// One slow node on a shard delays nobody: the other node's values are there first. If both are slow, their stage takes
// three times as long to compute, and so do their rows of the head.
TEST(recovery_pace_allows_steps_more_time_only_when_a_whole_shard_is_slow)
{
	struct Slow {
		std::vector<int> nodes;
		common::IndexedVector<int> by_stage;  // the kind that sets its pace (1: the slow kind)
	};
	const TimedRun without_faults(with({}));
	const std::vector<MeasuredPart> before = without_faults.measured(RecoveryPart::steady);
	CHECK_EQ(before.size(), 1, without_faults.str());
	for (const Slow &slow : { Slow{ .nodes = { 4 }, .by_stage = { 0, 0, 0 } },
		     Slow{ .nodes = { 4, 13 }, .by_stage = { 0, 1, 0 } } }) {
		SimulateOptions options = with({});
		options.slow_nodes = slow.nodes;
		const TimedRun run(options);
		const RecoveryRates::Step &step = run.rates.token_step;
		const double longer_s = step.all_stages_s(slow.by_stage) - step.all_stages_s({ 0, 0, 0 });
		const std::vector<MeasuredPart> steady = run.measured(RecoveryPart::steady);
		const std::string text =
			std::format("{:.4f} s a step: {}{}", longer_s, without_faults.str(), run.str());
		CHECK(steady.size() == 1 && is_near(steady[0].expected_s - before[0].expected_s, 39 * longer_s, 1e-6),
			text);
		CHECK(steady[0].ratio_to_expected() > 0.9 && steady[0].ratio_to_expected() < 1.1, text);
	}
}

// The node that moves to shard 4 has a storage half as fast as the others', and is due to load its shard in twice the
// time. Of which kind the other nodes are makes no difference.
TEST(recovery_pace_times_a_load_by_the_nodes_own_storage)
{
	const TimedRun alike(with({ "kill:4,13@10" }));
	const std::vector<MeasuredPart> before = alike.measured(RecoveryPart::loaded);
	CHECK_EQ(before.size(), 1, alike.str());
	const auto one_kind_older = [&](bool is_its_own) {  // of the old kind is that node, or every other one
		std::string nodes;
		for (int node = 0; node < 22; node++)
			if ((node == before[0].node) == is_its_own)
				nodes += (nodes.empty() ? "" : ",") + std::to_string(node);
		SimulateOptions options = with({ "kill:4,13@10" });
		options.kinds = { "old:" + nodes + ":storage-mbs=10,storage-ms=1" };
		return options;
	};
	for (const bool is_its_own : { true, false }) {
		const TimedRun run(one_kind_older(is_its_own));
		const std::vector<MeasuredPart> loaded = run.measured(RecoveryPart::loaded);
		CHECK(loaded.size() == 1 && loaded[0].node == before[0].node, run.str());
		CHECK(is_near(loaded[0].expected_s / before[0].expected_s, is_its_own ? 2 : 1, 0.03), run.str());
		CHECK(loaded[0].ratio_to_expected() < 1.1, run.str());
	}
}

// If memory is half as fast, a step's weights take twice as long to read. Its other work, and each further token, take
// the same time. The plan's conditions and the oracle's rates agree on that.
TEST(recovery_pace_allows_a_slower_memory_only_its_longer_reads)
{
	SimulateOptions options = with({});
	options.config.model.stage_read_ms = { 200, 200, 200 };
	options.config.model.stage_ops_ms = { 60, 60, 60 };
	SimulateOptions slower = options;
	slower.kinds = { "old:0-21:mem-gbs=0.25" };
	const TimedRun nominal(options);
	const TimedRun run(slower);
	const auto is_same = [](double a, double b) { return is_near(a, b, 1e-6); };
	const RecoveryRates &rates = run.rates;
	const common::IndexedVector<double> &token_s = rates.token_step.stages[0].compute_s;
	const common::IndexedVector<double> &chunk_s = rates.chunk_step.stages[0].compute_s;
	CHECK(is_same(token_s[0], 0.26));
	CHECK(is_same(token_s[1], 0.46));
	CHECK(is_same(rates.token_step.head_s[1], 2 * rates.token_step.head_s[0]));
	CHECK(is_same(chunk_s[1] - chunk_s[0], 0.2));
	const auto planned_step_s = [&](const SimulateOptions &run_options) {
		return RunFacts(run_options).conditions.step_s;
	};
	CHECK(is_same(planned_step_s(slower) - planned_step_s(options), 0.2));

	const std::vector<MeasuredPart> before = nominal.measured(RecoveryPart::steady);
	const std::vector<MeasuredPart> steady = run.measured(RecoveryPart::steady);
	CHECK(before.size() == 1 && steady.size() == 1, run.str());
	CHECK(is_same(steady[0].expected_s - before[0].expected_s, 39 * (3 * 0.2 + 0.012)), nominal.str() + run.str());
	CHECK(is_near(steady[0].ratio_to_expected(), before[0].ratio_to_expected(), 0.05), nominal.str() + run.str());
}

// A node's storage was wiped and takes its three shards in again, while the request goes on with the other node on its
// shard. What its core does then counts for the recovery, not for the request.
TEST(recovery_pace_times_a_refill_beside_a_request)
{
	const SimulateOptions options = with({ "wipe:4@10-11" });
	const TimedRun run(options, { .seconds = 300 });
	const std::vector<MeasuredPart> steady_core = run.measured(RecoveryPart::core_steady);
	CHECK(steady_core.size() == 1 && steady_core[0].node != 4 && steady_core[0].ratio_to_expected() < 1.3,
		run.str());
	const std::vector<MeasuredPart> recovery_core = run.measured(RecoveryPart::core_recovery);
	CHECK(recovery_core.size() == 1 && recovery_core[0].node == 4 &&
			recovery_core[0].expected_s > 4 * steady_core[0].expected_s &&
			recovery_core[0].ratio_to_expected() < 1.3,
		run.str());

	const RecoveryRates &rates = run.rates;
	// With its downlink full all the time.
	const double least_s = 3 * rates.shard_bytes /
		std::min(rates.downlink_bytes_per_s, rates.storage_by_device_kind[0].bytes_per_s);
	const std::vector<MeasuredPart> refilled = run.measured(RecoveryPart::refilled);
	const std::string text = std::format("{:.2f}: {}", least_s, run.str());
	CHECK(refilled.size() == 1 && refilled[0].node == 4 && refilled[0].expected_s > least_s, text);
	CHECK(refilled[0].ratio_to_expected() > 0.5 && refilled[0].ratio_to_expected() < 1.5, text);
	CHECK(find_slow_parts(run.oracle.pace).empty(), run.str());

	const TimedRun fast(options, { .seconds = 300, .links_faster = 3 });
	CHECK(fast.reports_slow({ "node 4", "(refilled)" }), fast.str());
}

// The same node is killed two seconds later, or stopped for longer than the weights take. The stopped node is timed
// anew when it runs again, for what it lacks then.
TEST(recovery_pace_drops_a_refill_when_its_node_fails_or_is_stopped)
{
	const auto describe_run = [](const TimedRun &run) {
		std::string all = run.str();
		for (const std::string &slow : find_slow_parts(run.oracle.pace))
			all += slow + "; ";
		return all;
	};
	const TimedRun killed(with({ "wipe:4@10-11", "kill:4@13" }), { .seconds = 300 });
	CHECK(killed.measured(RecoveryPart::refilled).empty() && find_slow_parts(killed.oracle.pace).empty(),
		describe_run(killed));

	SimulateOptions options = with({ "wipe:4@10-11", "stop:4@13-43" });
	options.n_gen = 80;
	const TimedRun stopped(options, { .seconds = 300 });
	const std::vector<MeasuredPart> refilled = stopped.measured(RecoveryPart::refilled);
	CHECK(refilled.size() == 1 && refilled[0].node == 4 && refilled[0].took_s < 30, describe_run(stopped));
	CHECK(find_slow_parts(stopped.oracle.pace).empty(), describe_run(stopped));
}

// Storages of 0.2 MB/s take 2.4 s for a turn of a copy, which is longer than a step, and the logs of two steps are
// written after each turn. If every storage with the tables gives copies, each step's table rows wait for a turn.
TEST(recovery_pace_allows_steps_more_time_while_a_slow_storage_is_refilled)
{
	struct Filled {
		std::vector<std::string> faults;
		int steps_per_turn;
	};
	const Filled one_storage{ .faults = { "wipe:4@10-11" }, .steps_per_turn = max_unwritten_steps };
	const Filled every_table_storage{ .faults = { "kill:0,2,9,11,18-20@4", "wipe:10@4-5" }, .steps_per_turn = 1 };
	for (const Filled &filled : { one_storage, every_table_storage }) {
		SimulateOptions options = with(filled.faults);
		options.device.storage.rate_mbs = 0.2144;
		const TimedRun run(options, { .seconds = 600 });
		const RecoveryRates::Step &step = run.rates.token_step;
		const double step_s = step.all_stages_s({ 0, 0, 0 });
		// Once the storage takes copies in.
		const double expected_s = run.rates.max_storage_turn_s / filled.steps_per_turn + step.max_log_s();
		CHECK(expected_s > step_s, std::format("{:.2f} {:.2f}: {}", expected_s, step_s, run.str()));
		const std::vector<MeasuredPart> steady = run.measured(RecoveryPart::steady);
		CHECK(!steady.empty() && steady.back().expected_s > 25 * expected_s, run.str());
		CHECK(steady.back().ratio_to_expected() > 0.6 && steady.back().ratio_to_expected() < 1.15, run.str());
	}
}

// Two requests, and one node left on each shard of the last stage. One of these two moves to the other shard and its
// storage is wiped. When the first request ends, that shard has no log of the second and makes its steps again.
TEST(recovery_pace_times_a_stage_that_repeats_its_steps_as_a_catch_up)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 2;
	options.replication = 5;
	options.extra_nodes = 2;
	options.shards_per_node = 3;
	options.n_gen = 24;
	options.requests = 2;
	options.gap_after_start_s = 3.03412;
	options.seed = 6007;
	options.network.jitter_ms = 2;
	options.config.model.max_callback_delay_ms = 3.69371;
	options.config.bugs.dropped_step_answer_probability = 0.313759;
	options.faults = { "cut:~11,r1@before-begin+0.001-24.088", "wipe:self/feasible@after-evict#1+0.372-0.594",
		"killrand:0.927/feasible@after-token#34+0.555" };
	const TimedRun run(options);
	CHECK(run.sim->process_of_request(2)->has_all_tokens(), run.str());
	const std::vector<MeasuredPart> caught_up = run.measured(RecoveryPart::caught_up);
	const auto second = std::ranges::find(caught_up, 2u, &MeasuredPart::request);
	CHECK(second != caught_up.end() && second->took_s > 5, run.str());
	CHECK(second->ratio_to_expected() > 0.5 && second->ratio_to_expected() < 1.5, run.str());
	CHECK(find_slow_parts(run.oracle.pace).empty(), run.str());

	const TimedRun fast(options, { .steps_faster = 5 });
	CHECK(fast.reports_slow({ "request 2: ", "(caught-up)" }), fast.str());
}

// Both nodes of a shard of the last stage are wiped as the first request has all but its last token. The request has
// caught up when one of them makes the last step, which ends it: the nodes drop the KV caches that would show how far
// they were. The second request's prompt counts from that step.
TEST(recovery_pace_times_a_catch_up_that_ends_with_its_request)
{
	SimulateOptions options = with({ "wipe:8,17@before-done#1+0.009-0.213" });
	options.requests = 2;
	options.gap_after_start_s = 3;  // the second one waits for the first
	const TimedRun run(options);
	CHECK(run.sim->process_of_request(2)->has_all_tokens(), run.str());
	const std::vector<MeasuredPart> caught_up = run.measured(RecoveryPart::caught_up);
	CHECK_EQ(std::ranges::count(caught_up, 1u, &MeasuredPart::request), 1, run.str());
	const std::vector<MeasuredPart> prompt = run.measured(RecoveryPart::prompt);
	const auto second = std::ranges::find(prompt, 2u, &MeasuredPart::request);
	CHECK(second != prompt.end() && second->took_s < 1.5 * second->expected_s, run.str());
}

// Node 1 is alone on shard 1, starts again and replays eleven steps from its log, in 2.75 s. If the stage behind it has
// not made the last of them, nor has any log of it, that stage makes it once node 1 is there: a step later.
TEST(recovery_pace_times_a_stage_that_waits_for_one_that_replays)
{
	for (const int32_t step_of_stage_behind : { 10, 9 }) {
		HandSetCluster cluster;
		cluster.kill({ 10, 19 });
		cluster.pass(1);
		cluster.reach_step(cluster.truth.connected_nodes(), 9);
		std::vector<int> others;
		for (int node : cluster.truth.connected_nodes())
			if (step_of_stage_behind == 10 ||
				cluster.truth.cluster.env.layout.stage(cluster.truth.current_shard(node)) != 1)
				others.push_back(node);
		cluster.reach_step(others, 10);
		cluster.restart(1);
		cluster.log_through({ 0, 1, 2 }, 10);
		cluster.finish_loading(1);
		cluster.pass(4);
		cluster.reach_step(cluster.truth.connected_nodes(), 10);
		CHECK(cluster.measured_once(RecoveryPart::caught_up, 4, step_of_stage_behind == 10 ? 2.75 : 2.75 + 1),
			cluster.str());
	}
}

// A pull that was under way while timing was stopped still reads from storages. Node 20 is one of the two that give it,
// and loads its shard later. (Node 20's two partners on shard 2 are killed two seconds before the others. If all were
// killed together, node 20 might take the nodes of shard 1 as failed first and move there.)
TEST(recovery_pace_allows_a_load_more_time_beside_a_pull_that_is_not_timed)
{
	SimulateOptions options = with({ "kill:2,11@8", "kill:0-1,9-10,19@10", "cut:3|4@16-18", "restart:20@19-19.5" });
	options.device.storage.rate_mbs = 1;
	const TimedRun run(options);
	CHECK(run.measured(RecoveryPart::pulled).empty(), run.str());
	const std::vector<MeasuredPart> loaded = run.measured(RecoveryPart::loaded);
	const auto load_of_node_20 = std::ranges::find(loaded, 20, &MeasuredPart::node);
	CHECK(load_of_node_20 != loaded.end() && load_of_node_20->took_s > 35, run.str());
	CHECK(is_near(load_of_node_20->ratio_to_expected(), 1, 0.05), run.str());
}

TEST(recovery_pace_times_nothing_during_a_cut_or_after_a_stop)
{
	const TimedRun cut(with({ "kill:4,13@10", "cut:0|1@9-140" }));
	CHECK(cut.measured(RecoveryPart::replaced).empty() && cut.measured(RecoveryPart::loaded).empty() &&
			cut.measured(RecoveryPart::resumed).empty(),
		cut.str());
	const TimedRun stopped(with({ "stop:4,13@10-13" }));
	CHECK(stopped.measured(RecoveryPart::replaced).empty() && stopped.measured(RecoveryPart::loaded).empty(),
		stopped.str());
}

// ---- set by hand

// Node 4, the only one left on its shard, starts again when the others are at step 10. The steps that a log of its
// stage holds are replayed, a quarter of a second each. Any other the whole stage makes again, a second each, and where
// a second stage does so too, one step more fills the pipeline.
TEST(recovery_pace_times_a_step_replayed_by_its_replay_and_any_other_by_the_whole_step)
{
	const auto start_again = [](HandSetCluster &cluster) {
		cluster.sim->env.numbers_in_run[{ .requester = cluster.sim->env.layout.N, .number = 1 }] = 1;
		cluster.kill({ 13 });
		cluster.pass(1);
		cluster.reach_step(cluster.truth.connected_nodes(), 10);
		cluster.restart(4);
	};
	const auto catch_up_in = [](HandSetCluster &cluster, int seconds) {
		cluster.pass(2);
		cluster.finish_loading(4);
		cluster.pass(seconds);
		cluster.reach_step({ 4 }, 10);
	};
	HandSetCluster all_logged;
	all_logged.log_through({ 3 }, 10);
	start_again(all_logged);
	catch_up_in(all_logged, 3);
	CHECK(all_logged.measured_once(RecoveryPart::caught_up, 3, 2 * 1 + 9 * 0.25), all_logged.str());

	HandSetCluster some_logged;  // steps 0 to 5
	some_logged.log_through({ 3 }, 5);
	start_again(some_logged);
	catch_up_in(some_logged, 7);
	CHECK(some_logged.measured_once(RecoveryPart::caught_up, 7, 2 * 1 + 4 * 0.25 + 5 * 1), some_logged.str());

	// Its storage takes a copy in, a turn in 6 s, and two steps go by for each. A copy that another stage's nodes
	// take from each other is nothing to it.
	RecoveryRates slow_turns = round_rates();
	slow_turns.max_storage_turn_s = 6;
	HandSetCluster beside_its_own(slow_turns);
	beside_its_own.log_through({ 3 }, 10);
	beside_its_own.stores(4, { 4 });
	start_again(beside_its_own);
	catch_up_in(beside_its_own, 33);
	CHECK(beside_its_own.measured_once(RecoveryPart::caught_up, 33, 11 * 3), beside_its_own.str());
	// It has all of them in its own log. Its first read waits for what is left of a turn.
	HandSetCluster reads_its_own(slow_turns);
	reads_its_own.stores(4, { 4 });
	start_again(reads_its_own);
	reads_its_own.log_through({ 4 }, 10);
	catch_up_in(reads_its_own, 36);
	CHECK(reads_its_own.measured_once(RecoveryPart::caught_up, 36, 0.5 * 6 + 11 * 3), reads_its_own.str());
	HandSetCluster beside_anothers(slow_turns);
	beside_anothers.log_through({ 3 }, 10);
	beside_anothers.stores(0, { 0 });
	start_again(beside_anothers);
	catch_up_in(beside_anothers, 3);
	CHECK(beside_anothers.measured_once(RecoveryPart::caught_up, 3, 2 * 1 + 9 * 0.25), beside_anothers.str());

	// A node still computes a later request, and leaves it only after a failure timeout. One that has every token
	// of it leaves it at once.
	for (const bool has_all : { false, true }) {
		HandSetCluster has_a_later_one;
		has_a_later_one.log_through({ 3 }, 10);
		start_again(has_a_later_one);
		const RequestId later{ .requester = has_a_later_one.sim->env.layout.N + 1, .number = 1 };
		has_a_later_one.sim->env.numbers_in_run[later] = 2;
		has_a_later_one.sim->nodes[8].compute.kv_caches[2] = { .position_count = has_all ? 40 : 3,
			.request = later };
		catch_up_in(has_a_later_one, 3);
		CHECK(has_a_later_one.measured_once(RecoveryPart::caught_up, 3, (has_all ? 0 : 4) + 2 * 1 + 9 * 0.25),
			has_a_later_one.str());
	}

	// It stores a snapshot of its KV cache after step 7, and its log is whole that far. It goes on from there. If
	// its storage takes a copy in too, a turn of that follows the install, before the log is read.
	for (const bool takes_copy : { false, true }) {
		HandSetCluster with_snapshot(takes_copy ? slow_turns : round_rates());
		if (takes_copy)
			with_snapshot.stores(4, { 4 });
		const Layout &layout = with_snapshot.sim->env.layout;
		with_snapshot.log_through({ 3 }, 10);
		start_again(with_snapshot);
		with_snapshot.log_through({ 4 }, takes_copy ? 10 : 7);
		const ValueName snapshot{ .kind = ValueKind::snapshot,
			.stage_or_shard = 4,
			.step = 7,
			.request = { .requester = layout.N, .number = 1 } };
		with_snapshot.sim->nodes[4].storage.snapshots[snapshot] = { .bytes = 1000000, .position_count = 8 };
		catch_up_in(with_snapshot, 1);
		// Read of its storage, and copied: read and written at the model's rate.
		const double install_s =
			common::ns_to_s(with_snapshot.sim->env.devices.at(4).storage.duration_ns(1, 1000000)) +
			2e6 / (with_snapshot.sim->env.config.model.snapshot_copy_gb_s * 1e9);
		const double steps_s = takes_copy ? 6 + 3 * 3 : 2 * 1 + 0.25;
		CHECK(with_snapshot.measured_once(RecoveryPart::caught_up, 1, steps_s + install_s),
			with_snapshot.str());
	}
}

// Node 4 has all of its log, and replays a step in a second. Node 3 has a snapshot of 10 bytes, after step 7. Node 4
// pulls it in 1.5 s, the ask included, installs it once the step is done that it makes meanwhile, and replays three.
TEST(recovery_pace_lets_a_node_end_its_step_before_it_installs_a_snapshot)
{
	RecoveryRates rates = round_rates();
	for (RecoveryRates::Step::Stage &stage : rates.token_step.stages)
		stage.replay_s = { 1 };
	HandSetCluster cluster(rates);
	const RequestId id{ .requester = cluster.sim->env.layout.N, .number = 1 };
	cluster.sim->env.numbers_in_run[id] = 1;
	cluster.kill({ 13 });
	cluster.pass(1);
	cluster.reach_step(cluster.truth.connected_nodes(), 10);
	cluster.restart(4);
	cluster.log_through({ 4 }, 10);
	cluster.sim->nodes[3].storage.snapshots[snapshot_name(id, 4, 7, 0)] = { .bytes = 10, .position_count = 8 };
	cluster.finish_loading(4);
	cluster.pass(5);
	cluster.reach_step({ 4 }, 10);
	const std::vector<MeasuredPart> caught_up = cluster.measured(RecoveryPart::caught_up);
	CHECK(caught_up.size() == 1 && is_near(caught_up[0].expected_s, 1.5 + 1.0 / 2 + 3, 0.01), cluster.str());
}

// What a step takes of others is 20 bytes, and a link sends 10 a second. A node with nothing in its log has it from one
// other node, or from two. It asks for two steps at once, and each takes 2.5 s.
TEST(recovery_pace_times_a_catch_up_by_what_the_logs_of_others_can_send)
{
	RecoveryRates rates = round_rates();
	for (RecoveryRates::Step::Stage &stage : rates.token_step.stages) {
		stage.sum_bytes = 20;
		stage.fill_round_s = 2.5;
	}
	for (const bool have_two : { false, true }) {
		HandSetCluster cluster(rates);
		cluster.log_through({ 3 }, 10);
		if (have_two)
			cluster.log_through({ 5 }, 10);
		cluster.sim->env.numbers_in_run[{ .requester = cluster.sim->env.layout.N, .number = 1 }] = 1;
		cluster.kill({ 13 });
		cluster.pass(1);
		cluster.reach_step(cluster.truth.connected_nodes(), 10);
		cluster.restart(4);
		cluster.pass(2);
		cluster.finish_loading(4);
		cluster.pass(20);
		cluster.reach_step({ 4 }, 10);
		const double step_s = have_two ? 2.5 / 2 : 2;
		CHECK(cluster.measured_once(RecoveryPart::caught_up, 20, 11 * step_s), cluster.str());
	}
}

// No log has what step 10 takes, so its stage makes it again, 2 s, once node 4 has made the ten before it of its own
// log. It lacks the input too, and has it after a round.
TEST(recovery_pace_times_a_step_made_again_from_the_ask_for_its_input)
{
	RecoveryRates rates = round_rates();
	for (RecoveryRates::Step::Stage &stage : rates.token_step.stages)
		stage.fill_round_s = 0.75;
	HandSetCluster cluster(rates);
	cluster.kill({ 13 });
	cluster.pass(1);
	cluster.reach_step(cluster.truth.connected_nodes(), 10);
	cluster.restart(4);
	cluster.log_through({ 4 }, 9);
	cluster.pass(2);
	cluster.finish_loading(4);
	cluster.pass(5);
	cluster.reach_step({ 4 }, 10);
	CHECK(cluster.measured_once(RecoveryPart::caught_up, 5, 10 * 0.25 + 0.75 + 1), cluster.str());
}

// Of the two nodes on shard 4 one lacks four steps, and the other all eleven. The first catches up, and is killed as
// the next step goes through the stages. From then on the other one's steps are due, and the time until the lost node
// is asked no more.
TEST(recovery_pace_times_a_recovery_from_the_last_loss_by_the_nodes_left)
{
	HandSetCluster cluster;
	cluster.log_through({ 3 }, 10);
	std::vector<int> others = cluster.truth.connected_nodes();
	std::erase_if(others, [](int node) { return node == 4 || node == 13; });
	cluster.pass(1);
	cluster.reach_step({ 13 }, 6);
	cluster.reach_step(others, 10);
	cluster.pass(3);
	cluster.reach_step({ 13 }, 10);
	CHECK(cluster.measured_once(RecoveryPart::caught_up, 3, 2 * 1 + 2 * 0.25), cluster.str());
	cluster.kill({ 13 });
	cluster.pass(5);
	cluster.reach_step({ 4 }, 10);
	const std::vector<MeasuredPart> caught_up = cluster.measured(RecoveryPart::caught_up);
	CHECK(caught_up.size() == 2 && is_near(caught_up[1].took_s, 4) &&
			is_near(caught_up[1].expected_s, 2 * 1 + 9 * 0.25 + 4 * 0.5),
		cluster.str());
	CHECK(cluster.measured(RecoveryPart::resumed).empty(), cluster.str());

	// No shard is behind after the loss. The step may wait until the lost node is asked no more: four answers.
	HandSetCluster not_behind;
	not_behind.log_through({ 3 }, 10);
	not_behind.reach_step({ 13 }, 6);
	not_behind.reach_step(others, 10);
	not_behind.pass(3);
	not_behind.reach_step({ 13 }, 10);
	not_behind.kill({ 12 });
	not_behind.pass(4);
	not_behind.reach_step(others, 11);
	CHECK(not_behind.measured_once(RecoveryPart::resumed, 3, 3 * 1 + 4 * 0.5), not_behind.str());
}

// Every second it is looked at which nodes run. One that starts and is stopped before the next look was stopped like
// any other, and the load that it had begun is not timed.
TEST(recovery_pace_drops_a_load_when_its_node_starts_and_is_stopped_within_a_second)
{
	for (const bool is_stopped : { false, true }) {
		HandSetCluster cluster;
		cluster.kill({ 4 });
		cluster.pass(2);
		cluster.restart(4);
		if (is_stopped)
			cluster.sim->stop(4);
		cluster.pass(10);
		if (is_stopped)
			cluster.sim->resume(4);
		cluster.finish_loading(4);
		CHECK_EQ(cluster.measured(RecoveryPart::loaded).size(), is_stopped ? 0u : 1u);
		CHECK(is_stopped ? find_slow_parts(cluster.pace).empty() : cluster.only_slow_is("(loaded)"),
			cluster.str());
	}
}

// A node is due to come in 6.5 s at the most: a failure timeout, twice the spread of news and an answer. If another
// node fails meanwhile, the time counts from then, unless it was late already.
TEST(recovery_pace_reports_a_vacant_shard_that_no_node_moves_to)
{
	HandSetCluster one_failure;
	one_failure.kill({ 4, 13 });
	one_failure.pass(6);
	CHECK(find_slow_parts(one_failure.pace).empty(), one_failure.str());
	one_failure.pass(1);
	CHECK(one_failure.only_slow_is("shard 4 has had no node for 7.0 s, one was to come in 6.5 s"),
		one_failure.str());

	HandSetCluster later_failure;
	later_failure.kill({ 4, 13 });
	later_failure.pass(3);
	later_failure.kill({ 0 });
	later_failure.pass(6);
	CHECK(find_slow_parts(later_failure.pace).empty(), later_failure.str());
	later_failure.pass(1);
	CHECK(later_failure.only_slow_is("shard 4 has had no node for 10.0 s, one was to come in 9.5 s"),
		later_failure.str());
	later_failure.kill({ 1 });
	later_failure.pass(1);
	CHECK(later_failure.measured_once(RecoveryPart::replaced, 10, 9.5), later_failure.str());
}

// A pull is due by what the only provider left (12) can send: 100 bytes at 10 a second, and an answer. If the node has
// them sooner, some were there before, and the rate until then counts for all.
TEST(recovery_pace_times_a_pull_by_what_its_provider_can_send)
{
	const auto pulled_after = [](HandSetCluster &cluster, int seconds) {  // node 13 pulls shard 4
		cluster.kill({ 3, 4, 5, 14, 21 });
		cluster.restart_wiped(13);
		cluster.pass(seconds);
		cluster.stores(13, { 4 });
	};
	HandSetCluster alone;
	pulled_after(alone, 10);
	CHECK(alone.measured_once(RecoveryPart::pulled, 10, 10.5), alone.str());
	alone.pass(2);  // then it loads it
	alone.finish_loading(13);
	CHECK(alone.measured_once(RecoveryPart::loaded, 2, 2), alone.str());
	HandSetCluster sooner;
	pulled_after(sooner, 5);
	CHECK(sooner.measured_once(RecoveryPart::pulled, 5, 10.5), sooner.str());

	// Its provider is stopped for 5 s. The time in which nobody could give the weights does not count.
	HandSetCluster provided_late;
	provided_late.kill({ 3, 4, 5, 14, 21 });
	provided_late.restart_wiped(13);
	provided_late.pass(4);
	provided_late.sim->stop(12);
	provided_late.pass(5);
	provided_late.sim->resume(12);
	provided_late.pass(6);
	provided_late.stores(13, { 4 });
	CHECK(provided_late.measured_once(RecoveryPart::pulled, 10, 10.5), provided_late.str());

	// A range is asked for, comes in 1 s, and 2.5 s more pass until its last piece has come. Two are asked for at
	// once, each 0.5 s before its first piece: 5 bytes a second.
	RecoveryRates lossy = round_rates();
	lossy.range_retry_s = 2.5;
	HandSetCluster asked_again(lossy);
	pulled_after(asked_again, 20);
	CHECK(asked_again.measured_once(RecoveryPart::pulled, 20, 20.5), asked_again.str());

	// The provider holds three ranges at a time. It scans them every 4 s: a range is sent within 1 s, before any
	// scan, and held for two retry intervals of 0.5 s and a tick after its read, which is 5 s, so until the scan
	// at 8 s. 30 bytes leave it in 8 s.
	RecoveryRates scanned_seldom = round_rates();
	scanned_seldom.tick_s = 4;
	HandSetCluster few_held(scanned_seldom);
	pulled_after(few_held, 27);
	CHECK(few_held.measured_once(RecoveryPart::pulled, 27, 100 / 3.75 + 0.5), few_held.str());

	// A storage that reads 8 bytes a second. Its own node's load goes after what it reads for a first copy.
	RecoveryRates slow_storage = round_rates();
	slow_storage.storage_by_device_kind[0].bytes_per_s = 8;
	HandSetCluster of_storage(slow_storage);
	pulled_after(of_storage, 13);
	// Each of two ranges is asked for in 0.5 s, read in 1.25 s and sent in 1 s.
	CHECK(of_storage.measured_once(RecoveryPart::pulled, 13, 10 * 2.75 / 2 + 0.5), of_storage.str());
	HandSetCluster of_two(slow_storage);  // each of the two gives 8 a second, and its own storage writes 8
	of_two.kill({ 3, 4, 5, 21 });
	of_two.restart_wiped(13);
	of_two.pass(13);
	of_two.stores(13, { 4 });
	CHECK(of_two.measured_once(RecoveryPart::pulled, 13, 12.5 + 0.5), of_two.str());
	HandSetCluster while_loading(slow_storage);
	while_loading.sim->nodes[12].compute.weights = FakeCompute::Weights::loading;
	pulled_after(while_loading, 13);
	CHECK(while_loading.measured_once(RecoveryPart::pulled, 13, 10 * 2.75 / 2 + 0.5), while_loading.str());
}

// Two nodes that pull different shards get half the uplink each. If two pull the same shard, the recovery only waits
// for the first. That one gets the whole uplink, and the other pull is not measured.
TEST(recovery_pace_times_two_pulls_from_one_provider)
{
	HandSetCluster two_shards;
	two_shards.kill({ 3, 4, 5, 21 });
	two_shards.restart_wiped(13);
	two_shards.restart_wiped(14);
	two_shards.pass(20);
	two_shards.stores(13, { 4 });
	CHECK(two_shards.measured_once(RecoveryPart::pulled, 20, 20.5), two_shards.str());
	two_shards.stores(14, { 5 });
	const std::vector<MeasuredPart> pulled = two_shards.measured(RecoveryPart::pulled);
	CHECK(pulled.size() == 2 && is_near(pulled[1].expected_s, 20.5), two_shards.str());

	HandSetCluster one_shard;
	one_shard.kill({ 3, 5, 14, 21 });
	one_shard.restart_wiped(4);
	one_shard.restart_wiped(13);
	one_shard.pass(10);
	one_shard.stores(4, { 4 });
	one_shard.pass(5);
	one_shard.stores(13, { 4 });
	// For the first second, in which node 13 has not heard of node 4, the two share the provider: 9.5 of the 10 s
	// of bytes could have come.
	CHECK(one_shard.measured_once(RecoveryPart::pulled, 10, 10 / 0.95 + 0.5) &&
			one_shard.measured(RecoveryPart::pulled)[0].node == 4,
		one_shard.str());
}

// A process that starts reads the request and its tokens first, an access each: here a node restarts once some tokens
// are made, and an access takes 10 ms.
TEST(recovery_pace_allows_a_load_the_time_to_read_the_requests_first)
{
	SimulateOptions options = with({ "restart:4@15-16" });
	options.device.storage.latency_ms = 10;
	const TimedRun run(options);
	const std::vector<MeasuredPart> loaded = run.measured(RecoveryPart::loaded);
	CHECK_EQ(loaded.size(), 1, run.str());
	if (loaded.size() != 1)
		return;
	const double read_first_s = loaded[0].expected_s - run.rates.storage_by_device_kind[0].load_s;
	CHECK(read_first_s > 5 * 0.01 && read_first_s < options.n_gen * 0.01, run.str());
	CHECK(loaded[0].took_s >= loaded[0].expected_s && loaded[0].ratio_to_expected() < 1.1, run.str());
}

// Node 4 restarts and loads its shard, 2 s by itself. Node 5 pulls the first copy of its own shard meanwhile, and what
// node 4's storage reads for that goes before: 4 of its 20 bytes a second, as four others give as much. A load that is
// under way is measured so far. One whose node is lost did not come to its end, and is not measured.
TEST(recovery_pace_allows_a_load_more_time_for_what_its_storage_gives)
{
	RecoveryRates rates = round_rates();
	rates.storage_by_device_kind[0].bytes_per_s = 20;
	for (const bool is_beside_a_pull : { false, true }) {
		const double due_s = is_beside_a_pull ? 2.5 : 2;
		const auto load_for = [&](HandSetCluster &cluster, int seconds) {
			if (is_beside_a_pull) {
				cluster.kill({ 14 });
				cluster.restart_wiped(5);
			}
			cluster.restart(4);
			cluster.sim->nodes[4].compute.weights = FakeCompute::Weights::loading;
			cluster.sim->nodes[4].compute.shard = 4;
			cluster.pass(seconds);
		};
		HandSetCluster loaded(rates), under_way(rates);
		load_for(loaded, 5);
		loaded.finish_loading(4);
		CHECK(loaded.measured_once(RecoveryPart::loaded, 5, due_s), loaded.str());
		load_for(under_way, 7);
		const std::string late = std::format("loaded them in 7.0 s, to take {:.1f} s", due_s);
		CHECK(under_way.str().contains(late) && under_way.str().contains("(loaded), and is not over"),
			under_way.str());
		under_way.kill({ 4 });
		under_way.pass(1);
		CHECK(under_way.measured(RecoveryPart::loaded).empty() && !under_way.str().contains("loaded them in"),
			under_way.str());
	}
}

// A node was due to load its shard in 2 s, and has not after 3. Then it is stopped, which is noticed a second later.
// That second does not count: with it, the load would be too slow.
TEST(recovery_pace_counts_no_time_of_a_node_that_is_stopped)
{
	HandSetCluster cluster;
	cluster.restart(4);
	cluster.pass(3);
	cluster.sim->stop(4);
	cluster.sim->env.queue.now += Duration::from_ms(100);
	cluster.pass(1);
	CHECK(cluster.measured(RecoveryPart::loaded).empty(), cluster.str());
}

// A pull under way is slow after 1.5 times the time due, once all its bytes could have come. Five nodes have shard 4,
// so the limit is the puller's downlink, 25 bytes a second.
TEST(recovery_pace_reports_a_slow_pull_under_way)
{
	HandSetCluster cluster;
	cluster.kill({ 13 });
	cluster.restart_wiped(4);
	cluster.pass(6);
	CHECK(find_slow_parts(cluster.pace).empty(), cluster.str());
	cluster.pass(1);
	CHECK(cluster.only_slow_is("node 4, on shard 4, pulled its weights in 7.0 s, to take 4.5 s"), cluster.str());
	CHECK(cluster.only_slow_is("(pulled), and is not over"), cluster.str());
}

// A wiped storage takes its three shards in from two others, as many as its downlink takes at once: 300 bytes at 20 a
// second. Each shard is asked for in 0.5 s, and at its end one of the two is done a sixth of a range's second later
// than both on average. The time in which its node's logs lack what the others' have counts neither in what it took nor
// in what is due. When the node restarts, it is timed anew. It is slow after 1.5 times the time due.
TEST(recovery_pace_times_a_refill_from_two_providers_at_once)
{
	const std::set<int> all{ 3, 4, 5 };
	constexpr double beside_each_s = 0.5 + 1.0 / 6, due_s = 15 + 3 * beside_each_s;
	HandSetCluster cluster;
	cluster.stores(4, {});
	cluster.pass(15);
	cluster.stores(4, all);
	CHECK(cluster.measured_once(RecoveryPart::refilled, 15, due_s), cluster.str());

	RecoveryRates with_tables = round_rates();
	with_tables.table_bytes = 60;
	HandSetCluster tables(with_tables);
	tables.sim->nodes[1].storage.tables.clear();
	tables.look();
	tables.pass(3);
	tables.sim->nodes[1].storage.tables = { 0 };
	tables.look();
	CHECK(tables.measured_once(RecoveryPart::refilled, 3, 3 + beside_each_s), tables.str());

	// Its storage loads a shard for 5 s before it writes the copies.
	RecoveryRates slow_storage = round_rates();
	slow_storage.storage_by_device_kind[0].bytes_per_s = 20;
	HandSetCluster beside_load(slow_storage);
	beside_load.stores(4, {});
	beside_load.sim->nodes[4].compute.weights = FakeCompute::Weights::loading;
	beside_load.pass(5);
	beside_load.sim->nodes[4].compute.weights = FakeCompute::Weights::loaded;
	beside_load.pass(15);
	beside_load.stores(4, all);
	CHECK(beside_load.measured_once(RecoveryPart::refilled, 20, 5 + due_s), beside_load.str());

	// Behind the others, the node lacks what their logs have, until it has caught up.
	HandSetCluster behind;
	behind.reach_step(behind.truth.connected_nodes(), 10);
	behind.reach_step({ 4 }, 5);
	behind.stores(4, {});
	behind.pass(5);
	behind.reach_step({ 4 }, 10);
	behind.pass(1);
	const double partly_s = 0.5;  // of the second in which it caught up
	behind.pass(14);
	behind.stores(4, all);
	CHECK(behind.measured_once(RecoveryPart::refilled, 14 + partly_s, due_s), behind.str());

	HandSetCluster again;
	again.stores(4, {});
	again.pass(5);
	again.restart(4);
	again.pass(15);
	again.stores(4, all);
	CHECK(again.measured_once(RecoveryPart::refilled, 15, due_s), again.str());

	HandSetCluster late;
	late.stores(4, {});
	late.pass(25);
	CHECK(find_slow_parts(late.pace).empty(), late.str());
	late.pass(1);
	CHECK(late.only_slow_is("node 4, on shard 4, took its storage's shards in again in 26.0 s"), late.str());
	CHECK(late.only_slow_is("to take 17.0 s"), late.str());
	CHECK(late.only_slow_is("(refilled), and is not over"), late.str());
}

// A node pulls one object at a time, its own shard first. Node 4 comes back wiped, on shard 4, and only node 12 has
// that shard. The first copy of it takes 10 s and is timed by itself. The refill begins then: shards 3 and 5, 200 bytes
// at 20 a second. It is the same whether the layout assigns shard 4 to node 4 or not.
TEST(recovery_pace_times_a_refill_after_the_first_copy)
{
	const std::set<int> stage{ 3, 4, 5 };
	for (const std::set<int> &assigned : { stage, { 3, 5 } }) {
		HandSetCluster cluster;
		cluster.sim->env.layout.assigned_shards_by_node[4] = assigned;
		cluster.kill({ 13 });
		for (int node : { 3, 5, 14, 21 })
			cluster.is_assigned(node, { 3, 5 });
		cluster.look();
		cluster.restart_wiped(4);
		cluster.pass(10);
		cluster.stores(4, { 4 });
		CHECK(cluster.measured_once(RecoveryPart::pulled, 10, 10.5), cluster.str());
		CHECK(cluster.measured(RecoveryPart::refilled).empty(), cluster.str());
		cluster.pass(10);
		cluster.stores(4, stage);
		CHECK(cluster.measured(RecoveryPart::refilled).size() == 1 &&
				is_near(cluster.measured(RecoveryPart::refilled)[0].took_s, 10) &&
				is_near(cluster.measured(RecoveryPart::refilled)[0].expected_s,
					10 + 2 * (0.5 + 1.0 / 6)),
			cluster.str());
	}
}

// Node 4 comes back wiped, on shard 4, as before. It has pulled the first copy for some seconds from node 12 when
// node 13 is back on the shard with the weights. Nothing waits for node 4's copy any more. All of it belongs to the
// refill from then on, with shards 3 and 5: 300 bytes at 20 a second. The pull is measured only if it was late already,
// 12 s after it began. The other way round, node 13 is there first and is killed after 5 s. Then node 4's copy is the
// first one: it is timed from then, and the refill begins after it.
TEST(recovery_pace_counts_a_copy_as_the_first_only_while_it_is)
{
	const std::set<int> stage{ 3, 4, 5 };
	for (const int first_for_s : { 4, 12 }) {
		HandSetCluster superseded;
		superseded.kill({ 13 });
		for (int node : { 3, 5, 14, 21 })
			superseded.is_assigned(node, { 3, 5 });
		superseded.restart_wiped(4);
		superseded.pass(first_for_s);
		superseded.restart(13);
		superseded.stores(13, stage);
		superseded.look();
		superseded.pass(15);
		superseded.stores(4, stage);
		const std::vector<MeasuredPart> refilled = superseded.measured(RecoveryPart::refilled);
		CHECK(!refilled.empty() && refilled.back().node == 4 && is_near(refilled.back().took_s, 15) &&
				is_near(refilled.back().expected_s, 15 + 3 * (0.5 + 1.0 / 6)),
			superseded.str());
		if (first_for_s < 10)
			CHECK(superseded.measured(RecoveryPart::pulled).empty(), superseded.str());
		else
			CHECK(superseded.measured_once(RecoveryPart::pulled, 12, 10.5), superseded.str());
	}

	HandSetCluster left_alone;
	for (int node : { 3, 5, 14, 21 })
		left_alone.is_assigned(node, { 3, 5 });
	left_alone.restart_wiped(4);
	left_alone.pass(5);
	left_alone.kill({ 13 });
	left_alone.look();
	left_alone.pass(10);
	left_alone.stores(4, { 4 });
	CHECK(left_alone.measured_once(RecoveryPart::pulled, 10, 10.5), left_alone.str());
	left_alone.pass(10);
	left_alone.stores(4, stage);
	const std::vector<MeasuredPart> refilled = left_alone.measured(RecoveryPart::refilled);
	CHECK(!refilled.empty() && refilled.back().node == 4 && is_near(refilled.back().took_s, 10) &&
			is_near(refilled.back().expected_s, 10 + 2 * (0.5 + 1.0 / 6)),
		left_alone.str());
}

// Node 13 is gone and node 4 starts again wiped. For a failure timeout, 4 s, it takes node 13 for there, and asks for
// its weights as for a further copy. Its log lacks what others of its stage have, and beside that it starts no range of
// one: so it is due 4 s later than the 10.5 s of the bytes.
TEST(recovery_pace_allows_a_first_copy_the_time_until_the_others_are_missed)
{
	for (const bool lacks_log : { false, true }) {
		HandSetCluster cluster;
		for (int node : { 3, 5, 14, 21 })
			cluster.is_assigned(node, { 3, 5 });
		cluster.pass(1);
		cluster.kill({ 13 });
		if (lacks_log) {
			cluster.reach_step({ 0, 1, 2, 3, 5, 6, 7, 8 }, 20);
			cluster.log_through({ 3, 5 }, 20);
		}
		cluster.restart_wiped(4);
		cluster.pass(12);
		cluster.stores(4, { 4 });
		const std::vector<MeasuredPart> pulled = cluster.measured(RecoveryPart::pulled);
		CHECK(pulled.size() == 1 && is_near(pulled[0].took_s, 12), cluster.str());
		if (!lacks_log)
			CHECK(pulled.size() == 1 && is_near(pulled[0].expected_s, 10.5), cluster.str());
		else
			CHECK(pulled.size() == 1 && pulled[0].expected_s >= 14.5, cluster.str());
	}
}

// Node 4 lacks shards 3 and 5 and pulls one after the other. Only node 3 has shard 3: 10 s. Two nodes have shard 5: 5
// s, and at its end a sixth of a second as above. The time does not count in which nobody has the shard it is pulling.
TEST(recovery_pace_times_a_refill_one_object_after_another)
{
	HandSetCluster cluster;
	cluster.kill({ 12, 13 });
	cluster.pass(1);
	cluster.is_assigned(3, { 3 });
	cluster.is_assigned(5, { 5 });
	cluster.is_assigned(14, { 5 });
	cluster.is_assigned(21, {});
	cluster.stores(4, { 4 });
	cluster.pass(4);
	cluster.stores(3, {});
	cluster.look();
	cluster.pass(20);
	cluster.stores(3, { 3 });
	cluster.look();
	cluster.pass(6);
	cluster.stores(4, { 3, 4 });
	cluster.pass(5);
	cluster.stores(4, { 3, 4, 5 });
	const std::vector<MeasuredPart> refilled = cluster.measured(RecoveryPart::refilled);
	CHECK(refilled.size() == 1 && refilled[0].node == 4 && is_near(refilled[0].took_s, 15) &&
			is_near(refilled[0].expected_s, 15 + 2 * 0.5 + 1.0 / 6),
		cluster.str());
}

// Shard 4's only node restarts when the others are at step 10, and no log holds a step. It is due to make steps 0 to 10
// again in a second each. Then one step goes through all three stages, with half a round of asking on each. Under way,
// these are slow after 1.5 and 1.4 times the time due. A request at its last step makes no further one.
TEST(recovery_pace_times_a_catch_up_and_the_step_after_it)
{
	const auto one_starts_again = [](HandSetCluster &cluster, int32_t last_step) {
		cluster.kill({ 13 });
		cluster.pass(1);
		cluster.reach_step(cluster.truth.connected_nodes(), last_step);
		cluster.restart(4);
		cluster.pass(2);
		cluster.finish_loading(4);
	};
	RecoveryRates asked_in_rounds = round_rates();
	asked_in_rounds.lone_value_delay_s = 1;
	HandSetCluster cluster(asked_in_rounds);
	one_starts_again(cluster, 10);
	CHECK(cluster.measured_once(RecoveryPart::loaded, 2, 2), cluster.str());
	cluster.pass(13);
	cluster.reach_step({ 4 }, 10);
	CHECK(cluster.measured_once(RecoveryPart::caught_up, 13, 11), cluster.str());
	cluster.pass(8);
	CHECK(find_slow_parts(cluster.pace).empty(), cluster.str());
	cluster.pass(1);
	CHECK(cluster.only_slow_is("request 1: went a step on in 9.0 s, to take 6.0 s"), cluster.str());
	CHECK(cluster.only_slow_is("(resumed), and is not over"), cluster.str());
	cluster.reach_step(cluster.truth.connected_nodes(), 11);
	CHECK(cluster.measured_once(RecoveryPart::resumed, 9, 3 + 3 * 1), cluster.str());

	HandSetCluster late;
	one_starts_again(late, 10);
	late.pass(16);
	CHECK(find_slow_parts(late.pace).empty(), late.str());
	late.pass(1);
	CHECK(late.only_slow_is("request 1: caught up last in 17.0 s, to take 11.0 s"), late.str());
	CHECK(late.only_slow_is("(caught-up), and is not over"), late.str());

	// Both nodes of a shard are gone, and one is back, before the next look. What it took ends as they went.
	HandSetCluster vacant;
	one_starts_again(vacant, 10);
	vacant.pass(16);
	vacant.sim->env.queue.now += Duration::from_s(0.1);
	vacant.kill({ 4 });
	vacant.sim->env.queue.now += Duration::from_s(0.8);
	vacant.restart(4);
	vacant.pass(1);
	CHECK(vacant.measured(RecoveryPart::caught_up).empty(), vacant.str());

	// It is seen to be over 17 s after the catch-up began, but may have been so just after the second before.
	HandSetCluster over;
	one_starts_again(over, 10);
	over.pass(16);
	over.unfinished_requests = {};
	over.pass(1);
	CHECK(over.measured(RecoveryPart::caught_up).empty() && find_slow_parts(over.pace).empty(), over.str());

	// A storage takes in copies, a turn in 6 s. A log's write waits for a turn, and two steps go by for each.
	RecoveryRates slow_turns = round_rates();
	slow_turns.max_storage_turn_s = 6;
	HandSetCluster beside_copies(slow_turns);
	beside_copies.stores(3, { 3 });
	one_starts_again(beside_copies, 10);
	beside_copies.pass(39);
	beside_copies.reach_step({ 4 }, 10);
	CHECK(beside_copies.measured_once(RecoveryPart::caught_up, 39, 11 * 3), beside_copies.str());

	// Node 1's storage has not the tables of the first stage. The rows for its first step come from another node.
	HandSetCluster no_tables;
	no_tables.kill({ 10, 19 });
	no_tables.pass(1);
	no_tables.reach_step(no_tables.truth.connected_nodes(), 10);
	no_tables.restart(1);
	no_tables.sim->nodes[1].storage.tables.clear();
	no_tables.finish_loading(1);
	no_tables.pass(12);
	no_tables.reach_step({ 1 }, 10);
	CHECK(no_tables.measured_once(RecoveryPart::caught_up, 12, 11.5), no_tables.str());

	HandSetCluster at_its_end;
	one_starts_again(at_its_end, 39);
	at_its_end.pass(42);
	at_its_end.reach_step({ 4 }, 39);
	at_its_end.pass(100);
	CHECK(at_its_end.measured_once(RecoveryPart::caught_up, 42, 40) && find_slow_parts(at_its_end.pace).empty(),
		at_its_end.str());
	// A shard that is behind the last step holds nothing up.
	HandSetCluster not_waited_for;
	not_waited_for.reach_step(not_waited_for.truth.connected_nodes(), 39);
	not_waited_for.reach_step({ 4, 13 }, 30);
	not_waited_for.pass(1);
	not_waited_for.reach_step({ 4, 13 }, 39);
	CHECK(not_waited_for.pace.measured_parts().empty(), not_waited_for.str());
}

// Each step is due in a second on each of three stages. Fewer steps are not measured, nor is a core in less than 5 s.
TEST(recovery_pace_times_five_or_more_steady_steps_in_a_row)
{
	const auto walk = [](HandSetCluster &cluster, int steps) {
		cluster.reach_step(cluster.truth.connected_nodes(), 0);
		for (int32_t step = 1; step <= steps; step++) {
			cluster.sim->nodes[7].device.core_charged_ns += common::s_to_ns(0.12);
			cluster.pass(1);
			cluster.reach_step(cluster.truth.connected_nodes(), step);
		}
		cluster.pace.on_run_end();
	};
	HandSetCluster five;
	walk(five, 5);
	CHECK(five.measured_once(RecoveryPart::steady, 5, 5 * 3), five.str());
	CHECK(five.measured_once(RecoveryPart::core_steady, 5 * 0.12, 5 * 0.1) &&
			five.measured(RecoveryPart::core_steady)[0].node == 7,
		five.str());
	HandSetCluster four;
	walk(four, 4);
	CHECK(four.pace.measured_parts().empty(), four.str());
	HandSetCluster started_again;  // node 7: the second in which it restarts does not count
	started_again.pass(1);
	started_again.restart(7);
	started_again.finish_loading(7);
	walk(started_again, 4);
	const std::vector<MeasuredPart> of_others = started_again.measured(RecoveryPart::core_steady);
	CHECK(of_others.size() == 1 && of_others[0].node != 7, started_again.str());

	// Every storage with the first stage's tables takes in a copy, a turn in 6 s, so each step's rows wait for one.
	RecoveryRates slow_turns = round_rates();
	slow_turns.max_storage_turn_s = 6;
	HandSetCluster rows_wait(slow_turns);
	for (int node : { 0, 1, 2, 9, 10, 11, 18, 19, 20 })
		rows_wait.stores(node, { 1, 2 });
	walk(rows_wait, 5);
	CHECK(rows_wait.measured_once(RecoveryPart::steady, 5, 5 * 6), rows_wait.str());
}

// Steps are due 3 s each. Six are made, one a second, and then none until the end. The row counts through its last
// step, however long the next one was waited for. After fewer steps than count, the row is said to be left unjudged.
TEST(recovery_pace_counts_a_row_through_its_last_step)
{
	const auto stop_after = [](HandSetCluster &cluster, int steps, int waited_s) {
		cluster.reach_step(cluster.truth.connected_nodes(), 0);
		for (int32_t step = 1; step <= steps; step++) {
			cluster.pass(1);
			cluster.reach_step(cluster.truth.connected_nodes(), step);
		}
		cluster.pass(waited_s);
		cluster.pace.on_run_end();
	};
	const std::pair unjudged{ RecoveryPart::steady, std::string("it was cut short after too few steps") };
	for (const int waited_s : { 20, 30 }) {
		HandSetCluster enough;
		stop_after(enough, 6, waited_s);
		CHECK(enough.measured_once(RecoveryPart::steady, 6, 6 * 3), enough.str());
		CHECK(!enough.pace.unjudged_parts().contains(unjudged), enough.str());
		HandSetCluster few;
		stop_after(few, 2, waited_s);
		CHECK(few.measured(RecoveryPart::steady).empty() && few.pace.unjudged_parts().at(unjudged) == 1,
			few.str());
	}
}

// Node 7 is of the slow kind, whose core takes three times as long over the same work. Its 0.36 s a second count as the
// 0.12 s that the work would take of a nominal core.
TEST(recovery_pace_counts_a_slow_core_as_the_nominal_cores_time)
{
	RecoveryRates two_kinds = round_rates();
	two_kinds.storage_by_device_kind.push_back(two_kinds.storage_by_device_kind[0]);
	two_kinds.token_step.stages.assign(3, { .compute_s = { 1, 1 }, .replay_s = { 0.25, 0.25 } });
	two_kinds.token_step.head_s = { 0, 0 };
	two_kinds.chunk_step = two_kinds.token_step;
	HandSetCluster cluster(two_kinds, HandSetCluster::one_token_a_step({ 7 }));
	cluster.reach_step(cluster.truth.connected_nodes(), 0);
	for (int32_t step = 1; step <= 5; step++) {
		cluster.sim->nodes[7].device.core_charged_ns += common::s_to_ns(0.36);
		cluster.pass(1);
		cluster.reach_step(cluster.truth.connected_nodes(), step);
	}
	cluster.pace.on_run_end();
	const std::vector<MeasuredPart> core = cluster.measured(RecoveryPart::core_steady);
	CHECK(core.size() == 1 && core[0].node == 7 && is_near(core[0].took_s, 5 * 0.12) &&
			is_near(core[0].expected_s, 5 * 0.1),
		cluster.str());
}

// Every node makes a chunk a second. Node 7 asks for the chunk's values and takes their pieces for 0.06 s of its core,
// and gives its own to the nodes of the other shards for as long. While it is behind, the pieces are due only if it
// lacked them, and nothing is due again when it replays the chunks. Alone on its shard, it gives to twice as many.
TEST(recovery_pace_times_a_core_by_the_steps_that_its_node_makes)
{
	RecoveryRates rates = round_rates();
	for (RecoveryRates::Step::Stage &stage : rates.chunk_step.stages)
		stage.asks_core = { .taken_s = 0.02, .given_in_stage_s = 0.03 },
		stage.pieces_core = { .taken_s = 0.04, .given_in_stage_s = 0.03 };
	SimulateOptions options = with({});
	options.requests = 2;
	options.prompt = 56;
	const auto read_prompt = [&](HandSetCluster &cluster, double busy_s, bool is_behind) {
		std::vector<int> others = cluster.truth.connected_nodes();
		std::erase(others, 7);
		for (int chunk = 1; chunk <= 5; chunk++) {
			cluster.sim->nodes[7].device.core_charged_ns += common::s_to_ns(busy_s);
			cluster.reach_position(others, is_behind ? options.prompt : 8 * chunk);
			cluster.reach_position({ 7 }, 8 * chunk);
			cluster.pass(1);
		}
	};
	const auto core_steady = [](HandSetCluster &cluster) {
		cluster.kill({ 7 });
		cluster.pace.on_run_end();
		return cluster.measured(RecoveryPart::core_steady);
	};
	const auto core_behind = [&](HandSetCluster &cluster) {
		core_steady(cluster);
		return cluster.measured(RecoveryPart::core_recovery);
	};
	const double due_s = 0.1 + 0.06 + 0.06;
	HandSetCluster as_due(rates, options), too_much(rates, options);
	read_prompt(as_due, due_s + 0.01, false);
	const std::vector<MeasuredPart> due = core_steady(as_due);
	CHECK(due.size() == 1 && is_near(due[0].took_s, 5 * (due_s + 0.01)) && is_near(due[0].expected_s, 5 * due_s),
		as_due.str());
	read_prompt(too_much, 1.6 * due_s, false);
	const std::vector<MeasuredPart> of_too_much = core_steady(too_much);
	CHECK(of_too_much.size() == 1 && is_slow(of_too_much[0]), too_much.str());
	// Two ranges of each of two providers, asked of others meanwhile, may still come: 100 pieces each, 1 ms a
	// piece.
	RecoveryRates large_ranges = rates;
	large_ranges.range_bytes = 100 * piece_bytes;
	large_ranges.core_work.weights_piece_taken_s = 0.001;
	HandSetCluster takes_late_ones(large_ranges, options);
	read_prompt(takes_late_ones, 1.5 * due_s + 0.35 / 5, false);
	const std::vector<MeasuredPart> of_late_ones = core_steady(takes_late_ones);
	CHECK(of_late_ones.size() == 1 && !is_slow(of_late_ones[0]), takes_late_ones.str());

	HandSetCluster behind(rates, options), again(rates, options), alone(rates, options);
	read_prompt(behind, 0.1 + 0.02, true);
	const std::vector<MeasuredPart> of_behind = core_behind(behind);
	CHECK(of_behind.size() == 1 && of_behind[0].node == 7 && is_near(of_behind[0].ratio_to_expected(), 1),
		behind.str());
	read_prompt(again, due_s, false);
	read_prompt(again, 0.1 + 0.02, true);
	const std::vector<MeasuredPart> of_again = core_behind(again);
	CHECK(of_again.size() == 1 && of_again[0].node == 7 && is_near(of_again[0].expected_s, 5 * 0.1), again.str());
	alone.kill({ 16 });
	read_prompt(alone, 0.1 + 0.06 + 2 * 0.06 + 0.01, false);
	const std::vector<MeasuredPart> of_alone = core_steady(alone);
	CHECK(of_alone.size() == 1 && of_alone[0].ratio_to_expected() < 1.1, alone.str());
}

// Node 7 takes a snapshot of shard 1, and first three values a second into the log of that shard's stage, where it is
// not itself. Each is due one ask, whether it asked for it once or, for nothing, five times.
TEST(recovery_pace_times_a_core_by_the_values_it_copies_each_asked_for_once)
{
	RecoveryRates rates = round_rates();
	rates.core_work.value_ask_s = 0.03;
	const auto copy_values = [](HandSetCluster &cluster, int asks) {
		const Layout &layout = cluster.sim->env.layout;
		const RequestId id{ .requester = layout.N, .number = 1 };
		constexpr int shard = 1, values = 3;
		cluster.is_assigned(7, { 7, shard });
		cluster.reach_step(cluster.truth.connected_nodes(), 0);
		cluster.sim->nodes[shard].storage.snapshots[snapshot_name(id, shard, 0, 0)] = {};
		for (int32_t second = 0; second < 5; second++) {
			for (int32_t value = 0; value < values * asks; value++)
				cluster.sim->nodes[7].storage.append_log({ id, layout.stage(shard) },
					partial_sum_name(
						id, shard, handoff_allreduce, second * values + value % values),
					std::make_shared<const std::vector<char>>(8), Priority::extra_copy);
			cluster.sim->nodes[7].device.core_charged_ns += common::s_to_ns(0.1 + values * asks * 0.03);
			cluster.pass(1);
			cluster.reach_step(cluster.truth.connected_nodes(), second + 1);
		}
		cluster.pace.on_run_end();
		return cluster.measured(RecoveryPart::core_recovery);
	};
	const double due_s = 5 * (0.1 + 3 * 0.03);
	HandSetCluster once(rates), again_and_again(rates);
	const std::vector<MeasuredPart> of_once = copy_values(once, 1);
	CHECK(of_once.size() == 1 && of_once[0].node == 7 && is_near(of_once[0].took_s, due_s) &&
			is_near(of_once[0].expected_s, due_s),
		once.str());
	const std::vector<MeasuredPart> of_again = copy_values(again_and_again, 5);
	CHECK(of_again.size() == 1 && is_near(of_again[0].expected_s, due_s), again_and_again.str());
	CHECK(again_and_again.only_slow_is("(core-recovery)"), again_and_again.str());
}

// Node 7 does no more than is due in either run, but that is too large a share of its core if it is of steps of one
// token. The pieces of a chunk do not count, beyond those of such a step: it takes and gives them for 0.12 s a second.
TEST(recovery_pace_holds_a_core_to_a_share_of_the_steady_seconds)
{
	const auto share_of = [](const RecoveryRates &rates, int prompt, double busy_s) {
		SimulateOptions options = with({});
		options.requests = 2;
		options.prompt = prompt;
		HandSetCluster cluster(rates, options);
		for (int chunk = 1; chunk <= 5; chunk++) {
			cluster.sim->nodes[7].device.core_charged_ns += common::s_to_ns(busy_s);
			cluster.reach_position(cluster.truth.connected_nodes(), 8 * chunk);
			cluster.pass(1);
		}
		cluster.pace.on_run_end();
		const std::vector<MeasuredPart> share = cluster.measured(RecoveryPart::core_steady_share);
		CHECK(share.size() == 1 && share[0].node == 7 && is_near(share[0].expected_s, 5 * 0.15), cluster.str());
		CHECK(cluster.measured(RecoveryPart::core_steady).size() == 1 &&
				!is_slow(cluster.measured(RecoveryPart::core_steady)[0]),
			cluster.str());
		return share[0];
	};
	RecoveryRates chunks = round_rates();
	for (RecoveryRates::Step::Stage &stage : chunks.chunk_step.stages)
		stage.pieces_core = { .taken_s = 0.06, .given_in_stage_s = 0.06 };
	const MeasuredPart of_chunks = share_of(chunks, 56, 0.1 + 0.12 + 0.04);
	CHECK(is_near(of_chunks.took_s, 5 * 0.14) && !is_slow(of_chunks));
	RecoveryRates tokens = round_rates();
	tokens.core_work.always_share = 0.2;
	CHECK(is_slow(share_of(tokens, 56, 0.2)));
}

// The seconds in which a request goes on may end in the middle of a chunk: node 7 has taken its pieces then, and has
// given those of the one before. The loss shows at the next look, after the sixth second.
TEST(recovery_pace_times_a_core_by_the_step_that_a_loss_cuts_short)
{
	RecoveryRates rates = round_rates();
	for (RecoveryRates::Step::Stage &stage : rates.chunk_step.stages)
		stage.pieces_core = { .taken_s = 0.04 };
	SimulateOptions options = with({});
	options.requests = 2;
	options.prompt = 56;
	HandSetCluster cluster(rates, options);
	for (int chunk = 1; chunk <= 5; chunk++) {
		cluster.sim->nodes[7].device.core_charged_ns += common::s_to_ns(0.2);
		cluster.reach_position(cluster.truth.connected_nodes(), 8 * chunk);
		cluster.pass(1);
	}
	cluster.kill({ 1, 10, 19 });
	cluster.pass(2);
	cluster.pace.on_run_end();
	const std::vector<MeasuredPart> steady = cluster.measured(RecoveryPart::core_steady);
	CHECK(steady.size() == 1 && steady[0].node == 7 && is_near(steady[0].expected_s, 6 * 0.1 + 5 * 0.04 + 0.04),
		cluster.str());
}

// Two requesters wait for their tokens, though one request waits for its turn. Each asks a node of the first stage or
// of the last one, as those have the tokens.
TEST(recovery_pace_times_a_core_by_the_requesters_that_ask_it)
{
	RecoveryRates rates = round_rates();
	rates.core_work.requester_asks_share = 0.05;
	for (const auto &[node, asked_by] : { std::pair{ 1, 2 }, { 4, 0 }, { 7, 2 } }) {
		HandSetCluster cluster(rates);
		for (auto &request : cluster.sim->requests)
			request.process->start(cluster.sim->env.queue.now, 0);
		for (int32_t step = 0; step < 6; step++) {
			cluster.sim->nodes[node].device.core_charged_ns += common::s_to_ns(0.3);
			cluster.reach_step(cluster.truth.connected_nodes(), step);
			cluster.pass(1);
		}
		cluster.pace.on_run_end();
		const std::vector<MeasuredPart> steady = cluster.measured(RecoveryPart::core_steady);
		CHECK(steady.size() == 1 && steady[0].node == node &&
				is_near(steady[0].expected_s, 6 * (0.1 + asked_by * 0.05)),
			cluster.str());
	}
}

// A step takes a second on each stage, and the second stage writes a chunk's log in 4 s. It begins no step before the
// log of the step two before is written. So from the third chunk on it goes at the pace of the writes, and so do the
// two steps after the prompt.
TEST(step_schedule_waits_for_the_logs_that_the_chunks_leave)
{
	RecoveryRates rates = round_rates();
	rates.chunk_step.stages[1].log_s = 4;
	SimulateOptions options = with({});
	options.prompt = 48;
	HandSetCluster cluster(rates, options);
	const RecoveryFacts facts{ .truth = cluster.truth, .rates = rates };
	StepSchedule schedule(3), after_prompt = StepSchedule::after(facts, 1, 5);
	const std::vector<double> due_s = { 3, 1, 4, 4, 4, 4, 4, 4, 3 };
	for (int32_t step = 0; step < std::ssize(due_s); step++) {
		const double step_s = schedule.add_step(facts, 1, step);
		CHECK(is_near(step_s, due_s[common::narrow<size_t>(step)]), std::format("step {}: {} s", step, step_s));
		if (step > 5)
			CHECK(is_near(after_prompt.add_step(facts, 1, step), step_s), std::format("step {}", step));
	}
}

// Node 4 replays eleven steps of its own log, and takes in a shard of 100 bytes, 20 a second, for half its core. So for
// 5 s a step takes twice as long.
TEST(recovery_pace_times_a_replay_beside_the_weights_that_its_node_takes)
{
	RecoveryRates rates = round_rates();
	rates.core_work.weights_piece_taken_s = 0.5 * piece_bytes / 20;
	HandSetCluster cluster(rates);
	cluster.kill({ 13 });
	cluster.is_assigned(4, { 0, 4 });
	cluster.stores(4, { 4 });
	cluster.log_through({ 4 }, 10);
	std::vector<int> others = cluster.truth.connected_nodes();
	std::erase_if(others, [](int node) { return node == 4 || node == 13; });
	cluster.pass(1);
	cluster.reach_step(others, 10);
	cluster.pass(5);
	cluster.reach_step({ 4 }, 10);
	CHECK(cluster.measured_once(RecoveryPart::caught_up, 5, 10 * 0.5 + 0.25), cluster.str());
}

// A shard with no node, and a load, while a running node cannot be reached or the nodes cannot compute a request. A
// shard whose nodes were stopped and run again waits for no other node.
TEST(recovery_pace_times_nothing_while_no_request_can_be_computed)
{
	HandSetCluster cut;
	cut.kill({ 4, 13 });
	cut.pass(5);
	cut.sim->add_cut({ 0 }, {});
	cut.pass(10);
	CHECK(cut.truth.connected_nodes().size() == 19 && find_slow_parts(cut.pace).empty(), cut.str());

	HandSetCluster infeasible;
	infeasible.kill({ 4, 13 });
	infeasible.pass(5);
	infeasible.pass(10, false);
	CHECK(find_slow_parts(infeasible.pace).empty(), infeasible.str());

	HandSetCluster loads;
	loads.restart(4);
	loads.pass(1, false);
	loads.finish_loading(4);
	CHECK(loads.pace.measured_parts().empty(), loads.str());

	HandSetCluster stopped;
	stopped.unfinished_requests.clear();
	stopped.sim->stop(4);
	stopped.sim->stop(13);
	stopped.pass(3);
	stopped.sim->resume(4);
	stopped.sim->resume(13);
	stopped.pass(20);
	CHECK(stopped.pace.measured_parts().empty() && find_slow_parts(stopped.pace).empty(), stopped.str());
}

}  // namespace simulator
