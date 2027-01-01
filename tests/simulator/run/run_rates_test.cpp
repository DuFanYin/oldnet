// Tests of a run's rates (simulator/run/run_rates.h).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>

#include "common/indexed_vector.h"
#include "planning/numbers.h"
#include "simulator/run/run.h"
#include "simulator/run/run_rates.h"
#include "tests/check.h"
#include "tests/simulator/harness.h"

using namespace protocol;
using namespace simulator;

// If nothing is lost on the way and no parity is sent, which the plan leaves out, the times that both have are the
// same.
TEST(run_rates_match_the_plans_numbers)
{
	SimulateOptions options = small_layout(16);
	options.network.loss = options.network.late_probability = 0;
	const RecoveryRates with_parities = rates_of(RunFacts(options));
	options.settings.parity = 0;
	const RunFacts facts(options);
	const Settings &settings = facts.settings;
	const planning::Conditions &conditions = facts.conditions;
	const planning::Numbers numbers = planning::numbers(conditions,
		{ settings.failure_timeout_ms / 1e3, settings.refresh_interval_ms / 1e3,
			settings.gossip_interval_ms / 1e3 });
	const RecoveryRates rates = rates_of(facts);
	const auto same = [](double a, double b) { return std::fabs(a - b) <= 1e-6 * b; };
	CHECK(same(rates.timeout_s, settings.failure_timeout_ms / 1e3));
	CHECK(same(rates.spread_s, numbers.gossip_spread_s));
	CHECK(same(rates.first_answer_s, numbers.retry_interval_s));
	// The last piece of a range is not full.
	CHECK(std::fabs(rates.shard_bytes / rates.uplink_bytes_per_s - numbers.pull_s) <= 1e-3 * numbers.pull_s,
		std::format("a shard pulled in {:.3f} s, by the plan {:.3f}",
			rates.shard_bytes / rates.uplink_bytes_per_s, numbers.pull_s));
	CHECK(with_parities.shard_bytes > rates.shard_bytes && with_parities.shard_bytes < 1.05 * rates.shard_bytes);
	CHECK(same(with_parities.core_work.sent_per_weights_piece,
		with_parities.shard_bytes / rates.shard_bytes * rates.core_work.sent_per_weights_piece));
	CHECK(same(rates.storage_by_device_kind[0].load_s, conditions.load_s),
		std::format("loaded in {:.3f} s, by the plan {:.3f}", rates.storage_by_device_kind[0].load_s,
			conditions.load_s));
	// A step of one token on the slowest stage: its compute and its waits.
	const IndexedVector<int> nominal(facts.layout.G, 0);
	const RecoveryRates::Step::Stage &stage = rates.token_step.stages[rates.token_step.slowest_stage(nominal)];
	CHECK(same(stage.compute_s[0] + stage.wait_for_others_s, conditions.step_s),
		std::format("a step in {:.4f} s, by the plan {:.4f}", stage.compute_s[0] + stage.wait_for_others_s,
			conditions.step_s));
}

// A step's log has the values that the protocol logs of it (logged_values), each at its size. Here a stage's output is
// 32784 bytes, a sum or a partial sum 8192, the head's input 8192 and the head's sum 8:
// - the first stage: the sum of its all-reduce, its output, its own partial sum of the handoff;
// - the middle one: the output and the handoff's sum of the stage before as well;
// - the last one: those two of the stage before, the sums of its two all-reduces, the head's sum and the head's input.
TEST(run_rates_reckon_a_steps_log_with_each_value_that_is_logged)
{
	SimulateOptions options = small_layout(16);
	options.device.storage.latency_ms = 0;
	const RunFacts facts(options);
	const RecoveryRates rates = rates_of(facts);
	const double bytes_per_s = rates.storage_by_device_kind[0].bytes_per_s;
	CHECK(bytes_per_s > 0);
	CHECK_EQ(facts.layout.G, 3);
	const auto logged_bytes = [&](int stage) {
		return std::llround(rates.token_step.stages[stage].log_s * bytes_per_s);
	};
	CHECK_EQ(logged_bytes(0), 8192 + 32784 + 8192);
	CHECK_EQ(logged_bytes(1), 32784 + 8192 + 8192 + 32784 + 8192);
	CHECK_EQ(logged_bytes(2), 32784 + 8192 + 2 * 8192 + 8 + 8192);
}

// As many nodes at once as the protocol asks, which goes by its settings and not by the links as they are.
TEST(run_rates_have_as_many_providers_at_once_as_the_settings_say)
{
	SimulateOptions options = small_layout(16);
	CHECK_EQ(rates_of(RunFacts(options)).max_providers, 5);  // 100 down, 20 up
	options.settings.up_mbit = 50;
	options.given.insert("set up_mbit");
	CHECK_EQ(rates_of(RunFacts(options)).max_providers, 2);
}

// The wait at the end of a range is shorter if as much is lost in bursts, which few ranges meet, and never shorter than
// what is late takes by itself: a range has 586 pieces, and some 58 of them are late if a tenth is. So does its window
// wait for lost pieces, mostly for one if there are many, and hardly ever if there are few.
TEST(run_rates_count_late_pieces_one_by_one_and_lost_ones_by_bursts)
{
	const auto wait_s = [](double loss, double burst_ms, double late_probability) {
		SimulateOptions options = small_layout(16);
		options.network.loss = loss;
		options.network.burst_ms = burst_ms;
		options.network.late_probability = late_probability;
		const RecoveryRates rates = rates_of(RunFacts(options));
		return std::pair(rates.range_retry_s, rates.window_stall_share);
	};
	const auto [lost, stalled] = wait_s(0.05, 0, 0);
	const double lost_in_bursts = wait_s(0.05, 62, 0).first, late = wait_s(0, 0, 0.1).first;
	const double both_in_bursts = wait_s(0.05, 62, 0.1).first;
	const std::string text = std::format("lost {:.3f} s, in bursts {:.3f}, late {:.3f}, late and in bursts {:.3f}",
		lost, lost_in_bursts, late, both_in_bursts);
	CHECK_EQ(wait_s(0, 62, 0).first, 0, text);
	CHECK(lost_in_bursts > 0 && lost_in_bursts < lost / 2, text);
	CHECK_EQ(late, wait_s(0, 62, 0.1).first, text);
	CHECK(both_in_bursts > late, text);
	CHECK(stalled > 0.19 && stalled <= 0.2, std::format("{}", stalled));
	CHECK(wait_s(0.001, 0, 0).second < 0.01 && wait_s(0, 0, 0).second == 0);
}

// What the network brings twice costs the core twice. The head waits for its input to reach every shard: without a loss
// for the ask alone, and with a twentieth lost in bursts of 35 ms, which about one step in four meets, for a quarter of
// a burst and a retry interval of 75 ms more.
TEST(run_rates_reckon_what_arrives_twice_and_what_the_heads_input_loses)
{
	SimulateOptions options = small_layout(16);
	options.network.loss = 0;
	const RecoveryRates rates = rates_of(RunFacts(options));
	options.network.duplicate_probability = 0.5;
	const RecoveryRates twice = rates_of(RunFacts(options));
	const auto same = [](double a, double b) { return std::abs(a - b) < 1e-12; };
	const auto taken_s = [](const RecoveryRates &of) { return of.token_step.stages[1].pieces_core.taken_s; };
	CHECK(same(taken_s(twice), 1.5 * taken_s(rates)));
	CHECK(same(twice.core_work.value_piece_taken_s, 1.5 * rates.core_work.value_piece_taken_s));
	CHECK(same(twice.core_work.piece_given_s, rates.core_work.piece_given_s));
	options.network.duplicate_probability = 0;
	options.network.loss = 0.05;
	options.network.burst_ms = 35;
	const RecoveryRates in_bursts = rates_of(RunFacts(options));
	const double longer_s = in_bursts.token_step.head_waits_s - rates.token_step.head_waits_s;
	CHECK(longer_s > 0.02 && longer_s < 0.04, std::format("{:.3f} s", longer_s));
}

// The model of the target layout and the oracle's rates, as formulas/cited.tsv cites them, give the same times: a
// replayed step and one that a node fills its log with (formulas/replay.py), a log written (formulas/log.py), the table
// rows read and what a step's pieces take of the core (formulas/token_time.py).
TEST(run_rates_give_a_step_and_its_log_the_times_of_the_model)
{
	const std::filesystem::path root = std::filesystem::path(__FILE__).parent_path() / "../../..";
	SimulateOptions options = with_arguments({},
		{ "--stages", "20", "--shards-per-stage", "16", "--replication", "1", "--extra-nodes", "0",
			"--shards-per-node", "8", "--profile",
			(root / "simulator/profiles/qwen4-20x16.txt").string() });
	const RecoveryRates rates = rates_of(RunFacts(options));
	std::map<std::string, std::string> cited;
	std::ifstream lines(root / "formulas/cited.tsv");
	for (std::string line; std::getline(lines, line);) {
		std::istringstream words(line);
		std::string section, key, value;
		if (words >> section >> key >> value &&
			(section == "replay" || section == "token_time" || section == "log"))
			cited[key] = value;
	}
	const auto check_stage = [&](const std::string &key, int stage) {
		CHECK_EQ(std::format("{:.0f}", rates.token_step.stages[stage].replay_s[0] * 1e3), cited[key], key);
	};
	check_stage("replay_stage1_ms", 1);
	check_stage("replay_stage2_ms", 2);
	check_stage("replay_last_ms", 19);
	const auto pieces_core_ms = [](const RecoveryRates::Step &step) {
		const auto total_ms = [&](int stage) {
			const RecoveryRates::Step::Stage::ValuesCore &pieces = step.stages[stage].pieces_core;
			return (pieces.taken_s + pieces.given_in_stage_s + pieces.given_on_s) * 1e3;
		};
		return std::format("{:.1f},{:.1f},{:.1f}", total_ms(0), total_ms(1), total_ms(19));
	};
	CHECK_EQ(pieces_core_ms(rates.token_step), cited["token_pieces_core_ms"]);
	CHECK_EQ(pieces_core_ms(rates.chunk_step), cited["chunk_pieces_core_ms"]);

	// Each value written, and each row read, is an access of the storage.
	const auto in_ms = [](double seconds) { return std::format("{:.1f}", seconds * 1e3); };
	CHECK_EQ(in_ms(rates.token_step.stages[0].rows_s), cited["rows_ms"]);
	CHECK_EQ(in_ms(rates.token_step.stages[0].log_s), cited["written_stage0_ms"]);
	CHECK_EQ(in_ms(rates.token_step.stages[1].log_s), cited["written_middle_ms"]);
	CHECK_EQ(in_ms(rates.token_step.stages[19].log_s), cited["written_last_ms"]);
	// A step of the log filled where nothing is lost, and the same if only the links bound it.
	options.network.loss = 0;
	const RecoveryRates::Step::Stage filled = rates_of(RunFacts(options)).token_step.stages[1];
	CHECK_EQ(in_ms(filled.fill_round_s / rates.max_providers) + "," +
			in_ms((filled.input_bytes + filled.sum_bytes) / rates.downlink_bytes_per_s),
		cited["fill_step_ms"]);
}

// A request is made in that time, but not in a third of it. With kept asks off it takes longer, and is still made in
// time.
TEST(run_rates_longest_request_follows_the_pace_of_the_run)
{
	const SimulateOptions options = small_layout(16);
	const double max_s = longest_unharmed_request_s(RunFacts(options));
	const RunResult result = run(options, 1);
	CHECK(result.is_ok && result.last_request_completed_at_s - options.first_start_s < max_s &&
			result.last_request_completed_at_s - options.first_start_s > max_s / 3,
		std::format("made {:.1f} s after its start, within {:.1f}",
			result.last_request_completed_at_s - options.first_start_s, max_s));
	SimulateOptions without_kept_asks = options;
	without_kept_asks.settings.kept_asks = 0;
	const RunResult slower_result = run(without_kept_asks, 1);
	CHECK(slower_result.is_ok && slower_result.last_request_completed_at_s > result.last_request_completed_at_s &&
			slower_result.last_request_completed_at_s - options.first_start_s <
				longest_unharmed_request_s(RunFacts(without_kept_asks)),
		std::format("made {:.1f} s after its start, within {:.1f}",
			slower_result.last_request_completed_at_s - options.first_start_s,
			longest_unharmed_request_s(RunFacts(without_kept_asks))));
	SimulateOptions twice_the_tokens = options;
	twice_the_tokens.n_gen *= 2;
	CHECK(longest_unharmed_request_s(RunFacts(twice_the_tokens)) > 1.5 * max_s);
}
