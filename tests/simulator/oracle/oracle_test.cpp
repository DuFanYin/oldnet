// Tests of the oracle (simulator/oracle/oracle.h), on correct runs and on runs broken on purpose.
#include <algorithm>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "simulator/oracle/oracle.h"
#include "simulator/run/build.h"
#include "simulator/run/run_rates.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// The small layout: nodes 4 and 13 are on shard 4, and each storage has the three shards of its node's stage.
SimulateOptions with(std::vector<std::string> faults)
{
	SimulateOptions options = small_layout();
	options.faults = std::move(faults);
	return options;
}

const RequestId request_1{ 22, 1 };

struct WatchedRun {
	std::unique_ptr<SimulatedCluster> sim;
	Oracle oracle;
	explicit WatchedRun(const SimulateOptions &options)
		: WatchedRun(RunFacts(options))
	{
	}
	explicit WatchedRun(const RunFacts &facts)
		: sim(build(facts, 1)),
		  oracle(*sim, recovery_bound_of(facts, rates_of(facts)), rates_of(facts))
	{
		sim->watcher = &oracle;
	}
	bool is_done() const { return sim->process_of_request(1)->has_all_tokens(); }
	void run_to(double seconds, bool stops_when_done = false)
	{
		sim->run_until(Time::from_s(seconds), [&] { return stops_when_done && is_done(); });
	}
};

bool has_text(const std::vector<std::string> &lines, const std::string &text)
{
	return std::any_of(lines.begin(), lines.end(),
		[&](const std::string &line) { return line.find(text) != std::string::npos; });
}

bool has_text(const std::vector<Problem> &problems, const std::string &text)
{
	return std::any_of(problems.begin(), problems.end(),
		[&](const Problem &problem) { return problem.text.find(text) != std::string::npos; });
}

// For a test to write what no node would write.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): a node gives nobody its lane to write to
Lane &lane_of(SimulatedNode &node) { return const_cast<Lane &>(node.device.node->lane()); }

ValueName value_in(const FakeStorage &storage, const LogId &log, ValueKind kind, int32_t step)
{
	for (const auto &[name, bytes] : storage.logs.at(log))
		if (name.kind == kind && name.step == step)
			return name;
	CHECK(false, std::format("no value of kind {} and step {} in the log", std::to_underlying(kind), step));
	return {};
}

// What the oracle reports for the node once its storage has lost this value. before: the node's state before an input.
std::vector<std::string> false_records_without(
	WatchedRun &watched, int node, const LogId &log, const ValueName &name, const NodeState &before)
{
	auto &values = watched.sim->nodes[node].storage.logs.at(log);
	auto value = values.extract(name);
	CHECK(!value.empty(), name.str());
	watched.oracle.false_records.clear();
	watched.oracle.on_input_handled(node, before);
	values.insert(std::move(value));
	return std::exchange(watched.oracle.false_records, {});
}

// Returns the second in which a request is reported to stand still (0: not within 200 s).
int run_until_stalled(WatchedRun &watched)
{
	for (int second = 11; second <= 200; second++) {
		watched.run_to(second);
		if (!watched.oracle.stalled_requests.empty())
			return second;
	}
	return 0;
}

// The same for a run in which shard 4 computes nothing from 10 s on, with these faults beside it.
int stalled_at(std::vector<std::string> other_faults)
{
	other_faults.push_back("hang:4,13@10");
	WatchedRun watched(with(std::move(other_faults)));
	return run_until_stalled(watched);
}

}  // namespace

TEST(oracle_finds_nothing_wrong_when_a_shard_recovers_from_the_logs)
{
	WatchedRun watched(with({ "kill:4,13@10" }));
	watched.run_to(120);
	CHECK(watched.is_done());
	CHECK(watched.oracle.is_over(1));
	CHECK(watched.oracle.stalled_requests.empty());
	CHECK(watched.oracle.false_records.empty());
	CHECK(watched.oracle.unexcused_rollbacks.empty());
	CHECK_EQ(watched.oracle.idle_count, 0);
	CHECK(watched.oracle.max_stall_share > 0.1 && watched.oracle.max_stall_share < 0.8,
		std::format("{:.2f} of the longest a recovery takes", watched.oracle.max_stall_share));
	CHECK(watched.oracle.verify().problems.empty());
	CHECK(watched.oracle.find_unreleased_state().empty());
	CHECK(watched.oracle.describe_waiting().empty());
}

// If a shard is lost, the node that moves there gives up its KV cache as it leaves its own shard, the only one that
// goes back, and replays the steps in its stage's log.
TEST(oracle_counts_replayed_steps_and_kv_cache_rollbacks)
{
	WatchedRun without_faults(with({}));
	without_faults.run_to(80, true);
	CHECK(without_faults.is_done());
	CHECK_EQ(without_faults.oracle.replayed_step_count, 0);
	CHECK_EQ(without_faults.oracle.kv_cache_rollback_count, 0);
	WatchedRun lost(with({ "kill:4,13@10" }));
	lost.run_to(80, true);
	CHECK(lost.is_done() && lost.oracle.replayed_step_count >= 5 && lost.oracle.kv_cache_rollback_count == 1,
		std::format("{} steps of a log, {} KV caches taken back", lost.oracle.replayed_step_count,
			lost.oracle.kv_cache_rollback_count));
}

// Shard 4's nodes compute nothing from 10 s on and answer as ever, so the protocol has no fault to find. What happens
// beside it does not delay the report: storages wiped one after another, a node of another shard killed, the requester
// stopped.
TEST(oracle_reports_a_stalled_request_whatever_happens_beside_it)
{
	std::vector<std::string> wipes;
	for (int second = 15; second < 200; second += 15)
		wipes.push_back(std::format("wipe:5@{}-{}", second, second + 2));
	const std::vector<std::vector<std::string>> beside = { {}, wipes, { "kill:12@30", "kill:16@50" },
		{ "stop:r0@11-400" } };
	for (const std::vector<std::string> &faults : beside) {
		SimulateOptions options = with(faults);
		options.faults.push_back("hang:4,13@10");
		const RunFacts facts(options);
		WatchedRun watched(facts);
		const std::string name = faults.empty() ? "alone" : faults[0];
		watched.run_to(11);
		const RecoveryBound recovery = recovery_bound_of(facts, rates_of(facts));
		// At most a few steps have to be produced again, and one storage filled.
		const double max_stall_s = recovery.longest_s(watched.sim->env.references.at(1).steps, 12, 12, 1);
		watched.run_to(15);
		CHECK(watched.oracle.stalled_requests.empty(), name);
		watched.run_to(12 + max_stall_s);
		CHECK(watched.oracle.stalled_requests.size() == 1 &&
				has_text(watched.oracle.stalled_requests, "stands still"),
			std::format("{}: {} said by {:.0f} s {}", name, watched.oracle.stalled_requests.size(),
				12 + max_stall_s,
				watched.oracle.stalled_requests.empty() ? "" : watched.oracle.stalled_requests[0]));
		CHECK(!watched.oracle.is_over(1));
		CHECK(has_text(watched.oracle.verify().problems, "no progress to its end"));
		CHECK(!watched.oracle.describe_waiting().empty());
	}
}

// A token that the requester takes is progress. A loss is all nodes of a shard, or the only node of a shard that was at
// the last step. If a node fails and another on its shard is as far, that is no such loss.
TEST(oracle_counts_a_stall_from_the_last_progress_or_loss)
{
	const int alone = stalled_at({});
	CHECK(alone > 15 && alone < 25, std::format("at {} s", alone));
	CHECK_EQ(stalled_at({ "kill:8@14" }), alone);
	CHECK_EQ(stalled_at({ "restart:17@14-15" }), alone);
	CHECK(stalled_at({ "restart:17@14-15", "kill:8@15.5" }) > alone + 3);
	CHECK(stalled_at({ "kill:8,17@14" }) > alone + 3);
	CHECK(stalled_at({ "stop:r0@9-16" }) > alone + 3);
}

// Even if that work is done by now. Shard 5's nodes restart without KV caches and produce eight steps again. While
// neither was there, one pull was still to come. If their storages are wiped, both pull.
TEST(oracle_allows_a_stall_the_time_of_the_most_work_there_was)
{
	const std::vector<std::pair<std::string, int>> lost = { { "restart:5,14@12-13", 1 }, { "wipe:5,14@12-13", 2 } };
	for (const auto &[fault, pulls] : lost) {
		WatchedRun watched(with({ "hang:4,13@10", fault }));
		CHECK(run_until_stalled(watched) > 0, fault);
		const double max_s =
			watched.oracle.recovery_bound.longest_s(watched.sim->env.references.at(1).steps, 8, 8, pulls);
		CHECK(watched.oracle.stalled_requests.size() == 1 &&
				has_text(watched.oracle.stalled_requests,
					std::format(
						"a recovery takes {:.0f} s at the most; step 8 is not made", max_s)),
			std::format("{}: {:.0f} s by hand; {}", fault, max_s, watched.oracle.stalled_requests[0]));
	}
}

// While its requester is away, a request still has to produce its steps.
TEST(oracle_expects_no_tokens_at_a_stopped_requester_and_no_steps_out_of_turn)
{
	SimulateOptions options = with({ "stop:r0@11-400" });
	options.n_gen = 120;
	WatchedRun away(options);
	away.run_to(390);
	CHECK(away.oracle.stalled_requests.empty(),
		away.oracle.stalled_requests.empty() ? "" : away.oracle.stalled_requests[0]);
	CHECK(!away.is_done());
	CHECK(!away.oracle.is_over(1));
	SimulateOptions two_requests = with({});
	two_requests.n_gen = 120;
	two_requests.requests = 2;
	two_requests.gap_after_start_s = 0;
	WatchedRun in_turn(two_requests);
	in_turn.run_to(120);
	CHECK(in_turn.oracle.stalled_requests.empty(),
		in_turn.oracle.stalled_requests.empty() ? "" : in_turn.oracle.stalled_requests[0]);
	CHECK(!in_turn.is_done());
}

TEST(oracle_knows_when_a_request_is_over)
{
	WatchedRun cut(with({ "cut:r0@12" }));
	cut.run_to(13);
	CHECK(!cut.oracle.is_over(1));
	cut.run_to(80);
	CHECK(cut.oracle.is_over(1));
	CHECK(!cut.is_done());
	CHECK(cut.oracle.verify().problems.empty());
	SimulateOptions options = with({});
	options.requests = 2;
	options.one_requester = true;
	options.gap_after_start_s = 10;
	WatchedRun given_up(options);
	given_up.run_to(10);
	CHECK(!given_up.oracle.is_over(1));
	given_up.run_to(12);
	CHECK(given_up.oracle.is_over(1));
	CHECK(!given_up.oracle.is_over(2));
}

// First every storage with shard 4's weights is gone. Then the nodes do not all reach each other, until the cut heals.
TEST(oracle_expects_nothing_while_no_request_can_be_computed)
{
	WatchedRun shard_lost(with({ "kill:3-5,12-14,21@10" }));
	shard_lost.run_to(300);
	CHECK(shard_lost.oracle.stalled_requests.empty());
	CHECK(!shard_lost.is_done());
	SimulateOptions options = with({ "hang:4,13@10", "cut:0|1@11-300" });
	WatchedRun cut(options);
	cut.run_to(299);
	CHECK(cut.oracle.stalled_requests.empty());
	cut.run_to(450);
	CHECK_EQ(cut.oracle.stalled_requests.size(), 1);
}

// One step of many, and a whole log.
TEST(oracle_reports_log_values_that_a_storage_lost)
{
	WatchedRun watched(with({ "forget:13@41" }));
	watched.run_to(40);
	CHECK(watched.oracle.false_records.empty());
	CHECK(watched.sim->nodes[4].device.node->lane().record().log_progress.partial_sums_through > 20);
	FakeStorage &storage = watched.sim->nodes[4].storage;
	std::erase_if(storage.logs.at(LogId{ RequestId{ 22, 1 }, 1 }),
		[](const auto &value) { return value.first.step == 5; });
	storage.lost_log_version++;
	watched.run_to(40.1);
	CHECK(!watched.oracle.false_records.empty() &&
			std::all_of(watched.oracle.false_records.begin(), watched.oracle.false_records.end(),
				[](const std::string &line) {
		return line.find("node 4 (shard 4, request 1) says it has") != std::string::npos &&
			(line.find(",5) ") != std::string::npos || line.find(",5), ") != std::string::npos ||
				line.find("(5), ") != std::string::npos);
	}),
		std::format("{} said", watched.oracle.false_records.size()));
	watched.run_to(41.1);
	CHECK(has_text(watched.oracle.false_records, "node 13 (shard 4, request 1) says it has"));
}

// First, when the node has only restarted: the request itself and its last token. Then, with its shard loaded: a sum in
// its stage's log, its own partial sum of the handoff there, and the output of the stage before.
TEST(oracle_reports_each_claimed_value_that_a_node_does_not_hold)
{
	WatchedRun watched(with({ "restart:4@20-21" }));
	watched.run_to(21);
	const FakeStorage &storage = watched.sim->nodes[4].storage;
	const Lane &lane = watched.sim->nodes[4].device.node->lane();
	const auto check_reported = [&](const LogId &log, const ValueName &name, const LogProgress &already_checked) {
		NodeState before = watched.sim->nodes[4].device.node->state();
		before.lane_record.first_missing_token_step = 0;  // as if its record had been another
		before.lane_record.log_progress = already_checked;
		const std::vector<std::string> false_records = false_records_without(watched, 4, log, name, before);
		CHECK(false_records.size() == 1 &&
				has_text(false_records, "node 4 (shard 4, request 1) says it has " + name.str()),
			std::format("{}: {} said{}", name.str(), false_records.size(),
				false_records.empty() ? "" : ": " + false_records[0]));
	};
	watched.sim->run_until(Time::from_s(30), [&] { return lane.record().has_request; });
	CHECK(!lane.is_in_memory(request_name(request_1)));
	CHECK(lane.record().first_missing_token_step > 10);
	check_reported(header_log_id(request_1), request_name(request_1), {});
	check_reported(header_log_id(request_1), token_name(request_1, lane.record().first_missing_token_step - 1), {});
	watched.sim->run_until(Time::from_s(30), [&] { return lane.record().log_progress.shared_through > 10; });
	const LogId stage_log{ request_1, 1 };
	check_reported(stage_log, value_in(storage, stage_log, ValueKind::sum, 5), {});
	check_reported(stage_log, value_in(storage, stage_log, ValueKind::partial_sum, 5), {});
	check_reported(stage_log, stage_output_name(request_1, 0, lane.record().log_progress.shared_through),
		lane.record().log_progress);
}

// Its own partial sum of the handoff, which it produces again when it replays a step that its log has.
TEST(oracle_reports_a_claimed_value_of_the_current_step_that_a_node_does_not_hold)
{
	WatchedRun watched(with({ "restart:4@20-21" }));
	watched.run_to(21);
	SimulatedNode &node = watched.sim->nodes[4];
	const LogId stage_log{ request_1, 1 };
	const auto record = [&]() -> const LaneRecord & { return node.device.node->lane().record(); };
	watched.sim->run_until(Time::from_s(60), [&] {
		return record().computing_step > 5 &&
			record().computing_step <= record().log_progress.partial_sums_through;
	});
	const ValueName part = value_in(node.storage, stage_log, ValueKind::partial_sum, record().computing_step);
	CHECK(!node.device.node->lane().is_in_memory(part));
	NodeState before = node.device.node->state();
	before.lane_record.computing_step = no_step;
	const std::vector<std::string> false_records = false_records_without(watched, 4, stage_log, part, before);
	CHECK(false_records.size() == 1 && has_text(false_records, "says it has " + part.str()),
		std::format("{} said", false_records.size()));
}

// The test puts the next step's input into the node's memory without telling the node.
TEST(oracle_reports_an_idle_node)
{
	WatchedRun watched(with({}));
	watched.run_to(20);
	SimulatedNode &node = watched.sim->nodes[4];
	const Lane &lane = node.device.node->lane();
	const auto input = [&] { return stage_output_name(request_1, 0, lane.record().kv_cache_step + 1); };
	watched.sim->run_until(Time::from_s(30), [&] {
		return lane.record().computing_step == no_step && !lane.is_in_memory(input()) &&
			node.device.is_core_free();
	});
	watched.oracle.on_second();
	CHECK_EQ(watched.oracle.idle_count, 0);
	lane_of(node).run()->put_value(input(), std::vector<char>(4));
	watched.oracle.on_second();
	watched.oracle.on_second();
	CHECK_EQ(watched.oracle.idle_count, 2);
	CHECK(watched.oracle.first_idle.find(std::format(
		      "node 4 (shard 4): request 1 step {}", lane.record().kv_cache_step + 1)) != std::string::npos,
		watched.oracle.first_idle);
}

TEST(oracle_reports_a_second_kv_cache_and_a_step_of_an_ended_request)
{
	WatchedRun watched(with({}));
	watched.run_to(20);
	SimulatedNode &node = watched.sim->nodes[4];
	watched.sim->run_until(
		Time::from_s(30), [&] { return node.device.node->lane().record().computing_step != no_step; });
	NodeState before = node.device.node->state();
	before.lane_record.computing_step = no_step;  // as if this input began the step
	watched.oracle.on_input_handled(4, before);
	CHECK(watched.oracle.violated_rules.empty());
	node.storage.marks.put(RequestMark{ .request = { 22, 2 } });
	watched.oracle.on_input_handled(4, before);
	CHECK_EQ(watched.oracle.violated_rules.size(), 1);
	CHECK(has_text(watched.oracle.violated_rules, "of request 1, and its storage says that it ended"));
	watched.oracle.on_input_handled(4, node.device.node->state());
	CHECK_EQ(watched.oracle.violated_rules.size(), 1);
	node.compute.kv_caches[1000] = node.compute.kv_caches.begin()->second;
	watched.oracle.on_input_handled(4, node.device.node->state());
	CHECK_EQ(watched.oracle.violated_rules.size(), 2);
	CHECK(has_text(watched.oracle.violated_rules, "node 4: 2 KV caches on its compute side"));
}

TEST(oracle_reports_a_kv_cache_rollback_unless_its_node_moved)
{
	WatchedRun watched(with({}));
	watched.run_to(20);
	NodeState before = watched.sim->nodes[4].device.node->state();
	watched.oracle.on_input_handled(4, before);
	CHECK_EQ(watched.oracle.kv_cache_rollback_count, 0);
	before.lane_record.kv_cache_step += 2;
	before.shard = 3;
	watched.oracle.on_input_handled(4, before);
	CHECK_EQ(watched.oracle.kv_cache_rollback_count, 1);
	CHECK(watched.oracle.unexcused_rollbacks.empty());
	before.shard = 4;
	watched.oracle.on_input_handled(4, before);
	CHECK_EQ(watched.oracle.kv_cache_rollback_count, 2);
	CHECK(has_text(watched.oracle.verify().problems, "neither failed nor moved"));
	watched.sim->nodes[4].device.incarnation++;  // a new process, so its KV cache is another one
	watched.oracle.on_input_handled(4, before);
	CHECK_EQ(watched.oracle.kv_cache_rollback_count, 2);
	watched.oracle.on_input_handled(4, before);
	CHECK_EQ(watched.oracle.kv_cache_rollback_count, 3);
}

TEST(oracle_reports_a_shard_left_without_a_node)
{
	WatchedRun watched(with({}));
	watched.run_to(20);
	NodeState before = watched.sim->nodes[4].device.node->state();
	before.shard = 3;  // nodes 3, 12 and 21 are on it
	watched.oracle.on_input_handled(4, before);
	CHECK(watched.oracle.emptied_shards.empty());
	for (int node : { 3, 12, 21 })
		watched.sim->power_off(node);
	watched.oracle.on_input_handled(4, before);
	CHECK_EQ(watched.oracle.emptied_shards.size(), 1);
	CHECK(has_text(watched.oracle.verify().problems, "node 4 left shard 3"));
}

// Two shards are lost. Node 21 leaves shard 3 on node 12's word, as node 3 is stopped when they ask, and then node 12
// leaves it on node 3's. If node 3 fails too, shard 3 has no node, because of a failure. Suppose node 21 had left shard
// 8 on the word of node 12, which never was there, and nodes 8 and 17 had failed. No failure excuses that: it left on
// neither one's word.
TEST(oracle_excuses_a_vacant_shard_only_by_a_failure_behind_the_move)
{
	WatchedRun watched(with({ "kill:4,5,13,14@10", "stop:3@13-16" }));
	watched.run_to(30);
	const auto node = [&](int id) -> const Node & { return *watched.sim->nodes[id].device.node; };
	CHECK(node(21).current_shard() == 5 && node(21).move_confirmed_by() == 12,
		std::format("21 on {} by {}", node(21).current_shard(), node(21).move_confirmed_by()));
	CHECK(node(12).current_shard() == 4 && node(12).move_confirmed_by() == 3,
		std::format("12 on {} by {}", node(12).current_shard(), node(12).move_confirmed_by()));
	CHECK(watched.oracle.emptied_shards.empty());
	NodeState before = node(21).state();
	before.shard = 3;
	watched.sim->power_off(3);
	watched.oracle.on_input_handled(21, before);
	CHECK(watched.oracle.emptied_shards.empty());
	before.shard = 8;
	watched.sim->power_off(8);
	watched.sim->power_off(17);
	watched.oracle.on_input_handled(21, before);
	CHECK_EQ(watched.oracle.emptied_shards.size(), 1);
	CHECK(has_text(watched.oracle.verify().problems, "node 21 left shard 8 on node 12's word"));
}

TEST(oracle_reports_a_wrong_token)
{
	WatchedRun watched(with({}));
	watched.run_to(20);
	CHECK(watched.sim->process_of_request(1)->tokens().tokens.size() > 5);
	CHECK(!has_text(watched.oracle.verify().problems, "the reference's"));
	watched.sim->env.references.at(1).tokens[3]++;
	const std::vector<Problem> problems = watched.oracle.verify().problems;
	CHECK(has_text(problems, "the requester's token 3 is"));
	CHECK(has_text(problems, "node 4's token of step 5 is"));
}

TEST(oracle_reports_a_log_kept_after_its_request_ended)
{
	WatchedRun watched(with({}));
	const LogId log{ RequestId{ 22, 1 }, 1 };
	watched.run_to(20);
	const auto log_values = watched.sim->nodes[4].storage.logs.at(log);
	watched.run_to(100);
	CHECK(watched.is_done());
	CHECK(watched.oracle.find_unreleased_state().empty());
	watched.sim->nodes[4].storage.logs[log] = log_values;
	const std::vector<std::string> unreleased = watched.oracle.find_unreleased_state();
	CHECK_EQ(unreleased.size(), 1);
	CHECK(has_text(unreleased, "node 4's storage still holds something of request 1"));
}

TEST(oracle_reports_everything_kept_after_a_request_ended)
{
	WatchedRun watched(with({}));
	watched.run_to(100, true);
	CHECK(watched.is_done());
	CHECK(has_text(watched.oracle.find_unreleased_state(), "node 0 does not know that request 1 ended"));
	watched.run_to(110);
	CHECK(watched.oracle.find_unreleased_state().empty());
	SimulatedNode &node = watched.sim->nodes[4];
	node.compute.kv_caches[1000] = { .position_count = 1, .request = request_1 };
	CHECK_EQ(watched.oracle.find_unreleased_state().size(), 1);
	CHECK(has_text(
		watched.oracle.find_unreleased_state(), "node 4's compute side still holds request 1's KV cache"));
	node.compute.kv_caches.erase(1000);
	node.storage.unwritten_logs[LogId{ request_1, 1 }];
	CHECK_EQ(watched.oracle.find_unreleased_state().size(), 1);
	CHECK(has_text(watched.oracle.find_unreleased_state(), "node 4's storage still holds something of request 1"));
}

// A node that was told only the number of a request, and nothing of the request itself, keeps nothing of it. No rule
// brings it the news that the request ended, and none has to: the latest number says so only to a node that has
// something to drop.
TEST(oracle_asks_only_a_node_that_has_the_request_to_know_that_it_ended)
{
	WatchedRun watched(with({}));
	watched.run_to(110);
	CHECK(watched.is_done());
	CHECK(watched.oracle.find_unreleased_state().empty());
	SimulatedNode &node = watched.sim->nodes[4];
	node.storage.marks.put(RequestMark{ .request = request_1 });
	CHECK(watched.oracle.find_unreleased_state().empty());
	node.storage.marks.put(RequestMark{ .request = request_1, .n_gen = 1 });
	CHECK_EQ(watched.oracle.find_unreleased_state().size(), 1);
	CHECK(has_text(watched.oracle.find_unreleased_state(), "node 4 does not know that request 1 ended"));
}

TEST(oracle_verdict_includes_everything_reported)
{
	WatchedRun watched(with({}));
	CHECK(has_text(watched.oracle.verify().problems, "request 1: no requester started"));
	watched.run_to(100);
	CHECK(watched.oracle.verify().problems.empty());
	CHECK_EQ(watched.oracle.verify().wrong_count, 0);
	watched.sim->env.record.failed_checks.push_back("a step's KV cache is another");
	watched.oracle.violated_rules.push_back("a node has two KV caches");
	watched.oracle.false_records.push_back("a node says it has what it has not");
	watched.oracle.stalled_requests.push_back("a request stands still");
	watched.oracle.idle_count = 3;
	watched.oracle.first_idle = "node 4";
	watched.sim->env.references.at(1).tokens[3]++;
	const Oracle::Verdict verdict = watched.oracle.verify();
	for (const char *text : { "a step's KV cache is another", "a node has two KV caches",
		     "a node says it has what it has not", "a request stands still",
		     "a node idle with its next step's inputs, 3 times seen; the first node 4",
		     "the requester's token 3 is" })
		CHECK(has_text(verdict.problems, text), text);
	CHECK_EQ(verdict.wrong_count, 2);
}

}  // namespace simulator
