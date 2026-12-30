// Tests of what a seed draws (simulator/scenarios/random.h).
#include <algorithm>
#include <cctype>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <set>
#include <string>
#include <vector>

#include "common/numbers.h"
#include "simulator/cluster/faults.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "simulator/scenarios/random.h"
#include "tests/simulator/harness.h"
#include "tests/simulator/times.h"

using namespace protocol;

namespace simulator {

TEST(random_options_of_a_seed_are_those_written_down)
{
	const SimulateOptions options = random_options({}, 7);
	CHECK_EQ(describe(options),
		"3x3 replication 2 extra-nodes 4 shards-per-node 3, n-gen 24 requests 2 of one requester, "
		"loss 0.001 jitter-ms 2 dup 0 late 0, cb-ms 0.269186 late-cb 0");
	CHECK_EQ(options.faults,
		(std::vector<std::string>{ "cut:~2@after-token#2+0.000-9.354", "kill:s8/feasible@after-token#8+0.269",
			"restart:holder/feasible@after-replay#1+0.002-0.512",
			"wipe:~1/feasible@after-token#42+0.317-19.376", "kill:s8/feasible@after-token#5+0.050",
			"restart:holders/feasible@after-replay#1+0.001-0.162" }));
}

TEST(random_faults_cover_the_run_and_every_decision)
{
	std::map<std::string, int> aimed, kinds;
	// Of the faults anywhere: the share of the run's tokens they fall after (above 1: after its end).
	std::vector<double> shares;
	int with_two_requests = 0, with_a_waiting_request = 0;
	for (int seed = 1; seed <= 400; seed++) {
		const SimulateOptions options = random_options({}, seed);
		CHECK_EQ(options.faults, random_options({}, seed).faults);
		CHECK(!options.faults.empty());
		with_two_requests += options.requests == 2;
		with_a_waiting_request += options.requests == 2 && options.gap_after_start_s >= 0;
		const std::unique_ptr<SimulatedCluster> sim = build(options, options.seed);
		for (const std::string &fault : options.faults) {
			CHECK(schedule_fault(sim.get(), fault), fault);
			kinds[fault.substr(0, fault.find(':'))]++;
			const std::string time = fault.substr(fault.find('@') + 1);
			const std::string moment = time.substr(0, time.find_first_of("#+"));
			if (moment == "after-token") {
				const int token = std::stoi(time.substr(moment.size() + 1));
				shares.push_back(common::ratio(token, options.requests * options.n_gen));
			} else
				aimed[moment]++;
		}
	}
	// Each quarter has the mean number, give or take half. (Causes of aimed faults count too, and fall before the
	// end.)
	int quarter[4] = {};
	for (double share : shares)
		quarter[std::min(3, static_cast<int>(share * 4))]++;
	const int mean = common::narrow<int>(shares.size()) / 4;
	for (int index = 0; index < 4; index++)
		CHECK(std::abs(quarter[index] - mean) < mean / 2,
			std::format("{} of {} in quarter {}", quarter[index], shares.size(), index));
	// Every moment occurs except a token's, which is the run's clock.
	CHECK_EQ(aimed.size(), 7);
	for (const auto &[moment, count] : aimed)
		CHECK(count >= 10, std::format("{}: {} times", moment, count));
	for (const char *kind : { "kill", "restart", "wipe", "stop", "freeze", "cut", "oneway", "killrand" })
		CHECK(kinds[kind] >= 10, std::format("{}: {} times", kind, kinds[kind]));
	CHECK(with_two_requests > 160 && with_two_requests < 290 && with_a_waiting_request > 40,
		std::format("two requests {}, one waiting for the other's lane {}", with_two_requests,
			with_a_waiting_request));
}

// A fault aimed at a moment of a requester always falls. One aimed at a node's falls if a node comes to decide so in
// that run. Whom it names is there when it falls, except that a shard may have lost its nodes, or its last node may
// have no other beside it.
TEST(random_faults_strike_somebody)
{
	int faults = 0, not_fallen = 0, naming_nobody = 0;
	for (int seed = 1; seed <= 60; seed++) {
		SimulateOptions base;
		base.n_gen = 12;
		base.given = { "n-gen" };
		const SimulateOptions options = random_options(base, seed);
		const std::unique_ptr<SimulatedCluster> sim = build(options, options.seed);
		std::multiset<std::string> waiting(options.faults.begin(), options.faults.end());
		sim->on_fault = [&](const FallenFault &fault) {
			waiting.erase(waiting.find(fault.spec));
			if (!fault.named.empty())
				return;
			const std::string whom = fault.spec.substr(fault.spec.find(':') + 1);
			const bool is_of_a_shard = whom[0] == 's' && std::isdigit(static_cast<unsigned char>(whom[1]));
			const bool are_others = whom.starts_with("mate") || whom.starts_with("holder");
			CHECK(is_of_a_shard || are_others, std::format("seed {}: {}", seed, fault.str()));
			naming_nobody++;
		};
		const auto are_all_over = [&] {
			for (int index = 0; index < sim->requests.size(); index++) {
				const uint32_t request = SimulatedCluster::number_of_request_at(index);
				if (!sim->process_of_request(request)->has_all_tokens() && !sim->is_given_up(request))
					return false;
			}
			return true;
		};
		sim->run_until(at_s(1000), are_all_over);
		CHECK(are_all_over(), std::format("seed {}", seed));
		while (sim->env.queue.now < sim->last_fault_at)
			sim->run_until(sim->last_fault_at);
		for (const std::string &fault : waiting) {
			const std::string moment = fault.substr(fault.find('@') + 1);
			CHECK(Moment::parse_moment_name(moment.substr(0, moment.find_first_of("#+")))->is_of_a_node(),
				std::format("seed {}: {} never fell", seed, fault));
		}
		faults += common::narrow<int>(options.faults.size());
		not_fallen += common::narrow<int>(waiting.size());
	}
	std::println("of {} faults {} never fell and {} named nobody", faults, not_fallen, naming_nobody);
	CHECK(not_fallen < faults / 10, std::format("{} of {} never fell", not_fallen, faults));
	CHECK(naming_nobody < faults / 50, std::format("{} of {} named nobody", naming_nobody, faults));
}

// Some faults need a second request that waits and has a requester of its own.
TEST(random_faults_need_no_request_that_the_options_rule_out)
{
	const auto count_cuts_in_halves = [](const SimulateOptions &options) {
		return std::ranges::count_if(options.faults,
			[](const std::string &fault) { return fault.starts_with("cut:~11,r1@before-begin+0.001-"); });
	};
	int with_a_second_requester = 0;
	for (int seed = 1; seed <= 60; seed++) {
		for (const std::vector<std::string> &args : { std::vector<std::string>{ "--requests", "1" },
			     { "--one-requester" }, { "--requests", "3" } }) {
			const SimulateOptions options = random_options(with_arguments({}, args), seed);
			CHECK_EQ(count_cuts_in_halves(options), 0, args[0]);
			(void)build(options, options.seed);  // throws if a fault is not valid, and says which
		}
		with_a_second_requester += count_cuts_in_halves(random_options({}, seed)) > 0;
		const SimulateOptions waiting =
			random_options(with_arguments({}, { "--requests", "2", "--every", "5" }), seed);
		with_a_second_requester += count_cuts_in_halves(waiting) > 0;
	}
	CHECK(with_a_second_requester > 6, std::format("{} runs", with_a_second_requester));
}

TEST(random_runs_lose_as_much_as_the_options_say)
{
	const auto loss = [](bool is_hard, bool has_chunks, int seed) {
		SimulateOptions base;
		base.has_harsh_conditions = is_hard;
		base.has_long_chunks = has_chunks;
		return random_options(base, seed).network.loss;
	};
	const double link_loss = device::NetworkSpec().loss;  // what a run loses when no more is drawn for it
	int losing = 0;
	for (int seed = 1; seed <= 40; seed++) {
		CHECK_EQ(loss(true, false, seed), 0.05);
		CHECK_EQ(loss(true, true, seed), 0.05);
		CHECK_EQ(loss(false, false, seed), link_loss);
		const double in_chunks = loss(false, true, seed);
		CHECK(in_chunks == link_loss || (in_chunks >= 0.005 && in_chunks <= 0.03),
			std::format("{}", in_chunks));
		losing += in_chunks > link_loss;
	}
	CHECK(losing > 10 && losing < 30, std::format("{} of 40", losing));
}

TEST(random_faults_leave_enough_nodes_for_a_request)
{
	int fewest = 0;
	for (int seed = 1; seed <= 12; seed++) {
		SimulateOptions base;
		base.G = 2;
		base.P = 1;
		base.replication = 5;
		base.extra_nodes = 1;
		base.shards_per_node = 1;
		base.n_gen = 12;
		base.given = { "stages", "shards-per-stage", "replication", "extra-nodes", "shards-per-node", "n-gen",
			"mem-mb" };
		SimulateOptions options = random_options(base, seed);
		options.faults.push_back("killrand:1/feasible@after-token#6+0.5");
		const RunResult result = run(options, options.seed);
		CHECK(result.is_feasible && result.extra_node_count >= 0,
			std::format("seed {}: {} nodes more than the fewest", seed, result.extra_node_count));
		fewest += result.extra_node_count == 0;
	}
	CHECK(fewest >= 6, std::format("as few as can do in {} of 12", fewest));
}

}  // namespace simulator
