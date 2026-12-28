// A run: the cluster is built, an oracle is attached, and it runs until every request is over or its time is up. What
// is reported of it is taken then. After that it runs on for a while, to check that the nodes let go of what they kept
// (Oracle::find_unreleased_state). The verdict is given last, when every check is done. With --events, the first event
// says what the run is and the last gives the result.
#include <algorithm>
#include <cstdio>
#include <format>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "protocol/node/node.h"
#include "simulator/oracle/oracle.h"
#include "simulator/run/account.h"
#include "simulator/run/build.h"
#include "simulator/run/liveness_ages.h"
#include "simulator/run/protocol_cost.h"
#include "simulator/run/roster_convergence.h"
#include "simulator/run/run.h"

using namespace protocol;

namespace simulator {

// ---- before it runs

// If the plan does not fit, build gives the reason.
static void print_plan(const SimulateOptions &options)
{
	const planning::Budget plan = plan_of(options, layout_of(options), run_settings(options));
	if (!plan.fits())
		return;
	for (const planning::KindBudget &kind : plan.kinds)
		std::println(
			"plan: {}fits a node of {:.2f} MiB, its heaviest stage {} at {:.2f} MiB (planning/budget.h)",
			kind.who(), kind.memory / 1048576.0, plan.heaviest().stage_index,
			plan.heaviest().peak() / 1048576.0);
}

using EventsFile = std::unique_ptr<std::FILE, int (*)(std::FILE *)>;

static EventsFile open_events(const std::string &path)
{
	EventsFile file(path.empty() ? nullptr : std::fopen(path.c_str(), "w"), std::fclose);
	if (!path.empty() && !file)
		throw std::runtime_error(std::format("--events {}: cannot be written", path));
	return file;
}

// The run's first event: what the run is. The command leaves out where the output goes.
static void write_run_event(SimulatedCluster &cluster, const SimulateOptions &options, uint64_t seed)
{
	if (!cluster.env.record.has_reader())
		return;
	std::string command;
	for (size_t index = 0; index < options.args.size(); index++) {
		const std::string &argument = options.args[index];
		if (argument == "--events" || argument == "--pace")
			index++;  // and its file
		else
			command += (command.empty() ? "" : " ") + argument;
	}
	const Layout &layout = cluster.env.layout;
	cluster.env.record.write_event("run",
		device::Line("run")
			.put("version", device::events_version)
			.put("source", "simulator")
			.put("stages", layout.G)
			.put("shards_per_stage", layout.P)
			.put("nodes", layout.N)
			.put("shards_per_node", layout.shards_per_node)
			.put("requests", options.requests)
			.put("tokens", options.n_gen)
			.put("prompt", options.prompt)
			.put("chunk", cluster.env.settings.chunk_len)
			.put("seed", seed)
			.put("command", command));
}

// Checks the settings against the run's conditions (planning/numbers.h), whether the run prints or not. If one that was
// not given by hand breaks a rule there, this throws and nothing runs, as a real node refuses such a plan. One given by
// hand is used all the same, so that a run can show what it does, and is returned.
static std::vector<UnsuitableSetting> unsuitable_settings_or_throw(
	const SimulatedCluster &cluster, const SimulateOptions &options, bool prints)
{
	const Settings &settings = cluster.env.settings;
	const planning::Chosen chosen{ .timeout_s = settings.failure_timeout_ms / 1e3,
		.refresh_interval_s = settings.refresh_interval_ms / 1e3,
		.gossip_interval_s = settings.gossip_interval_ms / 1e3 };
	const planning::Numbers numbers =
		planning::numbers(conditions_of(options, cluster.env.layout, settings), chosen);
	if (prints && options.account)
		numbers.print(stdout, chosen);
	std::vector<UnsuitableSetting> unsuitable;
	for (const planning::Numbers::Out &failed : numbers.fails) {
		if (!options.given.contains("set " + failed.setting))
			throw std::invalid_argument(std::format(
				"the settings do not suit the run's conditions: {} (--set {}=... to run so all the same)",
				failed.why, failed.setting));
		unsuitable.push_back({ .setting = failed.setting, .reason = failed.why });
		if (prints)
			print_unsuitable_setting(unsuitable.back());
	}
	return unsuitable;
}

// Tells the pace what goes on each uplink ahead of weights or beside them: every datagram but the pieces of weights and
// tables.
static void report_bytes_ahead_of_weights(SimulatedCluster &cluster, RecoveryPace &pace)
{
	cluster.network.on_send = [&pace, group = cluster.env.model.group_id,
					  then = std::move(cluster.network.on_send)](
					  int from, int to, const std::vector<char> &datagram) {
		const std::optional<ValueKind> piece = find_piece_kind(datagram, group);
		const bool is_weights = piece == ValueKind::weights || piece == ValueKind::tables;
		if (!is_weights)
			pace.on_sent_ahead_of_weights(from, datagram.size() + device::ip_udp_header_bytes);
		if (then)
			then(from, to, datagram);
	};
}

// ---- as it runs

namespace {

// What is sampled as the run goes and printed at its end.
struct Samples {
	RosterConvergence roster_convergence;
	LivenessAges liveness_ages;
};

}  // namespace

// Runs until every request is over, looking at every tick, or until the time limit. Returns whether they are all over.
static bool run_to_its_end(
	SimulatedCluster &cluster, const SimulateOptions &options, const Oracle &oracle, Samples &samples)
{
	const auto limit = [&] {
		return options.time_limit_s > 0 ? s_to_ns(options.time_limit_s) : latest_end_ns(options, cluster);
	};
	const auto are_all_over = [&] {
		return std::all_of(
			cluster.env.references.begin(), cluster.env.references.end(), [&](const auto &entry) {
			const auto &[request, reference] = entry;
			return oracle.is_over(request);
		});
	};
	const uint64_t tick = ms_to_ns(cluster.env.settings.tick_ms);
	uint64_t next = 0;
	const auto take_samples = [&] {
		if (options.roster_convergence)
			samples.roster_convergence.sample(cluster);
		if (options.liveness_ages)
			samples.liveness_ages.sample(cluster);
	};
	// Looks at most once a tick, and takes the samples then.
	const auto is_to_stop = [&] {
		if (cluster.env.queue.now < next)
			return false;
		next = cluster.env.queue.now + tick;
		take_samples();
		return are_all_over();
	};
	// The limit moves later when a fault aimed at a moment falls due, so it is read again.
	do
		cluster.run_until(limit(), is_to_stop);
	while (!are_all_over() && cluster.env.queue.now < limit());
	return are_all_over();
}

// At the run's end: how far the KV cache and the log of each node with a request are.
static void print_where_nodes_stand(const SimulatedCluster &cluster)
{
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const Node *process = simulated_node.device.node.get();
		if (simulated_node.device.power != Power::up || !process || !process->lane().request())
			continue;
		const LaneRecord &lane_record = process->lane().record();
		std::println(
			"  node {}: shard {}, KV cache after step {}, log put through step {}, its parts through {}",
			simulated_node.device.id, process->node_record().shard, lane_record.kv_cache_step,
			lane_record.log_progress.shared_through, lane_record.log_progress.partial_sums_through);
	}
}

// ---- judged

// What a node's memory budget counts on must hold in every run: the most steps whose values wait for its storage, and
// the most names asked for at once (Fetcher::max_asked_names).
static std::vector<std::string> budget_problems(const SimulatedCluster &cluster)
{
	const Settings &settings = cluster.env.settings;
	std::vector<std::string> problems;
	const int max_steps = max_steps_in_memory(make_group_config(settings, {}).link);
	if (cluster.max_unwritten_steps > max_steps)
		problems.push_back(std::format(
			"a node held the values of {} steps its storage had not written, more than the {} its budget counts",
			cluster.max_unwritten_steps, max_steps));
	const uint64_t max_names = Fetcher::max_asked_names(
		cluster.env.layout, make_group_config(settings, cluster.env.model.shape), settings.chunk_len);
	if (cluster.max_asked_names > max_names)
		problems.push_back(std::format("a node asked for {} names at once, more than the {} its budget counts",
			cluster.max_asked_names, max_names));
	return problems;
}

// An optimization that is off must leave nothing in what the nodes say. With kept asks and parity both off, there must
// be no such words at all. (Only the total shows the word that a piece is lost: it belongs to both.)
static std::vector<std::string> disabled_mechanism_problems(const SimulatedCluster &cluster)
{
	const Settings &settings = cluster.env.settings;
	const Node::Counts counts = cluster.counts();
	std::vector<std::string> problems;
	if (counts.kept_ask_words > 0 && !settings.kept_asks)
		problems.push_back(std::format(
			"the nodes sent {} words of kept asks, and kept asks are off", counts.kept_ask_words));
	if (counts.parity_words > 0 && !settings.parity)
		problems.push_back(std::format("the nodes sent {} parities, and parity is off", counts.parity_words));
	if (counts.optimization_words > 0 && !settings.kept_asks && !settings.parity)
		problems.push_back(std::format("the nodes sent {} words of the optimizations, and all of them are off",
			counts.optimization_words));
	return problems;
}

static void judge(RunResult &result, const SimulatedCluster &cluster, const Oracle &oracle)
{
	Oracle::Verdict verdict = oracle.verify();
	result.wrong_count = verdict.wrong_count;
	result.problems = std::move(verdict.problems);
	std::ranges::move(budget_problems(cluster), std::back_inserter(result.problems));
	std::ranges::move(disabled_mechanism_problems(cluster), std::back_inserter(result.problems));
}

// Runs on until every node must have learned that the requests ended, and have dropped them. That is two failure
// timeouts and four refresh intervals after the run's end, and somewhat more after the last fault, so that a node that
// was cut off or stopped is reached again. Returns what is still kept. What the nodes do meanwhile is not reported.
static std::vector<std::string> run_on_and_find_unreleased(SimulatedCluster &cluster, const Oracle &oracle)
{
	cluster.env.record.verbose = false;
	cluster.env.record.events_file = nullptr;
	const uint64_t timeout = ms_to_ns(cluster.env.settings.failure_timeout_ms);
	const uint64_t refresh_interval = ms_to_ns(cluster.env.settings.refresh_interval_ms);
	constexpr int grace_timeouts = 2;
	constexpr int grace_refreshes = 4;
	const uint64_t grace = grace_timeouts * timeout + grace_refreshes * refresh_interval;
	const uint64_t end = cluster.env.queue.now;
	const auto until = [&] {
		return std::max(end + grace, cluster.last_fault_at + 2 * (timeout + refresh_interval) + grace);
	};
	while (cluster.env.queue.now < until())
		cluster.run_until(until());
	return oracle.find_unreleased_state();
}

// ---- the result

static void fill_counts(RunResult &result, const SimulatedCluster &cluster, const Oracle &oracle)
{
	const Node::Counts counts = cluster.counts();
	result.hash = cluster.env.record.hash;
	result.delivered_count = cluster.delivered_count;
	result.delivered_bytes = (double)cluster.delivered_bytes;
	result.move_count = counts.moves;
	result.put_off_count = cluster.moments.count_of(Decision::put_off);
	result.replayed_step_count = oracle.replayed_step_count;
	result.kv_cache_rollback_count = oracle.kv_cache_rollback_count;
	result.remote_row_count = node_totals(cluster).remote_row_count;
	result.self_emptied_storage_count = cluster.self_emptied_storage_count;
	result.storage_blocked_count = counts.steps_blocked_by_storage;
	result.max_unwritten_steps = cluster.max_unwritten_steps;
}

// When the tokens were made; and for each request, when its requester had each token, from when it asked.
static void fill_times(RunResult &result, const SimulatedCluster &cluster, const Oracle &oracle)
{
	result.end_s = cluster.env.queue.now / 1e9;
	for (const auto &[request, at] : oracle.last_token_made_at)
		result.last_request_made_at_s = std::max(result.last_request_made_at_s, at / 1e9);
	const uint32_t first_request = cluster.env.references.begin()->first;
	if (const auto first = oracle.last_token_made_at.find(first_request); first != oracle.last_token_made_at.end())
		result.first_request_made_at_s = first->second / 1e9;
	for (const auto &[request, reference] : cluster.env.references) {
		const Requester *requester = cluster.process_of_request(request);
		if (!requester || !requester->has_started())
			continue;
		result.tokens[request] = requester->tokens().tokens;
		const std::vector<uint64_t> &came_at = requester->tokens().arrived_at;
		if (came_at.empty())
			continue;
		result.max_first_token_s =
			std::max(result.max_first_token_s, (came_at.front() - requester->started_at()) / 1e9);
		result.max_last_token_s =
			std::max(result.max_last_token_s, (came_at.back() - requester->started_at()) / 1e9);
		for (size_t token = 1; token < came_at.size(); token++)
			result.max_pause_s = std::max(result.max_pause_s, (came_at[token] - came_at[token - 1]) / 1e9);
	}
}

// Each node gives its count of computed steps, as a real node does when it ends.
static void write_last_counts(SimulatedCluster &cluster)
{
	RunRecord &record = cluster.env.record;
	if (!record.has_reader())
		return;
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const std::string who = simulated_node.device.name();
		record.write_event(
			who, device::Line("counts steps").put("steps", simulated_node.compute.counts.step_count));
		if (cluster.env.counters)
			record.write_event(who, max_input_work_line(simulated_node.device));
	}
}

namespace {

// What is said of the run in the end, taken when its requests are over and before it runs on.
struct RunEnd {
	uint64_t at = 0;
	ResultLine line;
	uint64_t kv_cache_rollback_count = 0;
	size_t unexcused_rollback_count = 0;
};

}  // namespace

// The run's last event, at the time when its requests were over. It has the result line, each value as the text printed
// there, and how often a KV cache went back: experiments/playback/timeline.py counts the same from the events.
static void write_end_event(RunRecord &record, const RunEnd &run_end)
{
	device::Line event("end");
	for (const auto &[name, value] : run_end.line)
		event.put(name, value);
	event.put("taken_back", run_end.kv_cache_rollback_count);
	event.put("taken_back_for_others", run_end.unexcused_rollback_count);
	record.write_event_at(run_end.at, "run", event);
}

// ---- a run

static RunResult run_and_judge(const SimulateOptions &options, uint64_t seed, bool prints)
{
	if (prints && options.model_data)
		print_plan(options);
	// It must outlive the cluster, which writes to it.
	EventsFile events(nullptr, std::fclose);
	const auto write_events_from_now = [&](RunRecord &record) {
		record.events_file = events.get();
		record.verbose = options.verbose;
	};
	bool has_bad_fault = false;
	const std::unique_ptr<SimulatedCluster> built = build(options, seed, &has_bad_fault);
	SimulatedCluster &cluster = *built;
	RunResult result;
	if (has_bad_fault) {
		result.problems.push_back("bad fault spec");
		return result;
	}
	if (prints) {
		events = open_events(options.events);
		write_events_from_now(cluster.env.record);
		write_run_event(cluster, options, seed);
	}
	// Printed only with --verbose.
	if (options.moments) {
		const auto print = [&cluster](const auto &what) { cluster.env.record.write_note(what.str()); };
		cluster.moments.on_every_moment = print;
		cluster.on_fault = print;
	}
	Account account;
	if (prints && options.account)
		account.attach(cluster, options);
	result.unsuitable_settings = unsuitable_settings_or_throw(cluster, options, prints);
	const bool counts_cost = options.protocol_cost >= 0;
	if (counts_cost && device::thread_counters().on())
		cluster.env.counters = &device::thread_counters();
	Oracle oracle(cluster, recovery_bound_of(options, cluster.env.layout, cluster.env.settings),
		rates_of(options, cluster.env.layout, cluster.env.settings));
	cluster.watcher = &oracle;
	report_bytes_ahead_of_weights(cluster, oracle.pace);

	Samples samples;
	result.is_done = run_to_its_end(cluster, options, oracle, samples);
	if (prints && options.verbose)
		print_where_nodes_stand(cluster);
	oracle.pace.on_run_end();
	judge(result, cluster, oracle);
	if (!options.pace.empty())
		append_pace_lines(oracle.pace, cluster, options, seed);
	fill_counts(result, cluster, oracle);
	fill_times(result, cluster, oracle);
	RunEnd run_end{ .at = cluster.env.queue.now,
		.line = result_of(cluster, result, options.requests, seed),
		.kv_cache_rollback_count = oracle.kv_cache_rollback_count,
		.unexcused_rollback_count = oracle.unexcused_rollbacks.size() };

	if (prints)
		write_last_counts(cluster);
	if (prints && options.account)
		account.print(cluster);
	if (counts_cost) {
		if (prints)
			print_protocol_cost(cluster);
		const bool has_faults = !options.faults.empty();
		std::ranges::move(check_protocol_cost(cluster, options.protocol_cost, has_faults),
			std::back_inserter(result.problems));
	}
	if (prints && options.roster_convergence)
		samples.roster_convergence.print();
	if (prints && options.liveness_ages)
		samples.liveness_ages.print();
	if (result.is_done)
		std::ranges::move(run_on_and_find_unreleased(cluster, oracle), std::back_inserter(result.problems));

	result.is_ok = result.problems.empty();
	run_end.line.insert(run_end.line.begin(), { "ok", std::format("{:d}", result.is_ok) });
	if (prints) {
		write_events_from_now(cluster.env.record);
		write_end_event(cluster.env.record, run_end);
		report(oracle, result, run_end.line);
	}
	if (events)
		std::println(stderr, "events: {} in {}", cluster.env.record.written_event_count, options.events);
	// By now every fault that ends has ended.
	result.is_feasible = cluster.is_feasible(cluster.present_nodes());
	result.extra_node_count = (int)cluster.present_nodes().size() - cluster.env.layout.S;
	return result;
}

RunResult run(const SimulateOptions &options, uint64_t seed) { return run_and_judge(options, seed, false); }
RunResult run_and_print(const SimulateOptions &options, uint64_t seed) { return run_and_judge(options, seed, true); }

}  // namespace simulator
