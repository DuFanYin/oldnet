// A run goes on until every request is over or its time is up. What is reported of it is taken then. After that it runs
// on for a while, to check that the nodes let go of what they kept (Oracle::find_unreleased_state). So the verdict
// comes last.
//
// The events that a run says of itself, as "run" (those of what is done to its endpoints: cluster/simulated_cluster.h):
//   run         version, source, the layout, requests, tokens, prompt, chunk, seed, stops, command, options, faults
//                                            what it is: its first event (stops: its requests are not to end,
//                                            which a simulation's are never told)
//   expected    requester, ask, tokens       the tokens that the requester's ask-th request is to give
//   bound       detect_s, pull_s, max_pulls, load_s, token_s, chunk_s   how long a recovery may take (RecoveryBound)
//   part        name, took_s, due_s, node, shard, request   a part of a recovery, at the time it ended (MeasuredPart)
//   problem     kind, text                   what its judges found wrong (Problem), at the time of `end`
//   end         the result line's values, taken_back, taken_back_for_others, duplicated   its last event
//                                            (duplicated: the datagrams that the network gave twice)
#include <algorithm>
#include <cstdio>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/time.h"
#include "protocol/node/node.h"
#include "protocol/optimize/snapshots.h"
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
static void print_plan(const RunFacts &facts)
{
	const planning::Budget plan = plan_of(facts);
	if (!plan.fits())
		return;
	for (const planning::KindBudget &kind : plan.kinds)
		std::println(
			"plan: {}fits a node of {:.2f} MiB, its heaviest stage {} at {:.2f} MiB (planning/budget.h)",
			kind.who(), common::ratio(kind.memory, 1 << 20), plan.heaviest().stage_index,
			common::ratio(plan.heaviest().peak(), 1 << 20));
}

using EventsFile = std::unique_ptr<std::FILE, int (*)(std::FILE *)>;

// The file holds the events of every run of the program, each run's after its `run` event (simulator/main.cpp empties
// it first).
static EventsFile open_events(const std::string &path)
{
	EventsFile file(path.empty() ? nullptr : std::fopen(path.c_str(), "a"), std::fclose);
	if (!path.empty() && !file)
		throw std::runtime_error(std::format("--events {}: cannot be written", path));
	return file;
}

// What is known of the run before it begins: what it is, the tokens that each request is to give, and how long a
// recovery may take. The command leaves out where the output goes. options, faults: those of this run, which the
// command does not tell of a run among many.
static void write_first_events(
	SimulatedCluster &cluster, const SimulateOptions &options, uint64_t seed, const RecoveryBound &bound)
{
	if (!cluster.env.record.has_reader())
		return;
	std::string command;
	for (size_t index = 0; index < options.args.size(); index++) {
		const std::string &argument = options.args[index];
		if (argument == "--events")
			index++;  // and its file
		else
			command += (command.empty() ? "" : " ") + argument;
	}
	std::string faults;
	for (const std::string &fault : options.faults)
		faults += (faults.empty() ? "" : " ") + fault;
	const Layout &layout = cluster.env.layout;
	cluster.env.record.write_event("run",
		common::Line("run")
			.put("version", common::events_version)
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
			.put("stops", false)
			.put("command", command)
			.put("options", describe(options))
			.put("faults", faults));
	// A requester's requests are told apart by their order: none has its number before it is asked.
	std::map<int, int> asked_count;
	for (int index = 0; index < cluster.requests.size(); index++) {
		const SimulatedCluster::SimulatedRequester &requester =
			cluster.requesters[cluster.requests[index].requester_index];
		cluster.env.record.write_event("run",
			common::Line("expected")
				.put("requester", requester.endpoint)
				.put("ask", ++asked_count[requester.endpoint])
				.put("tokens",
					cluster.env.references.at(SimulatedCluster::number_of_request_at(index))
						.tokens.entries()));
	}
	cluster.env.record.write_event("run",
		common::Line("bound")
			.put("detect_s", bound.detect_s)
			.put("pull_s", bound.pull_and_write_s)
			.put("max_pulls", bound.max_pulls)
			.put("load_s", bound.load_s)
			.put("token_s", bound.token_s)
			.put("chunk_s", bound.chunk_s));
}

// If a setting that was not given by hand breaks a premise of the run's conditions (planning/numbers.h), this throws,
// as a real node refuses such a plan. One given by hand is used all the same, and is returned.
static std::vector<UnsuitableSetting> unsuitable_settings_or_throw(const RunFacts &facts, bool prints)
{
	const planning::Chosen chosen = planning::chosen_in(facts.settings);
	const planning::Numbers numbers = planning::numbers(facts.conditions, chosen);
	if (prints && facts.options.account)
		numbers.print(stdout, chosen);
	std::vector<UnsuitableSetting> unsuitable;
	for (const planning::Numbers::Out &failed : numbers.broken_premises) {
		if (!facts.options.given.contains("set " + failed.setting))
			throw std::invalid_argument(std::format(
				"the settings do not suit the run's conditions: {} (--set {}=... to run so all the same)",
				failed.why, failed.setting));
		unsuitable.push_back({ .setting = failed.setting, .reason = failed.why });
		if (prints)
			print_unsuitable_setting(unsuitable.back());
	}
	return unsuitable;
}

static void report_bytes_ahead_of_weights(SimulatedCluster &cluster, RecoveryPace &pace)
{
	cluster.network.on_send = [&pace, group_id = cluster.env.model.group_id,
					  then = std::move(cluster.network.on_send)](
					  int from, int to, const std::vector<char> &datagram) {
		const std::optional<ValueKind> piece = find_piece_kind(datagram, group_id);
		const bool is_weights = piece == ValueKind::weights || piece == ValueKind::tables;
		const size_t bytes = datagram.size() + device::ip_udp_header_bytes;
		if (!is_weights)
			pace.on_sent_ahead_of_weights(from, bytes);
		if (piece && !is_weights)
			pace.on_value_sent_to(to, bytes);
		if (then)
			then(from, to, datagram);
	};
}

// ---- as it runs

namespace {

struct Samples {
	RosterConvergence roster_convergence;
	LivenessAges liveness_ages;
};

}  // namespace

// It moves later when a fault aimed at a moment falls due (latest_end_at).
static Time time_limit(const SimulatedCluster &cluster, const RunFacts &facts)
{
	const SimulateOptions &options = facts.options;
	return options.time_limit_s > 0 ? Time::from_ns(common::s_to_ns(options.time_limit_s))
					: latest_end_at(facts, cluster);
}

static bool are_all_requests_over(const SimulatedCluster &cluster, const Oracle &oracle)
{
	return std::ranges::all_of(
		cluster.env.references, [&](const auto &entry) { return oracle.is_over(entry.first); });
}

// Until every request is over, or until the time limit. Returns whether they are all over.
static bool run_to_its_end(SimulatedCluster &cluster, const RunFacts &facts, const Oracle &oracle, Samples &samples)
{
	const SimulateOptions &options = facts.options;
	const Duration tick = Duration::from_ns(common::ms_to_ns(cluster.env.settings.tick_ms));
	const Duration counts_period = Duration::from_ns(common::s_to_ns(10));  // as a real node's process
	Time next_look_at, next_counts_at = cluster.env.queue.now + counts_period;
	// At most once a tick.
	const auto is_to_stop = [&] {
		if (cluster.env.queue.now < next_look_at)
			return false;
		next_look_at = cluster.env.queue.now + tick;
		if (cluster.env.queue.now >= next_counts_at) {
			next_counts_at = cluster.env.queue.now + counts_period;
			for (const SimulatedNode &simulated_node : cluster.nodes)
				if (simulated_node.device.power == Power::running)
					cluster.write_counts(simulated_node.device.id);
		}
		if (options.roster_convergence)
			samples.roster_convergence.sample(cluster);
		if (options.liveness_ages)
			samples.liveness_ages.sample(cluster);
		return are_all_requests_over(cluster, oracle);
	};
	do
		cluster.run_until(time_limit(cluster, facts), is_to_stop);
	while (!are_all_requests_over(cluster, oracle) && cluster.env.queue.now < time_limit(cluster, facts));
	return are_all_requests_over(cluster, oracle);
}

static void print_where_nodes_stand(const SimulatedCluster &cluster)
{
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const Node *process = simulated_node.device.node.get();
		if (simulated_node.device.power != Power::running || !process || !process->lane().request())
			continue;
		const LaneRecord &lane_record = process->lane().record();
		std::println(
			"  node {}: shard {}, KV cache after step {}, log put through step {}, its parts through {}",
			simulated_node.device.id, process->node_record().shard, lane_record.kv_cache_step,
			lane_record.log_progress.shared_through, lane_record.log_progress.partial_sums_through);
	}
}

// ---- judged

// What a node's memory budget counts on must hold in every run.
static void add_problems(RunResult &result, const char *kind, std::vector<std::string> &&lines)
{
	for (std::string &line : lines)
		result.problems.push_back({ kind, std::move(line) });
}

static std::vector<std::string> budget_problems(const SimulatedCluster &cluster)
{
	const Settings &settings = cluster.env.settings;
	std::vector<std::string> problems;
	const int max_steps = max_steps_in_memory(make_group_config(settings, {}).link);
	if (cluster.max_unwritten_steps > max_steps)
		problems.push_back(std::format(
			"a node held the values of {} steps its storage had not written, more than the {} its budget counts",
			cluster.max_unwritten_steps, max_steps));
	const GroupConfig group_config = make_group_config(settings, cluster.env.model.shape);
	const uint64_t max_names = Fetcher::max_asked_names(
		cluster.env.layout, group_config, settings.chunk_len, Snapshots::max_fetched_names(group_config));
	if (cluster.max_asked_names > max_names)
		problems.push_back(std::format("a node asked for {} names at once, more than the {} its budget counts",
			cluster.max_asked_names, max_names));
	return problems;
}

// An optimization that is off must leave nothing in what the nodes say. (Only the total shows the word that a piece is
// lost: it belongs to both optimizations.)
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

static void judge(
	RunResult &result, const SimulatedCluster &cluster, const Oracle &oracle, const SimulateOptions &options)
{
	Oracle::Verdict verdict = oracle.verify();
	result.wrong_count = verdict.wrong_count;
	result.problems = std::move(verdict.problems);
	add_problems(result, "budget", budget_problems(cluster));
	add_problems(result, "disabled", disabled_mechanism_problems(cluster));
	const bool has_faults = !options.faults.empty();
	add_problems(result, "cost", check_protocol_cost(cluster, options.protocol_cost, has_faults));
}

// Runs on for a time in which every node should have learned that the requests ended, and have dropped them. It counts
// from the run's end, and longer from the last fault, so that a node that was cut off or stopped is reached again. The
// numbers are chosen by hand: a refresh tells a node that a request ended, and a few are allowed for lost ones and for
// word that goes by way of others. Returns what is still kept. What the nodes do meanwhile is not reported.
static std::vector<std::string> run_on_and_find_unreleased(SimulatedCluster &cluster, const Oracle &oracle)
{
	cluster.env.record.verbose = false;
	cluster.env.record.events_file = nullptr;
	const Duration timeout = Duration::from_ns(common::ms_to_ns(cluster.env.settings.failure_timeout_ms));
	const Duration refresh_interval = Duration::from_ns(common::ms_to_ns(cluster.env.settings.refresh_interval_ms));
	constexpr int grace_timeouts = 2;
	constexpr int grace_refreshes = 4;
	const Duration grace = grace_timeouts * timeout + grace_refreshes * refresh_interval;
	const Time end = cluster.env.queue.now;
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
	result.delivered_bytes = static_cast<double>(cluster.delivered_bytes);
	result.move_count = counts.moves;
	result.put_off_count = cluster.moments.count_of(Decision::put_off);
	result.replayed_step_count = oracle.replayed_step_count;
	result.installed_snapshot_count = oracle.installed_snapshot_count;
	result.kv_cache_rollback_count = oracle.kv_cache_rollback_count;
	result.remote_row_step_count = node_totals(cluster).remote_row_step_count;
	result.self_emptied_storage_count = cluster.self_emptied_storage_count;
	result.storage_blocked_count = counts.steps_blocked_by_storage;
	result.max_unwritten_steps = cluster.max_unwritten_steps;
}

static void fill_times(RunResult &result, const SimulatedCluster &cluster, const Oracle &oracle)
{
	result.end_s = common::ns_to_s(cluster.env.queue.now.ns());
	for (const auto &[request, at] : oracle.last_token_produced_at)
		result.last_request_completed_at_s =
			std::max(result.last_request_completed_at_s, common::ns_to_s(at.ns()));
	const uint32_t first_request = cluster.env.references.begin()->first;
	if (const auto first = oracle.last_token_produced_at.find(first_request);
		first != oracle.last_token_produced_at.end())
		result.first_request_completed_at_s = common::ns_to_s(first->second.ns());
	for (const auto &[request, reference] : cluster.env.references) {
		const Requester *requester = cluster.process_of_request(request);
		if (!requester || !requester->has_started())
			continue;
		result.tokens[request] = requester->tokens().tokens;
		const IndexedVector<Time> &came_at = requester->tokens().arrived_at;
		if (came_at.empty())
			continue;
		result.max_first_token_s = std::max(
			result.max_first_token_s, common::ns_to_s((came_at.front() - requester->started_at()).ns()));
		result.max_last_token_s = std::max(
			result.max_last_token_s, common::ns_to_s((came_at.back() - requester->started_at()).ns()));
		for (int token = 1; token < came_at.size(); token++)
			result.max_pause_s = std::max(
				result.max_pause_s, common::ns_to_s((came_at[token] - came_at[token - 1]).ns()));
	}
}

// As a real node does when it ends.
static void write_last_counts(SimulatedCluster &cluster)
{
	RunRecord &record = cluster.env.record;
	if (!record.has_reader())
		return;
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		cluster.write_counts(simulated_node.device.id);
		if (cluster.env.counters)
			record.write_event(simulated_node.device.name(), max_input_work_line(simulated_node.device));
	}
}

namespace {

// Taken when the requests are over and before the run goes on.
struct RunEnd {
	Time at;
	ResultLine line;
	uint64_t kv_cache_rollback_count = 0;
	size_t unexcused_rollback_count = 0;
	uint64_t duplicated_datagram_count = 0;
};

}  // namespace

// The parts of the run's recoveries, each an event of the time it ended: how long it took and was due to take.
static void write_part_events(RunRecord &record, const RecoveryPace &pace)
{
	if (!record.has_reader())
		return;
	for (const MeasuredPart &part : pace.measured_parts())
		record.write_event_at(Time::from_ns(common::s_to_ns(part.ended_at_s)), "run",
			common::Line("part")
				.put("name", name_of(part.part))
				.put("took_s", part.took_s)
				.put("due_s", part.expected_s)
				.put("node", part.node)
				.put("shard", part.shard)
				.put("request", part.request));
}

// The run's last events: each problem that its judges found, then the result line, how often a KV cache went back,
// which experiments/record/verdict.py also counts from the events, and how many datagrams the network gave twice.
static void write_end_events(RunRecord &record, const RunEnd &run_end, const std::vector<Problem> &problems)
{
	for (const Problem &problem : problems)
		record.write_event_at(
			run_end.at, "run", common::Line("problem").put("kind", problem.kind).put("text", problem.text));
	common::Line event("end");
	for (const auto &[name, value] : run_end.line)
		event.put(name, value);
	event.put("taken_back", run_end.kv_cache_rollback_count);
	event.put("taken_back_for_others", run_end.unexcused_rollback_count);
	event.put("duplicated", run_end.duplicated_datagram_count);
	record.write_event_at(run_end.at, "run", event);
}

// What the options ask to be printed of the run beside its result.
static void print_reports(
	const SimulatedCluster &cluster, const SimulateOptions &options, const Account &account, const Samples &samples)
{
	if (options.account)
		account.print(cluster);
	if (options.protocol_cost >= 0)
		print_protocol_cost(cluster);
	if (options.roster_convergence)
		samples.roster_convergence.print();
	if (options.liveness_ages)
		samples.liveness_ages.print();
}

// ---- a run

namespace {

enum class Output { none, printed };

}  // namespace

static RunResult run_and_judge(const SimulateOptions &options, uint64_t seed, Output output)
{
	const bool prints = output == Output::printed;
	const RunFacts facts(options);
	if (prints && options.model_data)
		print_plan(facts);
	// The cluster writes to it, so it must outlive the cluster. A run that prints nothing writes its events all the
	// same.
	const EventsFile events = open_events(options.events);
	const auto write_events_from_now = [&](RunRecord &record) {
		record.events_file = events.get();
		record.verbose = prints && options.verbose;
	};
	const std::unique_ptr<SimulatedCluster> built = build(facts, seed);
	SimulatedCluster &cluster = *built;
	RunResult result;
	const RecoveryRates rates = rates_of(facts);
	const RecoveryBound bound = recovery_bound_of(facts, rates);
	write_events_from_now(cluster.env.record);
	write_first_events(cluster, options, seed, bound);
	Account account;
	if (prints && options.account)
		account.attach(cluster, options);
	result.unsuitable_settings = unsuitable_settings_or_throw(facts, prints);
	if (options.protocol_cost >= 0 && device::thread_counters().can_count_instructions_and_cycles())
		cluster.env.counters = &device::thread_counters();
	Oracle oracle(cluster, bound, rates);
	cluster.watcher = &oracle;
	report_bytes_ahead_of_weights(cluster, oracle.pace);

	Samples samples;
	result.is_done = run_to_its_end(cluster, facts, oracle, samples);
	if (prints && options.verbose)
		print_where_nodes_stand(cluster);
	oracle.pace.on_run_end();
	judge(result, cluster, oracle, options);
	write_part_events(cluster.env.record, oracle.pace);
	fill_counts(result, cluster, oracle);
	fill_times(result, cluster, oracle);
	RunEnd run_end{ .at = cluster.env.queue.now,
		.line = result_of(cluster, result, options.requests, seed),
		.kv_cache_rollback_count = oracle.kv_cache_rollback_count,
		.unexcused_rollback_count = oracle.unexcused_rollbacks.size(),
		.duplicated_datagram_count = cluster.network.duplicated_count };

	write_last_counts(cluster);
	if (prints)
		print_reports(cluster, options, account, samples);
	if (result.is_done) {
		add_problems(result, "unreleased", run_on_and_find_unreleased(cluster, oracle));
		write_events_from_now(cluster.env.record);
		// What the nodes that run still hold, after the time they had to let go. Nothing else of that time is
		// in the record, so the other counts, which go on through it, are not said again.
		for (const SimulatedNode &simulated_node : cluster.nodes)
			if (simulated_node.device.power == Power::running)
				cluster.write_what_is_held(simulated_node.device.id);
	}

	result.is_ok = result.problems.empty();
	run_end.line.insert(run_end.line.begin(), { "ok", std::format("{:d}", result.is_ok) });
	write_end_events(cluster.env.record, run_end, result.problems);
	if (prints)
		report(oracle, result, run_end.line);
	// Every fault that ends has ended.
	result.is_feasible = cluster.is_feasible(cluster.present_nodes());
	result.extra_node_count = common::narrow<int>(cluster.present_nodes().size()) - cluster.env.layout.S;
	return result;
}

RunResult run(const SimulateOptions &options, uint64_t seed) { return run_and_judge(options, seed, Output::none); }
RunResult run_and_print(const SimulateOptions &options, uint64_t seed)
{
	return run_and_judge(options, seed, Output::printed);
}

}  // namespace simulator
