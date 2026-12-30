// Each seed draws conditions and a few faults. An option that was given holds for every seed instead. A fault is of one
// of two sorts, each as likely:
// - anywhere: it falls when a requester has its k-th token. k is even over the run, its start and the time after its
//   end included, however long the recoveries between take.
// - aimed: it falls from a millisecond to a failure timeout after a moment that is just before or just after a decision
//   that nothing takes back (cluster/moments.h). If nothing brings the decision about by itself, a cause is added
//   (DecisionCause).
// Both sorts fall only at moments that can come in the run. A fault only takes away what a request can still be
// computed without: that is checked when it falls (NODES/feasible, faults.h).
//
// What a seed means depends on the order of the draws. One draw more or less, or two exchanged, makes every seed
// another run. So two draws are never arguments of the same call, because C++ does not fix the order in which those are
// evaluated.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <format>
#include <print>
#include <type_traits>

#include "common/numbers.h"
#include "simulator/run/run.h"
#include "simulator/scenarios/random.h"

using namespace protocol;

namespace simulator {

namespace {

double draw_uniform(Rng &rng, double min, double max) { return min + (max - min) * rng.uniform(); }

// ---- the faults

// What brings about a decision that nothing brings about by itself.
enum class DecisionCause {
	none,
	shard_caches_lost,  // every node of a shard restarts or is killed: the shard's KV caches are lost
	shard_killed,       // every node of a shard is killed
	requester_away,     // a requester is away while another request waits behind its own
	// Two halves of the nodes are cut from each other, and each computes a request of its own.
	cut_in_halves,
};
struct Aim {
	const char *moment;
	int max_nth;  // the fault takes one of the first max_nth such moments, or of as many as can come
	DecisionCause cause = DecisionCause::none;  // what else has to happen, or no such moment may come
};
constexpr Aim aims[] = {
	{ "before-begin", 2 },
	{ "after-begin", 2 },
	{ "before-begin", 2, DecisionCause::requester_away },
	{ "after-evict", 2, DecisionCause::cut_in_halves },
	{ "after-replay", 3, DecisionCause::shard_caches_lost },
	{ "after-replay", 3, DecisionCause::shard_killed },
	{ "after-leave", 2, DecisionCause::shard_killed },
	{ "before-done", 2 },
	{ "after-done", 2 },
};

// A time for a fault: this long after a moment.
struct FaultTime {
	std::string moment;
	double after_s = 0;
};

class FaultDraw {
public:
	FaultDraw(SimulateOptions &options, uint64_t seed)
		: options_(options),
		  shards_(options.G * options.P),
		  nodes_(shards_ * options.replication + options.extra_nodes),
		  timeout_s_(options.settings.failure_timeout_ms / 1e3),
		  rng_(mix64(seed, 0x666c7473))
	{
	}
	void draw_all();

private:
	int draw_below(int count) { return below(rng_.next(), count); }
	bool draw_one_in(double count) { return rng_.uniform() * count < 1; }
	double draw_log_uniform(double min, double max) { return min * std::pow(max / min, rng_.uniform()); }
	std::string draw_requester() { return std::format("r{}", draw_below(options_.requesters())); }
	std::string draw_shard() { return std::format("s{}", draw_below(shards_)); }
	std::string draw_nodes(int max) { return std::format("~{}", 1 + draw_below(std::max(1, max))); }
	// Requests that surely end with all their tokens. One requester gives up a request that is not done when it
	// asks the next.
	int done_request_count() const
	{
		return options_.one_requester && options_.gap_after_start_s >= 0 ? 1 : options_.requests;
	}
	int max_moment_count(Decision decision) const;
	FaultTime draw_time(double share = 1.1);

	bool can_have_a_waiting_request() const;
	void draw_second_request(bool second_has_to_wait);
	void draw_anywhere();
	void draw_aimed(const Aim &aim);
	void draw_cause(DecisionCause cause);
	void strike(const std::string &whom, const FaultTime &time);
	void strike_requester(const std::string &requester, const FaultTime &time, double min_s = 0);
	void cut(const std::string &whom, const FaultTime &time);
	void add_fault(const std::string &what, const FaultTime &time, double lasts_s = 0);

	SimulateOptions &options_;
	const int shards_;
	const int nodes_;
	const double timeout_s_;
	Rng rng_;
};

void FaultDraw::draw_all()
{
	std::vector<const Aim *> drawn;  // nullptr: anywhere
	const int faults = options_.is_longer_run ? 4 + draw_below(5) : 2 + draw_below(3);
	for (int i = 0; i < faults; i++)
		drawn.push_back(draw_one_in(2) ? &aims[draw_below(std::size(aims))] : nullptr);
	const auto needs_a_waiting_request = [](const Aim *aim) {
		return aim &&
			(aim->cause == DecisionCause::requester_away || aim->cause == DecisionCause::cut_in_halves);
	};
	// In a run that has no such request, the fault falls anywhere.
	if (!can_have_a_waiting_request())
		std::replace_if(drawn.begin(), drawn.end(), needs_a_waiting_request, nullptr);
	draw_second_request(std::any_of(drawn.begin(), drawn.end(), needs_a_waiting_request));
	for (const Aim *aim : drawn)
		if (aim)
			draw_aimed(*aim);
		else
			draw_anywhere();
}

// Whether the run has a second request that waits behind the first and has a requester of its own, or the draws may
// still give it one.
bool FaultDraw::can_have_a_waiting_request() const
{
	if (options_.one_requester)
		return false;
	return !options_.given.contains("requests") || (options_.requests > 1 && options_.gap_after_start_s >= 0);
}

// The two requests come one after the other, or the second while the first goes on, so that it waits. They have two
// requesters, or one that gives up the first request for the second. second_has_to_wait: a drawn fault needs a second
// request that waits and has a requester of its own.
void FaultDraw::draw_second_request(bool second_has_to_wait)
{
	const bool has_two = draw_one_in(2.5);
	const bool overlaps = draw_one_in(2);
	const bool of_one_requester = draw_one_in(3);
	if (options_.given.contains("requests") || !(has_two || second_has_to_wait))
		return;
	options_.requests = 2;
	if (!options_.given.contains("n-gen"))
		options_.n_gen = options_.n_gen * 3 / 5;
	const double every = draw_uniform(rng_, 0, 15);
	if (!options_.given.contains("every") && (overlaps || second_has_to_wait))
		options_.gap_after_start_s = every;
	if (of_one_requester && !second_has_to_wait)
		options_.one_requester = true;
}

// How often such a moment can come. The replays and the moves have no such limit.
int FaultDraw::max_moment_count(Decision decision) const
{
	switch (decision) {
	case Decision::begin:
		return options_.requests;
	case Decision::put_off:  // a request, for an earlier one
		return options_.requests - 1;
	case Decision::done:
		return done_request_count();
	case Decision::replay:
	case Decision::leave:
	case Decision::token:
		break;
	}
	return INT_MAX;
}

// In the first `share` of the tokens that surely come, the run's start included. Past the last token, it is after the
// run's end.
FaultTime FaultDraw::draw_time(double share)
{
	const int tokens = done_request_count() * options_.n_gen;
	const int token = draw_below(std::max(2, static_cast<int>(share * tokens)) + 1);
	if (token == 0)
		return { .moment = "before-begin", .after_s = draw_uniform(rng_, 0, 1) };
	if (token <= tokens)
		return { .moment = std::format("after-token#{}", token), .after_s = draw_uniform(rng_, 0, 1) };
	return { .moment = std::format("after-done#{}", done_request_count()), .after_s = draw_uniform(rng_, 0, 8) };
}

void FaultDraw::draw_anywhere()
{
	const FaultTime time = draw_time();
	const double what = rng_.uniform();
	if (what < 0.15)  // down to the fewest that can do
		add_fault(std::format("killrand:{:.3f}/feasible", draw_uniform(rng_, 0.3, 1)), time);
	else if (what < 0.25)
		strike_requester(draw_requester(), time);
	else if (what < 0.4)
		strike("~1", time);
	else if (what < 0.6)
		strike(draw_shard(), time);
	else
		strike(draw_nodes(nodes_ / 3), time);
}

void FaultDraw::draw_aimed(const Aim &aim)
{
	draw_cause(aim.cause);
	const std::string name = aim.moment;
	const DecisionPoint point = *Moment::parse_moment_name(name);
	const int max_nth = std::min(aim.max_nth, max_moment_count(point.decision));
	const FaultTime time{ .moment = std::format("{}#{}", name, 1 + draw_below(max_nth)),
		.after_s = draw_log_uniform(0.001, timeout_s_) };
	const bool is_of_a_request = name.ends_with("begin") || name.ends_with("evict") || name.ends_with("done");
	if (is_of_a_request && draw_one_in(4)) {
		strike_requester(draw_requester(), time);
		return;
	}
	const double who = rng_.uniform();
	if (who < 0.5)
		strike(point.is_of_a_node() ? "self" : "~1", time);
	else if (who < 0.6)
		strike("mates", time);
	else if (who < 0.7)
		strike("mate", time);
	else if (who < 0.8)
		strike("holders", time);
	else if (who < 0.9)
		strike("holder", time);
	else
		strike(draw_nodes(nodes_ / 3), time);
}

// The shard and the time are drawn for every cause, so that the later draws do not depend on it.
void FaultDraw::draw_cause(DecisionCause cause)
{
	const std::string shard = draw_shard();
	const FaultTime time = draw_time(0.8);
	switch (cause) {
	case DecisionCause::none:
		break;
	case DecisionCause::shard_caches_lost:
		if (draw_one_in(2))
			add_fault("restart:" + shard + "/feasible", time, draw_log_uniform(0.1, 20));
		else
			add_fault("kill:" + shard + "/feasible", time);
		break;
	case DecisionCause::shard_killed:
		add_fault("kill:" + shard + "/feasible", time);
		break;
	case DecisionCause::requester_away:
		strike_requester("r0", draw_time(0.4), timeout_s_);
		break;
	case DecisionCause::cut_in_halves:
		add_fault(std::format("cut:~{},r1", nodes_ / 2), { "before-begin", 0.001 }, draw_uniform(rng_, 5, 25));
		break;
	}
}

void FaultDraw::strike(const std::string &whom, const FaultTime &time)
{
	const double kind = rng_.uniform();
	if (kind < 0.25)
		add_fault("kill:" + whom + "/feasible", time);
	else if (kind < 0.5)
		add_fault("restart:" + whom + "/feasible", time, draw_log_uniform(0.1, 20));
	else if (kind < 0.65)
		add_fault("wipe:" + whom + "/feasible", time, draw_log_uniform(0.1, 20));
	else if (kind < 0.75)
		add_fault("stop:" + whom, time, draw_log_uniform(0.5, 20));
	else if (kind < 0.8)
		add_fault("freeze:" + whom, time, draw_log_uniform(0.5, 20));
	else
		cut(whom, time);
}

// Each requester falls on either side. Of several nodes drawn, up to half of all are cut.
void FaultDraw::cut(const std::string &whom, const FaultTime &time)
{
	const bool is_one_node = whom == "~1" || whom == "self" || whom == "mate" || whom == "holder";
	std::string side = whom[0] == '~' && !is_one_node ? draw_nodes(nodes_ / 2) : whom;
	std::string other_side = draw_nodes(6);
	if (is_one_node && draw_one_in(8)) {
		add_fault("cut:" + side + "/feasible", time);  // for good
		return;
	}
	for (int requester = 0; requester < options_.requesters(); requester++)
		if (draw_one_in(2))
			(draw_one_in(2) ? side : other_side) += std::format(",r{}", requester);
	const double lasts_s = draw_log_uniform(0.5, 25);
	if (draw_one_in(2))
		add_fault("cut:" + side, time, lasts_s);
	else if (draw_one_in(2))
		add_fault("cut:" + side + "|" + other_side, time, lasts_s);
	else if (draw_one_in(2))
		add_fault("oneway:" + side + "|" + other_side, time, lasts_s);
	else
		add_fault("oneway:" + other_side + "|" + side, time, lasts_s);
}

// /feasible is for nodes, so it does not apply to a requester. It always comes back.
void FaultDraw::strike_requester(const std::string &requester, const FaultTime &time, double min_s)
{
	const double lasts_s = min_s > 0 ? min_s + draw_uniform(rng_, 1, 15) : draw_log_uniform(0.5, 25);
	if (draw_one_in(2))
		add_fault("stop:" + requester, time, lasts_s);
	else
		add_fault("cut:" + requester, time, lasts_s);
}

void FaultDraw::add_fault(const std::string &what, const FaultTime &time, double lasts_s)
{
	std::string fault = std::format("{}@{}+{:.3f}", what, time.moment, time.after_s);
	if (lasts_s > 0)
		fault += std::format("-{:.3f}", time.after_s + lasts_s);
	options_.faults.push_back(fault);
}

// ---- the switches

// Sets no option that was given.
class ConditionDraw {
public:
	ConditionDraw(SimulateOptions &options, const SimulateOptions &base, uint64_t seed)
		: options_(options),
		  base_(base),
		  seed_(seed)
	{
	}
	void set_shape();
	void draw_hard();
	void draw_conditions();
	void draw_storage();
	void draw_loss();
	void draw_own_bytes();

private:
	template <class Field> void set(const char *option, Field &field, std::type_identity_t<Field> value)
	{
		if (!base_.given.contains(option))
			field = value;
	}
	Rng source(uint64_t salt) const { return Rng(mix64(seed_, salt)); }
	// With this chance a value between `min` and `max`, else 0. Both numbers are always drawn, so that the later
	// draws do not depend on the first.
	static double draw_condition(Rng &rng, double chance, double min, double max)
	{
		const bool is_on = rng.uniform() < chance;
		const double value = draw_uniform(rng, min, max);
		return is_on ? value : 0;
	}

	SimulateOptions &options_;
	const SimulateOptions &base_;
	const uint64_t seed_;
};

void ConditionDraw::set_shape()
{
	const SimulateOptions small = small_layout(base_.is_longer_run ? 160 : 40);
	set("stages", options_.G, small.G);
	set("shards-per-stage", options_.P, small.P);
	set("replication", options_.replication, small.replication);
	set("extra-nodes", options_.extra_nodes, small.extra_nodes);
	set("shards-per-node", options_.shards_per_node, small.shards_per_node);
	set("n-gen", options_.n_gen, small.n_gen);
	if (base_.has_long_prompt || base_.has_long_chunks)
		set("prompt", options_.prompt, 256);
	// The values of a chunk of this size have tens of pieces.
	if (base_.has_long_chunks)
		set("set chunk_len", options_.settings.chunk_len, 64);
}

void ConditionDraw::draw_hard()
{
	if (!base_.has_harsh_conditions)
		return;
	set("jitter-ms", options_.network.jitter_ms, 10);
	if (base_.given.contains("slow"))
		return;
	const int nodes = options_.G * options_.P * options_.replication + options_.extra_nodes;
	Rng slow = source(0x736c);
	for (int k = 0; k < 2; k++)
		options_.slow_nodes.push_back(below(slow.next(), nodes));
}

void ConditionDraw::draw_conditions()
{
	Rng conditions = source(0x7377);
	const double dup = draw_condition(conditions, 0.3, 0.01, 0.1);
	const double late = draw_condition(conditions, 0.3, 0.005, 0.03);
	const double dropped_step_answer = draw_condition(conditions, 0.5, 0.2, 1);
	const double cb_ms = draw_uniform(conditions, 0, 5);
	const bool has_memory_bound = conditions.uniform() < 0.5;
	// In bursts, as when a queue is full or a signal fades. Anything longer is a cut.
	const double burst_ms = draw_condition(conditions, 0.3, 20, 300);
	set("dup", options_.network.duplicate_probability, dup);
	set("late", options_.network.late_probability, late);
	set("late-cb", options_.config.bugs.dropped_step_answer_probability, dropped_step_answer);
	set("cb-ms", options_.config.model.max_callback_delay_ms, cb_ms);
	// Not with chunks of 64 tokens: such a step takes more.
	set("mem-mb", options_.device.memory_bytes, has_memory_bound && !base_.has_long_chunks ? 200u << 20 : 0);
	set("burst-ms", options_.network.burst_ms, burst_ms);
}

// With a slow storage, logs are written seconds late, or are lost with their process.
void ConditionDraw::draw_storage()
{
	Rng storage = source(0x7374);
	if (const double mbs = draw_condition(storage, 0.3, 0.2, 5); mbs > 0)
		set("storage-mbs", options_.device.storage.rate_mbs, mbs);
}

// More loss than the link's own (device::NetworkSpec), which a run has otherwise.
void ConditionDraw::draw_loss()
{
	Rng losses = source(0x6c73);
	const double more_loss = draw_condition(losses, 0.5, 0.005, 0.03);
	if (base_.has_harsh_conditions)
		set("loss", options_.network.loss, 0.05);
	else if (base_.has_long_chunks && more_loss > 0)
		set("loss", options_.network.loss, more_loss);
}

// The first bytes of a partial sum are then the node's own share of a value that is put together, not added up, as for
// the inputs of the model's mixer and FFN.
void ConditionDraw::draw_own_bytes()
{
	Rng own = source(0x6f77);
	if (own.uniform() < 0.5)
		set("own-bytes", options_.config.model.own_bytes_per_token, 512);
}

}  // namespace

SimulateOptions random_options(const SimulateOptions &base, int seed)
{
	SimulateOptions options = base;
	options.seed = static_cast<uint64_t>(seed);
	ConditionDraw conditions(options, base, options.seed);
	conditions.set_shape();
	conditions.draw_hard();
	conditions.draw_conditions();
	conditions.draw_storage();
	conditions.draw_loss();
	conditions.draw_own_bytes();
	FaultDraw(options, options.seed).draw_all();
	return options;
}

// ---- the runs

namespace {

class RunTotals {
public:
	void add(const SimulateOptions &base, const SimulateOptions &options, const RunResult &result);
	void print(const SimulateOptions &base) const;
	int failed_runs = 0;  // runs with a problem

private:
	int runs_ = 0;
	int minimal_runs_ = 0;  // runs that left as few nodes as a request needs
	int infeasible_runs_ = 0;
	uint64_t delivered_count_ = 0;
	double delivered_bytes_ = 0;
	uint64_t max_moves_ = 0;
	std::map<std::string, int> runs_with_;  // by fault and switch: the runs that had it
	std::vector<double> pauses_s_;          // of the runs that finished
	std::vector<double> first_token_times_s_;
};

}  // namespace

void RunTotals::add(const SimulateOptions &base, const SimulateOptions &options, const RunResult &result)
{
	std::set<std::string> kinds;
	for (const std::string &fault : options.faults)
		kinds.insert(fault.substr(0, fault.find_first_of(":@")));
	for (const std::string &kind : kinds)
		runs_with_[kind]++;
	runs_with_["two requests"] += options.requests > 1;
	runs_with_["dup"] += options.network.duplicate_probability > 0;
	runs_with_["late"] += options.network.late_probability > 0;
	runs_with_["late-cb"] += options.config.bugs.dropped_step_answer_probability > 0;
	runs_with_["mem-mb"] += options.device.memory_bytes > 0;
	runs_with_["burst"] += options.network.loss > 0 && options.network.burst_ms > 0;
	runs_with_["storage-mbs"] += options.device.storage.rate_mbs != base.device.storage.rate_mbs;
	runs_with_["loss"] += options.network.loss > base.network.loss;
	runs_with_["own-bytes"] += options.config.model.own_bytes_per_token > 0;
	runs_++;
	failed_runs += !result.is_ok;
	minimal_runs_ += result.is_feasible && result.extra_node_count == 0;
	infeasible_runs_ += !result.is_feasible;
	delivered_count_ += result.delivered_count;
	delivered_bytes_ += result.delivered_bytes;
	max_moves_ = std::max(max_moves_, result.move_count);
	if (result.is_done) {
		pauses_s_.push_back(result.max_pause_s);
		first_token_times_s_.push_back(result.max_first_token_s);
	}
}

void RunTotals::print(const SimulateOptions &base) const
{
	std::println(
		"random faults, seeds {} - {}: {} of {} with a problem (not done, a token not the reference's, a shard "
		"left with no node with no fault to excuse it, something kept of a request done)",
		base.first_seed, base.first_seed + base.random - 1, failed_runs, runs_);
	if (!pauses_s_.empty()) {
		std::vector<double> pauses = pauses_s_;
		std::vector<double> firsts = first_token_times_s_;
		std::sort(pauses.begin(), pauses.end());
		std::sort(firsts.begin(), firsts.end());
		const size_t median = pauses.size() / 2;
		const size_t nine_in_ten = pauses.size() * 9 / 10;
		std::println("  longest pause: median {:.1f} s, nine in ten under {:.1f} s, the most {:.1f} s",
			pauses[median], pauses[nine_in_ten], pauses.back());
		std::println("  the first token: median {:.1f} s, nine in ten before {:.1f} s, the latest {:.1f} s",
			firsts[median], firsts[nine_in_ten], firsts.back());
	}
	std::println("  datagrams a run {:.0f} thousand, {:.0f} MB; most moves in a run {}",
		common::ratio(delivered_count_, 1000) / std::max(1, runs_), delivered_bytes_ / 1e6 / std::max(1, runs_),
		max_moves_);
	std::println("  nodes left at the end: as few as a request takes in {} runs, too few in {}", minimal_runs_,
		infeasible_runs_);
	std::string with;
	for (const auto &[what, runs] : runs_with_)
		with += " " + what + " " + std::to_string(runs);
	std::println("  runs with each fault and switch:{}", with);
}

// With the options that give the run again.
static void print_problems(int seed, const SimulateOptions &options, const RunResult &result)
{
	std::string arguments;
	for (const std::string &fault : options.faults)
		arguments += " --fault " + fault;
	for (int node : options.slow_nodes)
		arguments += " --slow " + std::to_string(node);
	std::println("  seed {}: done {:d} ({}){}", seed, result.is_done, describe(options), arguments);
	constexpr size_t max_printed_problems = 4;
	for (size_t i = 0; i < std::min(max_printed_problems, result.problems.size()); i++)
		std::println("      PROBLEM: {}", result.problems[i].text);
}

int run_random_seeds(const SimulateOptions &base)
{
	if (base.given.contains("fault")) {
		std::println(stderr, "--random draws the faults itself, seed by seed");
		return 2;
	}
	constexpr int max_printed_seeds = 12;
	constexpr double long_pause_s = 10;
	const bool is_one_seed = base.random == 1;  // printed in full
	RunTotals totals;
	UnsuitableSettingPrinter settings;
	for (int seed = base.first_seed; seed < base.first_seed + base.random; seed++) {
		const SimulateOptions options = random_options(base, seed);
		const RunResult result =
			is_one_seed ? run_and_print(options, options.seed) : run(options, options.seed);
		if (!is_one_seed)
			settings.print_new(result);
		totals.add(base, options, result);
		if (base.prints_long_pauses && result.max_pause_s >= long_pause_s)
			std::println(
				"  seed {}: pause {:.1f} s, moves {}", seed, result.max_pause_s, result.move_count);
		if (!result.is_ok && totals.failed_runs <= max_printed_seeds)
			print_problems(seed, options, result);
	}
	totals.print(base);
	return totals.failed_runs ? 1 : 0;
}

}  // namespace simulator
