#include "simulator/oracle/core_pace.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "protocol/serving/stored_objects.h"
#include "simulator/oracle/expected_step_time.h"
#include "simulator/oracle/resource_shares.h"

using namespace protocol;

namespace simulator {

void CorePace::on_kv_cache_step_changed(int node)
{
	const int shard = facts_.truth.loaded_shard(node);
	if (shard == no_shard)
		return;
	forget_steps_if_wiped(node);
	const int stage = facts_.truth.cluster.env.layout.stage(shard);
	for (uint32_t request : facts_.requests_to_progress) {
		const int32_t step = facts_.truth.kv_cache_step(node, request);
		int32_t &last_taken = core_uses_[node]
					      .last_steps_taken.try_emplace({ request, stage }, before_first_step)
					      .first->second;
		const RecoveryRates::Step::Stage &rates = step_rates(facts_, request, step).stages[stage];
		if (step == last_taken + 1)
			add_step(node, shard, request, step);
		else if (step > before_first_step && step <= last_taken)
			core_uses_[node].steps.without_pieces_s += rates.replay_calls_core_s;
		last_taken = std::max(last_taken, step);
	}
}

// A wiped storage counts its incarnations from the start again.
void CorePace::forget_steps_if_wiped(int node)
{
	const SimulatedDevice &device = facts_.truth.cluster.nodes[node].device;
	CoreUse &core = core_uses_[node];
	if (device.power_epoch != core.power_epoch_of_steps && device.incarnation <= core.incarnation)
		core.last_steps_taken.clear();
	core.power_epoch_of_steps = device.power_epoch;
	core.incarnation = device.incarnation;
}

void CorePace::add_step(int node, int shard, uint32_t request, int32_t step)
{
	const int stage = facts_.truth.cluster.env.layout.stage(shard);
	const RecoveryRates::Step::Stage &rates = step_rates(facts_, request, step).stages[stage];
	StepsDue &due = core_uses_[node].steps;
	due.without_pieces_s += rates.calls_core_s + rates.asks_core.taken_s;
	due.pieces_s += rates.pieces_core.taken_s;
	due.further_pieces_s += rates.pieces_core.taken_s - facts_.rates.token_step.stages[stage].pieces_core.taken_s;
	add_given(node, shard, step_rates(facts_, request, step));
	const RequestSteps &steps = facts_.truth.cluster.env.references.at(request).steps;
	const bool makes_token = step + 1 >= steps.prompt_step_count();
	const bool is_behind = step + 1 < facts_.truth.last_produced_step(request, facts_.connected_nodes);
	if (makes_token && !is_behind) {
		due.without_pieces_s += rates.head_taken_core_s;
		add_given_to_head(shard, rates.head_given_core_s);
	}
}

// By the node paired with it on each shard that the step's values come from (RecoveryRates::Step::pacing_device_kinds).
void CorePace::add_given(int node, int shard, const RecoveryRates::Step &rates)
{
	const Layout &layout = facts_.truth.cluster.env.layout;
	const int stage = layout.stage(shard);
	const NodesByShard<int> nodes = nodes_in_pairing_order(facts_);
	const auto place = common::narrow<int>(std::ranges::find(nodes[shard], node) - nodes[shard].begin());
	for (int of_shard = 0; of_shard < layout.S; of_shard++) {
		const int of_stage = layout.stage(of_shard);
		if (of_shard == shard || nodes[of_shard].empty() || (of_stage != stage && of_stage != stage - 1))
			continue;
		using ValuesCore = RecoveryRates::Step::Stage::ValuesCore;
		const auto of_shard_s = [&](const ValuesCore &core) {
			return of_stage == stage ? core.given_in_stage_s / (layout.P - 1) : core.given_on_s / layout.P;
		};
		StepsDue &giver = core_uses_[nodes[of_shard][place % nodes[of_shard].size()]].steps;
		giver.without_pieces_s += of_shard_s(rates.stages[of_stage].asks_core);
		const double pieces_s = of_shard_s(rates.stages[of_stage].pieces_core);
		giver.pieces_s += pieces_s;
		giver.further_pieces_s += pieces_s - of_shard_s(facts_.rates.token_step.stages[of_stage].pieces_core);
	}
}

// A last-stage shard is given to by every other shard, and any other shard by the last stage.
void CorePace::add_given_to_head(int shard, double given_s)
{
	const Layout &layout = facts_.truth.cluster.env.layout;
	const bool is_last = layout.is_last_stage(shard);
	std::vector<int> givers;
	for (const auto &[node, of_shard] : facts_.truth.nodes_with_loaded_shard())
		if (is_last ? of_shard != shard : layout.is_last_stage(of_shard))
			givers.push_back(node);
	for (int giver : givers)
		core_uses_[giver].steps.without_pieces_s += given_s / static_cast<double>(givers.size());
}

CorePace::Counted CorePace::count(int node) const
{
	const SimulatedNode &simulated_node = facts_.truth.cluster.nodes[node];
	const SimulatedDevice &device = simulated_node.device;
	const Node::Counts counts = device.node ? device.node->counts() : Node::Counts{};
	return { .power_epoch = device.power_epoch,
		.core_charged_ns = device.core_charged_ns,
		.range_bytes_taken = simulated_node.storage.counts.range_bytes_taken,
		.pieces_used = counts.pieces_in - counts.pieces_unused,
		.bytes_given = counts.step_piece_bytes_out + counts.background_piece_bytes_out +
			counts.extra_copy_piece_bytes_out,
		.copied_bytes_given = counts.background_piece_bytes_out + counts.extra_copy_piece_bytes_out,
		.values_logged = simulated_node.storage.counts.values_logged };
}

// Those of its own stage are its steps' inputs, and are due with them (add_step).
double CorePace::count_copied_values(int node, const Counted &before, const Counted &now) const
{
	const int own_shard = facts_.truth.current_shard(node);
	const int own_stage = own_shard != no_shard ? facts_.truth.cluster.env.layout.stage(own_shard) : no_stage;
	uint64_t values = 0;
	for (const auto &[of, count] : now.values_logged) {
		const auto &[stage, shard] = of;
		if (stage == own_stage && (shard == no_shard || shard == own_shard))
			continue;
		const auto it = before.values_logged.find(of);
		values += count - (it != before.values_logged.end() ? it->second : 0);
	}
	return static_cast<double>(values);
}

// A node waits for a value while the request does, until its shard is loaded, and while others of its shard are ahead.
bool CorePace::is_waiting_for_values(int node) const
{
	const int shard = facts_.truth.current_shard(node);
	if (facts_.truth.loaded_shard(node) != shard)
		return true;
	return std::ranges::any_of(facts_.requests_to_progress, [&](uint32_t request) {
		return facts_.truth.kv_cache_step(node, request) + 1 <
			facts_.truth.farthest_step_by_shard(request)[shard];
	});
}

CorePace::Askers CorePace::find_askers(bool is_waiting) const
{
	const SimulatedCluster &cluster = facts_.truth.cluster;
	Askers askers{ .by_shard{ cluster.env.layout.S } };
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const int node = simulated_node.device.id;
		const int shard = cluster.is_running(node) ? facts_.truth.current_shard(node) : no_shard;
		if (shard == no_shard)
			continue;
		const double times =
			is_waiting || is_waiting_for_values(node) ? facts_.rates.core_work.asks_while_waiting : 1;
		askers.times_by_node[node] = times;
		askers.by_shard[shard].nodes++;
		askers.by_shard[shard].times += times;
	}
	return askers;
}

double CorePace::asks_due_share(int node, const Askers &askers) const
{
	const auto asks = askers.times_by_node.find(node);
	if (asks == askers.times_by_node.end())
		return 0;
	const Layout &layout = facts_.truth.cluster.env.layout;
	const int shard = facts_.truth.current_shard(node);
	const int stage = layout.stage(shard);
	const RecoveryRates::CoreWork &work = facts_.rates.core_work;
	int shards = 0;
	double times = 0;  // of the nodes that ask this shard's: of its stage, and of the next
	for (int other = 0; other < layout.S; other++) {
		const int of_stage = layout.stage(other);
		if (other == shard || (of_stage != stage && of_stage != (stage + 1) % layout.G))
			continue;
		shards++;
		times += askers.by_shard[other].times;
	}
	// Any node there may be the one that they all ask.
	const double requesters_s =
		stage == 0 || layout.is_last_stage(shard) ? count_waiting_requesters() * work.requester_asks_share : 0;
	return requesters_s + asks->second * work.asks_share[stage] +
		work.asked_share[stage] * times / std::max(shards, 1) / askers.by_shard[shard].nodes;
}

// Those whose requests wait for their turn ask too.
int CorePace::count_waiting_requesters() const
{
	const SimulatedCluster &cluster = facts_.truth.cluster;
	return common::narrow<int>(std::ranges::count_if(cluster.env.references, [&](const auto &entry) {
		const Requester *requester = cluster.process_of_request(entry.first);
		return requester && requester->has_started() && !requester->has_all_tokens() &&
			!requester->is_superseded();
	}));
}

double CorePace::pieces_under_way_s(int node) const
{
	const int shard = facts_.truth.loaded_shard(node);
	if (shard == no_shard)
		return 0;
	const uint32_t request = *facts_.requests_to_progress.begin();
	const int32_t step = facts_.truth.kv_cache_step(node, request) + 1;
	if (step >= facts_.truth.cluster.env.references.at(request).steps.step_count())
		return 0;
	const int stage = facts_.truth.cluster.env.layout.stage(shard);
	const RecoveryRates::Step::Stage::ValuesCore &pieces =
		step_rates(facts_, request, step).stages[stage].pieces_core;
	return pieces.taken_s + pieces.given_in_stage_s + pieces.given_on_s;
}

std::map<int, CorePace::Pieces> CorePace::take_pieces()
{
	const SimulatedCluster &cluster = facts_.truth.cluster;
	const auto count_of = [](uint64_t bytes) { return common::ratio(bytes, piece_bytes); };
	std::map<int, Pieces> pieces;
	// A range is written when its last piece has come, so the values of one second may count below 0, and as much
	// more in others.
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const int node = simulated_node.device.id;
		const Counted now = count(node);
		CoreUse &core = core_uses_[node];
		const Counted before = std::exchange(core.counted, now);
		core.charged_s = common::ns_to_s(now.core_charged_ns - before.core_charged_ns);
		if (before.power_epoch != now.power_epoch || !cluster.is_running(node))
			continue;
		const double weights = count_of(now.range_bytes_taken - before.range_bytes_taken);
		pieces[node] = { .weights = weights,
			.values = static_cast<double>(now.pieces_used - before.pieces_used) - weights,
			.given = count_of(now.bytes_given - before.bytes_given),
			.copied_given = count_of(now.copied_bytes_given - before.copied_bytes_given),
			.copied_values = count_copied_values(node, before, now) };
	}
	return pieces;
}

double CorePace::useful_share(const std::map<int, Pieces> &pieces)
{
	const RecoveryRates::CoreWork &work = facts_.rates.core_work;
	double due = 0, given = 0;
	for (const auto &[node, of_node] : pieces) {
		due += of_node.weights * work.sent_per_weights_piece + of_node.values * work.sent_per_value_piece;
		given += of_node.given;
	}
	const double due_in_both = due + std::exchange(due_before_, due);
	const double given_in_both = given + std::exchange(given_before_, given);
	return given_in_both > 0 ? std::min(due_in_both / given_in_both, 1.0) : 1;
}

void CorePace::count_second(bool is_recovering, bool is_waiting)
{
	const SimulatedCluster &cluster = facts_.truth.cluster;
	const RecoveryRates::CoreWork &work = facts_.rates.core_work;
	const std::map<int, Pieces> pieces_by_node = take_pieces();
	const double useful = useful_share(pieces_by_node);
	double copied_values = 0, copied_given = 0;
	for (const auto &[node, pieces] : pieces_by_node) {
		copied_values += pieces.copied_values;
		copied_given += pieces.copied_given;
	}
	const bool is_counted = !facts_.requests_to_progress.empty() && facts_.is_measuring();
	const CopiesUnderWay copies(facts_.truth);
	const Askers askers = is_counted ? find_askers(is_waiting) : Askers{};
	const bool is_steady = !is_recovering && std::ranges::none_of(pieces_by_node, [&](const auto &entry) {
		return entry.second.weights > 0 || copies.is_taking(entry.first) || is_waiting_for_values(entry.first);
	});
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const int node = simulated_node.device.id;
		CoreUse &core = core_uses_[node];
		const StepsDue steps = std::exchange(core.steps, {});
		const double left_under_way_s = std::exchange(core.pieces_under_way_s, 0);
		const auto it = pieces_by_node.find(node);
		const bool goes_on = is_counted && it != pieces_by_node.end();
		if (goes_on && is_steady)
			core.pieces_under_way_s = pieces_under_way_s(node);
		else
			core.steady.due_s += left_under_way_s;
		if (!goes_on)
			continue;
		const Pieces &pieces = it->second;
		CoreTime &time = is_steady ? core.steady : core.recovering;
		time.seconds++;
		time.busy_s += core.charged_s / facts_.core_slowdown_of(node);
		time.further_pieces_s += steps.further_pieces_s;
		const int pulls = copies.takers_from(node) + (pieces.weights > 0 ? facts_.rates.max_providers : 0);
		time.due_s += work.always_share + asks_due_share(node, askers) + pulls * work.pull_asks_share +
			steps.without_pieces_s;
		time.due_s += is_steady ? steps.pieces_s
					: pieces.weights * work.weights_piece_taken_s +
				pieces.values * work.value_piece_taken_s + pieces.given * useful * work.piece_given_s;
		if (is_steady)
			continue;
		time.due_s += pieces.copied_values * work.value_ask_s;
		// Who gave which value is not known: all that were gained, by how much each node gave.
		if (copied_given > 0)
			time.due_s += copied_values * pieces.copied_given / copied_given *
				(work.value_ask_s + work.value_read_s);
	}
}

void CorePace::on_run_end()
{
	add_busiest_core(RecoveryPart::core_steady, &CoreUse::steady);
	add_largest_steady_share();
	add_busiest_core(RecoveryPart::core_recovery, &CoreUse::recovering);
}

// A node that has asked another one for a range instead may still get it from the first, and when it has all of an
// object, up to as many ranges as it asks for at once come for nothing.
double CorePace::late_ranges_s() const
{
	const RecoveryRates &rates = facts_.rates;
	const int ranges = rates.max_providers * StoredObjects::ranges_per_provider;
	return ranges * rates.range_bytes / rates.sent_per_byte / piece_bytes * rates.core_work.weights_piece_taken_s;
}

int CorePace::find_busiest(CoreTime CoreUse::*time, double (CoreTime::*measure)() const) const
{
	// Work counts when it is charged, not when it is done or due, so a short look can be off by what waits. Chosen
	// by hand.
	constexpr double min_core_seconds = 5;
	int busiest = no_node;
	double most = 0;
	for (const auto &[node, core] : core_uses_) {
		const CoreTime &of_node = core.*time;
		if (of_node.seconds < min_core_seconds)
			continue;
		if (busiest == no_node || (of_node.*measure)() > most) {
			most = (of_node.*measure)();
			busiest = node;
		}
	}
	return busiest;
}

void CorePace::add_busiest_core(RecoveryPart part, CoreTime CoreUse::*time)
{
	const int busiest = find_busiest(time, &CoreTime::beyond_due_share);
	if (busiest == no_node) {
		measured_.leave_unjudged(part, "no core was looked at for long enough");
		return;
	}
	const CoreTime &of_busiest = core_uses_[busiest].*time;
	measured_.add({ .part = part,
		.node = busiest,
		.shard = facts_.truth.current_shard(busiest),
		.ended_at_s = facts_.now_s(),
		.took_s = of_busiest.busy_s,
		.expected_s = of_busiest.due_s,
		.besides_s = late_ranges_s() });
}

void CorePace::add_largest_steady_share()
{
	// The rest of a core is for the kernel, the storage and the compute side. Chosen by hand.
	constexpr double max_share = 0.15;
	const int busiest = find_busiest(&CoreUse::steady, &CoreTime::share_of_one_token_steps);
	if (busiest == no_node)
		return;  // add_busiest_core has said so of the same seconds
	const CoreTime &of_busiest = core_uses_[busiest].steady;
	measured_.add({ .part = RecoveryPart::core_steady_share,
		.node = busiest,
		.shard = facts_.truth.current_shard(busiest),
		.ended_at_s = facts_.now_s(),
		.took_s = of_busiest.busy_s - of_busiest.further_pieces_s,
		.expected_s = max_share * of_busiest.seconds });
}

}  // namespace simulator
