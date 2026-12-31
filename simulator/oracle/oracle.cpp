#include "simulator/oracle/oracle.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <optional>
#include <set>
#include <utility>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "protocol/base/bytes.h"
#include "protocol/base/graph.h"

using namespace protocol;

namespace simulator {

// With more than this, no further ones are looked for: the first ones say what is broken.
static constexpr size_t max_false_records = 20;

// ---- the start of a message

std::string Oracle::at_node(int node) const
{
	return std::format("at {:.3f} node {}", common::ns_to_s(cluster.env.queue.now.ns()), node);
}

std::string Oracle::at_node_on_request(int node) const
{
	return std::format(
		"{} (shard {}, request {})", at_node(node), process_of(node).node_record().shard, request_of(node));
}

// ---- after an input of a node

void Oracle::on_input_handled(int node, const NodeState &before)
{
	const SimulatedNode &simulated_node = cluster.nodes[node];
	const RequestId &request = process_of(node).lane().request();
	const LaneRecord &lane_record = process_of(node).lane().record();
	const int32_t shard = process_of(node).node_record().shard;
	const bool has_restarted = std::exchange(incarnations_[node], simulated_node.device.incarnation) !=
		simulated_node.device.incarnation;
	const bool has_lost_log = std::exchange(lost_log_versions_[node], simulated_node.storage.lost_log_version) !=
		simulated_node.storage.lost_log_version;
	const bool is_same_request = request == before.request;

	check_one_kv_cache(node);
	if (request && lane_record.kv_cache_step != before.lane_record.kv_cache_step) {
		check_kv_cache_within_log(node);
		const RequestRun *run = process_of(node).lane().run();
		installed_snapshot_count += run && lane_record.kv_cache_step >= 0 &&
			run->kv_cache().installed_step == lane_record.kv_cache_step;
	}
	if (request && is_same_request && !has_restarted)
		check_rollback(node, before);
	const bool computes = request && shard != no_shard && lane_record.computing_step != no_step;
	const bool is_another_step =
		lane_record.computing_step != before.lane_record.computing_step || !is_same_request;
	if (computes && is_another_step)
		check_step_start(node);
	const bool has_another_record = lane_record != before.lane_record || !is_same_request;
	if (has_another_record || has_lost_log) {
		const bool is_same_log = !has_lost_log && is_same_request && shard == before.shard;
		check_record(node, is_same_log ? before.lane_record.log_progress : LogProgress{});
	}
	if (request && lane_record.kv_cache_step > before.lane_record.kv_cache_step)
		record_last_token_time(node);
	// A node that restarted is back on its home shard because of the fault.
	if (!has_restarted && before.shard != no_shard && shard != before.shard)
		check_shard_left(node, before.shard);
	pace.on_input_handled(node, lane_record.kv_cache_step != before.lane_record.kv_cache_step);
}

void Oracle::check_one_kv_cache(int node)
{
	const size_t kv_caches = cluster.nodes[node].compute.kv_caches.size();
	if (kv_caches > 1)
		violated_rules.push_back(std::format("{}: {} KV caches on its compute side", at_node(node), kv_caches));
}

void Oracle::check_kv_cache_within_log(int node)
{
	const LaneRecord &lane_record = process_of(node).lane().record();
	const int32_t shard = process_of(node).node_record().shard;
	const int32_t step = lane_record.kv_cache_step;
	if (step < 0 || shard == no_shard || violated_rules.size() > max_false_records)
		return;
	const LogProgress &progress = lane_record.log_progress;
	const bool has_handoff = graph.has_handoff(cluster.env.layout.stage(shard));
	if (progress.shared_through < step || (has_handoff && progress.partial_sums_through < step))
		violated_rules.push_back(std::format(
			"{}: its KV cache includes step {}, and its log is whole through step {}, its partial sums through {}",
			at_node_on_request(node), step, progress.shared_through, progress.partial_sums_through));
}

void Oracle::check_rollback(int node, const NodeState &before)
{
	const int32_t step = process_of(node).lane().record().kv_cache_step;
	const int32_t step_before = before.lane_record.kv_cache_step;
	if (step_before < 0 || step >= step_before)
		return;
	kv_cache_rollback_count++;
	const bool has_moved = process_of(node).node_record().shard != before.shard;
	if (!has_moved)
		unexcused_rollbacks.push_back(
			std::format("{} gave up its KV cache of step {} for step {}, and it neither failed nor moved",
				at_node_on_request(node), step_before, step));
}

void Oracle::check_step_start(int node)
{
	replayed_step_count += is_replayed_step(node);
	const uint32_t request = request_of(node);
	if (truth.is_ended_on(node, request))
		violated_rules.push_back(
			std::format("{}: begins step {} of request {}, and its storage says that it ended",
				at_node(node), process_of(node).lane().record().computing_step, request));
}

static std::vector<ValueName> inputs_from_peers(const StepInputsOutputs &inputs_outputs)
{
	std::vector<ValueName> names;
	if (inputs_outputs.input)
		names.push_back(*inputs_outputs.input);
	if (inputs_outputs.table_rows)
		names.push_back(*inputs_outputs.table_rows);
	for (const Allreduce &allreduce : inputs_outputs.allreduces)
		names.push_back(allreduce.sum);
	return names;
}

// Only values that the log records count (is_logged), and there must be at least one.
bool Oracle::is_replayed_step(int node) const
{
	const Node &process = process_of(node);
	const RequestId &request = process.lane().request();
	const int32_t shard = process.node_record().shard;
	const RequestSteps &steps = cluster.env.references.at(request_of(node)).steps;
	const StorageDiff loaded = cluster.nodes[node].storage_diff_at_load();
	std::vector<ValueName> names = inputs_from_peers(
		graph.step_inputs_outputs(request, steps, shard, node, loaded, process.lane().record().computing_step));
	std::erase_if(names, [&](const ValueName &name) { return !is_logged(cluster.env.layout, shard, name); });
	return !names.empty() && std::ranges::all_of(names, [&](const ValueName &name) {
		return process.logs().find_log_with(name) != nullptr;
	});
}

void Oracle::record_last_token_time(int node)
{
	const uint32_t request = request_of(node);
	const bool is_on_last_stage = cluster.env.layout.is_last_stage(process_of(node).node_record().shard);
	if (is_on_last_stage &&
		process_of(node).lane().record().kv_cache_step == cluster.env.references.at(request).last_step())
		last_token_produced_at.emplace(request, cluster.env.queue.now);
}

// ---- after an input: what its record claims

// already_checked: log steps up to there were checked when the record first covered them.
void Oracle::check_record(int node, const LogProgress &already_checked)
{
	const Lane &lane = process_of(node).lane();
	const RequestId &request = lane.request();
	const LaneRecord &lane_record = lane.record();
	if (!request || false_records.size() > max_false_records)
		return;
	check_claim(node, request_name(request));
	// The first token comes from the last step of the prompt.
	const int32_t first_token = cluster.env.references.at(request_of(node)).steps.prompt_step_count() - 1;
	if (lane_record.first_missing_token_step > first_token)
		check_claim(node, token_name(request, lane_record.first_missing_token_step - 1));
	if (process_of(node).node_record().shard == no_shard)
		return;
	check_log(node, LogPart::shared, already_checked.shared_through + 1);
	check_log(node, LogPart::handoff_partial_sums, already_checked.partial_sums_through + 1);
	check_values_of_other_stages(node);
	if (lane_record.computing_step != no_step)
		check_values_of_step(node);
}

// If the record says that the node holds this value (Graph::holds, the rule every node uses), the node must be able to
// provide it from its memory or from its storage.
void Oracle::check_claim(int node, const ValueName &name)
{
	const Node &process = process_of(node);
	if (!graph.holds(node, process.node_record(), process.lane().record(), name) ||
		process.lane().is_in_memory(name) || is_in_any_log(node, name))
		return;
	false_records.push_back(std::format("{} says it has {}, and has not", at_node_on_request(node), name.str()));
}

bool Oracle::is_in_any_log(int node, const ValueName &name) const
{
	const RequestId &request = process_of(node).lane().request();
	const FakeStorage &storage = cluster.nodes[node].storage;
	for (int stage = 0; stage < cluster.env.layout.G; stage++)
		if (storage.any_value(LogId{ request, stage }, name))
			return true;
	return storage.any_value(header_log_id(request), name) != nullptr;
}

// The storage must have every value of this part of the stage's log, written or being written, from step `from` to the
// step the record claims (LaneRecord::log_progress), in any of the request's logs. The record claims no table rows.
void Oracle::check_log(int node, LogPart part, int32_t from)
{
	if (false_records.size() > max_false_records)
		return;
	const Node &process = process_of(node);
	const RequestId &request = process.lane().request();
	const NodeRecord &node_record = process.node_record();
	const RequestSteps &steps = cluster.env.references.at(request_of(node)).steps;
	const LogId log{ request, cluster.env.layout.stage(node_record.shard) };
	const LogProgress &log_progress = process.lane().record().log_progress;
	const int32_t through = std::min(
		part == LogPart::handoff_partial_sums ? log_progress.partial_sums_through : log_progress.shared_through,
		steps.step_count() - 1);
	for (int32_t step = std::max(from, 0); step <= through; step++) {
		const StepInputsOutputs inputs_outputs = graph.step_inputs_outputs(
			request, steps, node_record.shard, node, node_record.storage_diff, step);
		for (const ValueName &name : logged_values(cluster.env.layout, node_record.shard, inputs_outputs)) {
			if (name.kind == ValueKind::table_rows)
				continue;
			const LogPart part_of_name =
				name.kind == ValueKind::partial_sum ? LogPart::handoff_partial_sums : LogPart::shared;
			if (part_of_name == part && !cluster.nodes[node].storage.any_value(log, name) &&
				!is_in_any_log(node, name))
				false_records.push_back(std::format("{} says it has {} in its logs, and has not",
					at_node_on_request(node), name.str()));
		}
	}
}

// For each other stage, on the shard of the same rank: the values of one step, the last one that the node's own log
// covers.
void Oracle::check_values_of_other_stages(int node)
{
	const Node &process = process_of(node);
	const RequestId &request = process.lane().request();
	const NodeRecord &node_record = process.node_record();
	const RequestSteps &steps = cluster.env.references.at(request_of(node)).steps;
	const Layout &layout = cluster.env.layout;
	const int32_t step = process.lane().record().log_progress.shared_through;
	if (step < 0 || step >= steps.step_count())
		return;
	for (int stage = 0; stage < layout.G; stage++) {
		if (stage == layout.stage(node_record.shard))
			continue;
		const int32_t shard = layout.shard(stage, layout.rank(node_record.shard));
		for (const ValueName &name : logged_values(layout, shard,
			     graph.step_inputs_outputs(request, steps, shard, node, node_record.storage_diff, step)))
			check_claim(node, name);
	}
}

void Oracle::check_values_of_step(int node)
{
	const Node &process = process_of(node);
	const RequestId &request = process.lane().request();
	const NodeRecord &node_record = process.node_record();
	const RequestSteps &steps = cluster.env.references.at(request_of(node)).steps;
	const StepInputsOutputs inputs_outputs = graph.step_inputs_outputs(request, steps, node_record.shard, node,
		node_record.storage_diff, process.lane().record().computing_step);
	for (const Allreduce &allreduce : inputs_outputs.allreduces) {
		check_claim(node, allreduce.sum);
		for (const ValueName &partial_sum : allreduce.partial_sums)
			if (partial_sum.shard() == node_record.shard)
				check_claim(node, partial_sum);
	}
	for (const ValueName &name : inputs_outputs.outputs)
		check_claim(node, name);
}

// ---- after an input: the shard it left

void Oracle::check_shard_left(int node, int shard)
{
	const Node &process = process_of(node);
	Move move{ .confirmed_by = process.move_confirmed_by(),
		.confirmed_by_incarnation = {},
		.incarnation_number = cluster.nodes[node].device.incarnation };
	if (const PeerRecord *record = process.membership().peer_records().find_record(move.confirmed_by))
		move.confirmed_by_incarnation = record->record_stamp.incarnation;
	moves_[{ node, shard }] = move;
	if (!is_any_node_on(shard, node) && !is_excused_by_failure(move, shard))
		emptied_shards.push_back(EmptiedShard{
			.at = cluster.env.queue.now, .node = node, .shard = shard, .confirmed_by = move.confirmed_by });
}

bool Oracle::is_any_node_on(int shard, int except) const
{
	for (int node = 0; node < cluster.env.layout.N; node++)
		if (node != except && cluster.is_running(node) && truth.current_shard(node) == shard)
			return true;
	return false;
}

// A node leaves a shard on the word of another node that said it was on the shard (Node::move_confirmed_by). If that
// node is still up in the same process but not on the shard, it left too, on another node's word, and so on. A node in
// this chain that failed after its word excuses the move. Nothing does if the chain ends without one, or runs in a
// circle.
bool Oracle::is_excused_by_failure(const Move &move, int shard) const
{
	const Move *current = &move;
	// N steps are enough for every node, and end a circle.
	for (int i = 0; i < cluster.env.layout.N && current && current->confirmed_by != no_node; i++) {
		const SimulatedDevice &speaker = cluster.nodes[current->confirmed_by].device;
		const bool has_failed = speaker.power != Power::running || !speaker.node ||
			speaker.node->membership().peer_records().incarnation().nonce !=
				current->confirmed_by_incarnation.nonce;
		if (has_failed)
			return true;
		const auto its_move = moves_.find({ current->confirmed_by, shard });
		const bool has_left =
			its_move != moves_.end() && its_move->second.incarnation_number == speaker.incarnation;
		current = has_left ? &its_move->second : nullptr;
	}
	return false;
}

// ---- every second: idle nodes

// The node could begin its next step and does not: its shard is loaded, its core is free, it computes no step, and its
// memory has the next step's input and table rows. A node that loads a snapshot is not idle.
void Oracle::check_not_idle(int node)
{
	const SimulatedNode &simulated_node = cluster.nodes[node];
	const int32_t shard = truth.loaded_shard(node);
	if (shard == no_shard || !simulated_node.device.is_core_free())
		return;
	const Lane &lane = process_of(node).lane();
	const LaneRecord &lane_record = lane.record();
	const bool has_kv_cache = lane.run() && lane_record.has_request && lane_record.kv_cache_step != no_step;
	const bool computes = lane_record.computing_step != no_step ||
		simulated_node.compute.steps.contains(lane.run_number()) ||
		(lane.run() && lane.run()->kv_cache().installing_step());
	if (!has_kv_cache || computes)
		return;
	const uint32_t request = request_of(node);
	const RequestSteps &steps = cluster.env.references.at(request).steps;
	const int32_t next = lane_record.kv_cache_step + 1;
	if (next >= steps.step_count() || lane.is_blocked_by_storage())
		return;
	const StepInputsOutputs inputs_outputs = graph.step_inputs_outputs(
		lane.request(), steps, shard, node, simulated_node.storage_diff_at_load(), next);
	const auto is_here = [&](const std::optional<ValueName> &name) { return !name || lane.is_in_memory(*name); };
	if (!is_here(inputs_outputs.input) || !is_here(inputs_outputs.table_rows))
		return;
	if (idle_count == 0)
		first_idle = std::format("{} (shard {}): request {} step {}; {}", at_node(node), shard, request, next,
			process_of(node).describe_waiting());
	idle_count++;
}

// ---- every second: requests that stand still

bool Oracle::is_over(uint32_t request) const
{
	const Requester *requester = cluster.process_of_request(request);
	if (!requester)
		return false;
	if (requester->has_all_tokens() || !cluster.has_process(requester->id()) || cluster.is_given_up(request))
		return true;
	if (!cluster.network.is_cut_off_for_good(requester->id()))
		return false;
	const std::set<int> there = cluster.present_nodes();
	const int32_t last_produced_step = truth.last_produced_step(request, { there.begin(), there.end() });
	return last_produced_step == no_step || last_produced_step == cluster.env.references.at(request).last_step();
}

IndexedVector<Oracle::NodePosition> Oracle::positions_for(
	uint32_t request, const std::vector<int> &connected_nodes) const
{
	IndexedVector<NodePosition> positions(cluster.env.layout.N);
	for (int node : connected_nodes)
		positions[node] = NodePosition{ .power_epoch = cluster.nodes[node].device.power_epoch,
			.shard = truth.current_shard(node),
			.step = truth.kv_cache_step(node, request) };
	return positions;
}

// The request lost something it stood on: a node failed or is no longer connected, and no other node on its shard is as
// far as it was, or one step less (the nodes of a shard are often a step apart); or a node moved, and its shard has no
// node now.
bool Oracle::is_position_lost(const IndexedVector<NodePosition> &before, const IndexedVector<NodePosition> &now) const
{
	for (int node = 0; node < before.size(); node++) {
		const NodePosition &previous = before[node];
		const bool is_gone_or_restarted = now[node].power_epoch != previous.power_epoch;
		const bool has_moved = now[node].shard != previous.shard;
		if (!previous.is_connected() || (!is_gone_or_restarted && !has_moved))
			continue;
		const auto stands_for_it = [&](const NodePosition &other) {
			const bool is_on_its_shard = other.is_connected() && other.shard == previous.shard;
			return is_on_its_shard && (!is_gone_or_restarted || other.step >= previous.step - 1);
		};
		if (std::ranges::none_of(now, stands_for_it))
			return true;
	}
	return false;
}

// A request's count of seconds without progress starts again only when it makes progress or loses something it stood
// on. Nothing else excuses it: not a fault elsewhere, and not data that is still on its way.
// Whether the node asked could give the value to the one that asks, at once. Both run and reach each other. The node
// asked has the value in its memory or its storage, or produces it when asked, and has nothing of it left to send to
// this asker: no piece queued, no read or computation under way.
bool Oracle::can_be_given_now(int node, int asked_node, const ValueName &name, Priority priority) const
{
	if (!cluster.env.layout.is_node(asked_node) || !cluster.is_running(asked_node))
		return false;
	if (!cluster.network.can_reach(node, asked_node) || !cluster.network.can_reach(asked_node, node))
		return false;
	const Node &holder = process_of(asked_node);
	return holder.can_give(name, priority) && !holder.owes(node, name);
}

// Whether the node that a fetch asked last is still one that its asker has reason to ask for the value: one of the
// value's candidates as the asker has them now, one whose record shows the value, or the one that said it holds the
// value and has not restarted since. A node that restarted and went home to another shard is none of these, though
// the log of the shard it left is still in its storage: it does not say so, and nobody is to ask it.
static bool is_still_to_ask(
	const Node &asker, const FetchState &fetch, const MissingValue &missing_value, int asked_node, Time now)
{
	const Holders &holders = asker.fetcher().holders();
	const bool said_it_holds = fetch.known_holder() == asked_node &&
		fetch.known_holder_incarnation() == asker.membership().peer_records().last_incarnation(asked_node);
	return said_it_holds || holders.holds(asked_node, missing_value.name, now) ||
		std::ranges::contains(holders.all_candidates(missing_value), asked_node);
}

// A node keeps asking for what it lacks. Of the node that it asked for a value last it wants an answer again after a
// retry interval, and of one that it takes for silent after a refresh interval at the latest (PeerRecords): so,
// whatever is lost on the way, something that wants an answer leaves for that node at least that often. A node that
// has sent it nothing of the kind for longer, while all that time it was to ask and that node could give the value at
// once (can_be_given_now), is reported, once for each value. How soon the value then comes is not judged here:
// datagrams may be lost.
//
// The node is not to ask, by a rule, for a value that waits for a provider slot, which its own downlink gives; for a
// sum that it adds up itself while the partial sums are on their way, which are looked at each for itself; of a node
// that it takes to have failed, which it asks again once it hears that node; and of the node it asked last once that
// is no longer one to ask (is_still_to_ask). All of this is looked at once a second, so the time counts from the
// first second at which the node was seen to be able to ask and be given, and begins anew when at a second it was
// not, or did not run: after an outage or a stop, however long, it has that time again. So a wait shorter than two
// seconds is not seen, and one of three seconds always is.
void Oracle::check_no_idle_wait(int node)
{
	const Node &process = process_of(node);
	const Time now = cluster.nodes[node].device.local_time();  // the node's own clock, which its times are of
	const Duration longest = process.env.timing.refresh_interval + process.env.retry_interval();
	IdleWaits &seen = idle_since_[node];
	if (seen.power_epoch != cluster.nodes[node].device.power_epoch)
		seen = IdleWaits{ .power_epoch = cluster.nodes[node].device.power_epoch, .since = {} };
	std::map<ValueName, Time> since;
	for (LocalPlace local_place : { LocalPlace::stored_objects, LocalPlace::logs, LocalPlace::run }) {
		const FetchTable *table = process.fetcher().find_table(local_place);
		if (!table)
			continue;
		for (const auto &[name, fetch] : table->all()) {
			const int asked_node = fetch.asked_node();
			if (asked_node == no_node || fetch.waits_for_slot())
				continue;
			const MissingValue &missing_value = table->missing_value(fetch);
			if (missing_value.can_be_summed_here && table->are_partial_sums_expected(fetch))
				continue;
			if (process.membership().liveness().is_failed(asked_node, now) ||
				!can_be_given_now(node, asked_node, name, fetch.priority()) ||
				!is_still_to_ask(process, fetch, missing_value, asked_node, now))
				continue;
			const auto seen_before = seen.since.find(name);
			const Time seen_since = seen_before != seen.since.end() ? seen_before->second : now;
			since.emplace(name, seen_since);
			// The latest datagram to that node that wanted an answer, whether or not it named the value.
			// Its stamp may be a few ns ahead of the clock, as no two stamps of a node are the same.
			const PeerRecord *peer = process.membership().peer_records().find_record(asked_node);
			const Time last_asked_at =
				std::max({ seen_since, fetch.last_asked_at(), peer ? peer->ask.last_stamp : Time() });
			if (now <= last_asked_at + longest || !reported_waits_.insert({ node, name }).second)
				continue;
			idle_waits.push_back(std::format(
				"{}: it lacks {} and has asked node {} for nothing in {:.1f} s, {:.2f} s at the most, while "
				"that node, which it asked for the value last, could give it at once all that time; {}",
				at_node(node), name.str(), asked_node, common::ns_to_s((now - last_asked_at).ns()),
				common::ns_to_s(longest.ns()), process.describe_waiting()));
		}
	}
	seen.since = std::move(since);
}

void Oracle::on_second()
{
	for (int node = 0; node < cluster.env.layout.N; node++)
		if (cluster.is_running(node)) {
			check_not_idle(node);
			check_no_idle_wait(node);
		} else
			idle_since_.erase(node);
	const std::vector<int> connected_nodes = truth.connected_nodes();
	const bool feasible =
		!connected_nodes.empty() && cluster.is_feasible({ connected_nodes.begin(), connected_nodes.end() });
	const uint32_t to_compute = truth.request_to_compute(connected_nodes);
	const int pulls = pulls_to_come(connected_nodes);
	std::set<uint32_t> requests_to_progress;
	for (const auto &[request, reference] : cluster.env.references) {
		if (is_over(request)) {
			watched_requests_.erase(request);
			continue;
		}
		WatchedRequest &watched = watched_requests_[request];
		update_progress(request, connected_nodes, watched);
		if (!feasible || !should_progress(request, connected_nodes, to_compute, watched.progress))
			continue;
		requests_to_progress.insert(request);
		add_stalled_second(watched, pulls);
		check_not_stalled(request, watched);
	}
	pace.on_second(connected_nodes, feasible, requests_to_progress);
}

// One for each node whose storage lacks its shard's weights, and one for each vacant shard.
int Oracle::pulls_to_come(const std::vector<int> &connected_nodes) const
{
	std::set<int> served;
	int missing_shards = 0;
	for (int node : connected_nodes) {
		const int shard = truth.current_shard(node);
		if (shard == no_shard)
			continue;
		served.insert(shard);
		missing_shards += !cluster.nodes[node].storage.shards.contains(shard);
	}
	return missing_shards + cluster.env.layout.S - common::narrow<int>(served.size());
}

void Oracle::update_progress(uint32_t request, const std::vector<int> &connected_nodes, WatchedRequest &watched) const
{
	Progress &progress = watched.progress;
	const int had = cluster.process_of_request(request)->tokens().tokens.size();
	IndexedVector<NodePosition> positions = positions_for(request, connected_nodes);
	if (!progress.has_started || is_position_lost(watched.positions, positions))
		progress = Progress{ .has_started = true,
			.last_produced_step = truth.last_step_replayable(request, connected_nodes),
			.token_count = had };
	watched.positions = std::move(positions);
	const int32_t last_step = truth.last_produced_step(request, connected_nodes);
	if (last_step > progress.last_produced_step || had > progress.token_count)
		progress = Progress{ .has_started = true,
			.last_produced_step = std::max(last_step, progress.last_produced_step),
			.token_count = had };
}

// These nodes can compute a request. If its last step is made, it should when its requester is connected to them, to
// get a further token. Before that, it must be its turn: it is the request to compute now (`to_compute`), or there is
// none yet (0). And the nodes must have it, or its requester must be connected to them.
bool Oracle::should_progress(
	uint32_t request, const std::vector<int> &connected_nodes, uint32_t to_compute, const Progress &progress) const
{
	const Requester &requester = *cluster.process_of_request(request);
	const bool has_requester = requester.has_started() && truth.is_connected_to(requester.id(), connected_nodes);
	if (progress.last_produced_step == cluster.env.references.at(request).last_step())
		return has_requester;
	const bool is_in_turn = to_compute == 0 || to_compute == request;
	return is_in_turn && (has_requester || truth.is_known_to(request, connected_nodes));
}

// Each shard counts by its most advanced node (before_first_step: some shard has no node, or no step).
int32_t Oracle::slowest_shard_step(const IndexedVector<NodePosition> &positions) const
{
	IndexedVector<int32_t> farthest(cluster.env.layout.S, before_first_step);  // by shard
	for (const NodePosition &position : positions)
		if (position.is_connected() && position.shard != no_shard)
			farthest[position.shard] = std::max(farthest[position.shard], position.step);
	return std::ranges::min(farthest);
}

void Oracle::add_stalled_second(WatchedRequest &watched, int pulls) const
{
	Progress &progress = watched.progress;
	progress.stalled_s++;
	progress.max_steps_behind = std::max(progress.max_steps_behind,
		std::max(progress.last_produced_step, before_first_step) - slowest_shard_step(watched.positions));
	progress.max_pulls = std::max(progress.max_pulls, pulls);
}

void Oracle::check_not_stalled(uint32_t request, WatchedRequest &watched)
{
	Progress &progress = watched.progress;
	const double max_s = recovery_bound.longest_s(cluster.env.references.at(request).steps,
		progress.last_produced_step + 1, progress.max_steps_behind, progress.max_pulls);
	max_stall_share = std::max(max_stall_share, progress.stalled_s / max_s);
	if (progress.is_reported || progress.stalled_s <= max_s)
		return;
	progress.is_reported = true;
	stalled_requests.push_back(std::format(
		"at {:.3f} request {}: it stands still for {:.0f} s, a recovery takes {:.0f} s at the most; {}",
		common::ns_to_s(cluster.env.queue.now.ns()), request, progress.stalled_s, max_s,
		describe_stall(request, watched.positions, progress.last_produced_step)));
	cluster.env.record.write_note(stalled_requests.back());
	if (!cluster.env.record.verbose)
		return;
	// The node that holds the request up is often another than the one named above.
	for (const SimulatedNode &simulated_node : cluster.nodes)
		if (simulated_node.device.node)
			cluster.env.record.write_note("  " + simulated_node.device.node->describe_waiting());
}

// ---- where a request waits

static std::string describe_step(int32_t step)
{
	if (step == no_step)
		return "not loaded";
	if (step == before_first_step)
		return "none";
	return std::to_string(step);
}

// last_step: the last one made. It names the shard furthest behind, that shard's nodes, and what the most advanced of
// them waits for.
std::string Oracle::describe_stall(
	uint32_t request, const IndexedVector<NodePosition> &positions, int32_t last_step) const
{
	const Reference &reference = cluster.env.references.at(request);
	const std::string has = std::format("{} of {} tokens at its requester",
		cluster.process_of_request(request)->tokens().tokens.size(), reference.n_gen);
	if (last_step == reference.last_step())
		return "its last step is made, " + has;
	if (last_step == no_step)
		return "no node has it";

	// By shard: its most advanced node, the lowest of equals.
	IndexedVector<int> farthest_nodes(cluster.env.layout.S, no_node);
	for (int node = 0; node < positions.size(); node++) {
		if (!positions[node].is_connected() || positions[node].shard == no_shard)
			continue;
		int &best = farthest_nodes[positions[node].shard];
		if (best == no_node || positions[node].step > positions[best].step)
			best = node;
	}
	// A shard with no node is behind all others.
	const auto step_of = [&](int node) { return node == no_node ? no_step - 1 : positions[node].step; };
	const auto slowest = std::ranges::min_element(farthest_nodes, {}, step_of);
	const int slowest_shard = common::narrow<int>(slowest - farthest_nodes.begin());
	const int slowest_node = *slowest;

	std::string nodes;
	for (int node = 0; node < positions.size(); node++)
		if (positions[node].is_connected() && positions[node].shard == slowest_shard)
			nodes += std::format(" {}:{}", node, describe_step(positions[node].step));
	return std::format(
		"step {} is not made, {}; the furthest behind, shard {}, by node the step its KV cache is after:{}{}",
		last_step + 1, has, slowest_shard, nodes.empty() ? " no node" : nodes,
		slowest_node == no_node ? "" : "; " + process_of(slowest_node).describe_waiting());
}

// The nodes are the connected ones, or all that run if there are none.
std::vector<std::string> Oracle::describe_waiting(size_t max_nodes) const
{
	std::vector<int> nodes = truth.connected_nodes();
	if (nodes.empty())
		for (int node = 0; node < cluster.env.layout.N; node++)
			if (cluster.is_running(node))
				nodes.push_back(node);
	std::vector<std::string> lines;
	for (const auto &[request, reference] : cluster.env.references) {
		const Requester *requester = cluster.process_of_request(request);
		if (!requester || !requester->has_started() || is_over(request))
			continue;
		const int32_t last_step = truth.last_step_replayable(request, nodes);
		lines.push_back(std::format(
			"request {}: {}", request, describe_stall(request, positions_for(request, nodes), last_step)));
	}
	if (lines.empty())
		return lines;
	for (int node : nodes)
		if (lines.size() < max_nodes + cluster.env.references.size())
			lines.push_back("  " + process_of(node).describe_waiting());
	return lines;
}

// ---- at the end

static void append_first(std::vector<Problem> &problems, const char *kind, const std::vector<std::string> &lines)
{
	constexpr size_t max_lines = 5;
	for (size_t index = 0; index < std::min(lines.size(), max_lines); index++)
		problems.push_back({ kind, lines[index] });
	if (lines.size() > max_lines)
		problems.push_back({ kind, std::format("... {} of them", lines.size()) });
}

Oracle::Verdict Oracle::verify() const
{
	Verdict verdict;
	std::vector<Problem> &problems = verdict.problems;
	verdict.wrong_count = cluster.env.record.failed_checks.size();
	append_first(problems, "wrong", cluster.env.record.failed_checks);
	append_first(problems, "rule", violated_rules);
	append_first(problems, "record", false_records);
	append_first(problems, "stall", stalled_requests);
	append_first(problems, "rollback", unexcused_rollbacks);
	append_first(problems, "slow", pace.find_parts_over_bound());
	append_first(problems, "wait", idle_waits);
	if (idle_count > 0)
		problems.push_back({ "idle",
			std::format("a node idle with its next step's inputs, {} times seen; the first {}", idle_count,
				first_idle) });
	append_first(problems, "emptied", describe_emptied_shards());
	for (const auto &[request, reference] : cluster.env.references) {
		const Requester *requester = cluster.process_of_request(request);
		if (!requester || !requester->has_started()) {
			// A requester that went away before it asked is no problem.
			if (!requester || cluster.has_process(requester->id()))
				problems.push_back(
					{ "no-requester", std::format("request {}: no requester started", request) });
			continue;
		}
		if (!is_over(request))
			problems.push_back({ "unfinished",
				std::format("request {}: no progress to its end: {} of {} tokens", request,
					requester->tokens().tokens.size(), reference.n_gen) });
		verdict.wrong_count += check_requester_tokens(request, problems);
		check_node_tokens(request, problems);
	}
	for (const std::string &line : cluster.over_memory_events)
		problems.push_back({ "memory", line });
	return verdict;
}

std::vector<std::string> Oracle::describe_emptied_shards() const
{
	std::vector<std::string> lines;
	for (const EmptiedShard &emptied : emptied_shards)
		lines.push_back(std::format(
			"at {:.3f} node {} left shard {} on node {}'s word, and no node is on it; no node of the words it went by failed",
			common::ns_to_s(emptied.at.ns()), emptied.node, emptied.shard, emptied.confirmed_by));
	return lines;
}

// nullopt: the reference has no token there.
static std::optional<int32_t> token_at(const Reference &reference, int place)
{
	return reference.tokens.has(place) ? std::optional(reference.tokens[place]) : std::nullopt;
}

// Reports the first of the requester's tokens that differs from the reference. Returns how many differ.
size_t Oracle::check_requester_tokens(uint32_t request, std::vector<Problem> &problems) const
{
	const IndexedVector<int32_t> &tokens = cluster.process_of_request(request)->tokens().tokens;
	size_t wrong_count = 0;
	for (int place = 0; place < tokens.size(); place++) {
		const std::optional<int32_t> expected = token_at(cluster.env.references.at(request), place);
		if (tokens[place] == expected)
			continue;
		if (wrong_count == 0)
			problems.push_back({ "token",
				std::format("request {}: the requester's token {} is {}, the reference's {}", request,
					place, tokens[place], expected.value_or(no_token)) });
		wrong_count++;
	}
	return wrong_count;
}

void Oracle::check_node_tokens(uint32_t request, std::vector<Problem> &problems) const
{
	const Reference &reference = cluster.env.references.at(request);
	const auto is_its_header = [&](const LogId &log) {
		return is_header_log(log) && cluster.env.number_in_run(log.request) == request;
	};
	for (const SimulatedNode &simulated_node : cluster.nodes)
		for (const auto &[log, values] : simulated_node.storage.logs) {
			if (!is_its_header(log))
				continue;
			for (const auto &[name, bytes] : values) {
				if (name.kind != ValueKind::token)
					continue;
				const int32_t token = read_int(*bytes, 0);
				const std::optional<int32_t> expected =
					token_at(reference, name.step - (reference.steps.prompt_step_count() - 1));
				if (token == expected)
					continue;
				problems.push_back({ "log-token",
					std::format("request {}: node {}'s token of step {} is {}, the reference's {}",
						request, simulated_node.device.id, name.step, token,
						expected.value_or(no_token)) });
				break;
			}
		}
}

// NothingKeptOnceOver (spec/decisions/log-replay/LogReplay.tla): once the requester has every token or asks its next
// request, every node of the group must know that the request ended, and keep no KV cache, no log and no header of it.
// If the requester is gone or cut off, nobody can tell the nodes that it ended.
std::vector<std::string> Oracle::find_unreleased_state() const
{
	std::vector<std::string> lines;
	for (const auto &[request, reference] : cluster.env.references) {
		const Requester *requester = cluster.process_of_request(request);
		const bool has_ended = requester && (requester->has_all_tokens() || cluster.is_given_up(request));
		if (!has_ended || !cluster.is_part_of_group(requester->id()))
			continue;
		for (int node = 0; node < cluster.env.layout.N; node++)
			if (cluster.is_part_of_group(node))
				std::ranges::move(find_unreleased_state_on(node, request), std::back_inserter(lines));
	}
	constexpr size_t max_lines = 8;
	if (lines.size() > max_lines) {
		const size_t more = lines.size() - max_lines;
		lines.resize(max_lines);
		lines.push_back(std::format("... {} more", more));
	}
	return lines;
}

std::vector<std::string> Oracle::find_unreleased_state_on(int node, uint32_t request) const
{
	std::vector<std::string> lines;
	if (truth.is_open_on(node, request))
		lines.push_back(std::format("node {} does not know that request {} ended", node, request));
	for (const auto &[run, kv_cache] : cluster.nodes[node].compute.kv_caches)
		if (cluster.env.number_in_run(kv_cache.request) == request)
			lines.push_back(
				std::format("node {}'s compute side still holds request {}'s KV cache", node, request));
	if (truth.has_log(node, request))
		lines.push_back(std::format(
			"node {}'s storage still holds something of request {}, which ended", node, request));
	return lines;
}

}  // namespace simulator
