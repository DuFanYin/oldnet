#include "simulator/oracle/oracle.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <optional>
#include <set>
#include <utility>

#include "protocol/base/bytes.h"
#include "protocol/base/graph.h"

using namespace protocol;

namespace simulator {

// With more false records than this, no further ones are looked for: the first ones say what is broken.
static constexpr size_t max_false_records = 20;

// ---- the start of a message

std::string Oracle::at_node(int node) const
{
	return std::format("at {:.3f} node {}", cluster.env.queue.now / 1e9, node);
}

std::string Oracle::at_node_on_request(int node) const
{
	return std::format(
		"{} (shard {}, request {})", at_node(node), process_of(node).node_record().shard, request_of(node));
}

// ---- after an input of a node

void Oracle::on_input_handled(int node, const NodeState &before)
{
	const SimulatedNode &simulated_node = cluster.nodes[(size_t)node];
	const RequestId &request = process_of(node).lane().request();
	const LaneRecord &lane_record = process_of(node).lane().record();
	const int32_t shard = process_of(node).node_record().shard;
	const bool has_restarted = std::exchange(incarnations_[node], simulated_node.device.incarnation) !=
		simulated_node.device.incarnation;
	const bool has_lost_log = std::exchange(lost_log_versions_[node], simulated_node.storage.lost_log_version) !=
		simulated_node.storage.lost_log_version;
	const bool is_same_request = request == before.request;

	check_one_kv_cache(node);
	if (request && is_same_request && !has_restarted)
		check_rollback(node, before);
	const bool is_another_step =
		lane_record.computing_step != before.lane_record.computing_step || !is_same_request;
	if (request && shard != no_shard && lane_record.computing_step != no_step && is_another_step)
		check_step_start(node);
	if (has_lost_log || lane_record != before.lane_record || !is_same_request) {
		// What was checked of the log stays checked, unless this may be another log or the storage lost values.
		const bool is_same_log = !has_lost_log && is_same_request && shard == before.shard;
		check_record(node, is_same_log ? before.lane_record.log_progress : LogProgress{});
	}
	if (request && lane_record.kv_cache_step > before.lane_record.kv_cache_step)
		record_last_token_time(node);
	// Only a move counts. A node that restarted is back on its home shard because of the fault.
	if (!has_restarted && before.shard != no_shard && shard != before.shard)
		check_shard_left(node, before.shard);
	pace.on_input_handled(node, lane_record.kv_cache_step != before.lane_record.kv_cache_step);
}

void Oracle::check_one_kv_cache(int node)
{
	const size_t kv_caches = cluster.nodes[(size_t)node].compute.kv_caches.size();
	if (kv_caches > 1)
		violated_rules.push_back(std::format("{}: {} KV caches on its compute side", at_node(node), kv_caches));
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

// What a step takes from other nodes: its input, its table rows and the sums of its all-reduces.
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

// Whether the log of the node's stage already holds everything the current step takes from other nodes. Only values
// that the log records count (is_logged), and there must be at least one.
bool Oracle::is_replayed_step(int node) const
{
	const Node &process = process_of(node);
	const RequestId &request = process.lane().request();
	const int32_t shard = process.node_record().shard;
	const Layout &layout = cluster.env.layout;
	const Log *log = process.logs().find(LogId{ request, layout.stage(shard) });
	if (!log)
		return false;
	const RequestSteps &steps = cluster.env.references.at(request_of(node)).steps;
	const StorageDiff loaded = cluster.nodes[(size_t)node].storage_diff_at_load();
	std::vector<ValueName> names = inputs_from_peers(
		graph.step_inputs_outputs(request, steps, shard, node, loaded, process.lane().record().computing_step));
	std::erase_if(names, [&](const ValueName &name) { return !is_logged(layout, shard, name); });
	return !names.empty() && std::ranges::all_of(names, [&](const ValueName &name) { return log->contains(name); });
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

// Checks that the node has what its record says it has: the request, its last token, the values of the current step,
// and the logged values. Only log steps after `already_checked` are checked. Earlier ones were checked when the record
// first covered them, and are checked again when the storage loses values (on_input_handled).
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
// provide it (Provider::answer_ask): from its memory or from its storage.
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
	const FakeStorage &storage = cluster.nodes[(size_t)node].storage;
	for (int stage = 0; stage < cluster.env.layout.G; stage++)
		if (storage.any_value(LogId{ request, stage }, name))
			return true;
	return storage.any_value(header_log_id(request), name) != nullptr;
}

// Checks that the storage has every value of this part of the stage's log, from step `from` to the step the record
// claims (LaneRecord::log_progress). A value being written counts. A value that is only in memory does not. The record
// claims no table rows of the log.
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
			if (part_of_name == part && !cluster.nodes[(size_t)node].storage.any_value(log, name))
				false_records.push_back(std::format("{} says it has {} in its log, and has not",
					at_node_on_request(node), name.str()));
		}
	}
}

// A record says nothing about the logs of other stages by themselves. So for each other stage, on the shard of the same
// rank, this checks the values of one step: the last one the node's own log covers.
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
		const int32_t shard = stage * layout.P + layout.rank(node_record.shard);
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
			if (partial_sum.stage_or_shard == node_record.shard)
				check_claim(node, partial_sum);
	}
	for (const ValueName &name : inputs_outputs.outputs)
		check_claim(node, name);
}

// ---- after an input: the shard it left

// The node moved off this shard. That is fine while another running node is on the shard. Otherwise the shard is empty,
// and only a failure may cause that.
void Oracle::check_shard_left(int node, int shard)
{
	const Node &process = process_of(node);
	Move move{ .confirmed_by = process.move_confirmed_by(),
		.confirmed_by_incarnation = {},
		.incarnation_number = cluster.nodes[(size_t)node].device.incarnation };
	const auto &records = process.membership().peer_records.records_by_node;
	if (const auto record = records.find(move.confirmed_by); record != records.end())
		move.confirmed_by_incarnation = record->second.record_stamp.incarnation;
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

// Whether a failure excuses this move, which left the shard without a node. A node leaves a shard on the word of
// another node that said it was on the shard (Node::move_confirmed_by). If that node is still up in the same process
// but not on the shard, it left too, on another node's word, and so on. A node in this chain that failed after its word
// excuses the move. Nothing excuses it if the chain ends in a node that gave no such word or never left, or runs in a
// circle.
bool Oracle::is_excused_by_failure(const Move &move, int shard) const
{
	const Move *current = &move;
	// Each node counts once, so N steps are enough, and a circle ends.
	for (int i = 0; i < cluster.env.layout.N && current && current->confirmed_by != no_node; i++) {
		const SimulatedDevice &speaker = cluster.nodes[(size_t)current->confirmed_by].device;
		const bool has_failed = speaker.power != Power::running || !speaker.node ||
			speaker.node->membership().peer_records.incarnation.nonce !=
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

// Counts a second in which the node could begin its next step and does not: its shard is loaded, its core is free, it
// computes no step, and its memory has the next step's input and table rows.
void Oracle::check_not_idle(int node)
{
	const SimulatedNode &simulated_node = cluster.nodes[(size_t)node];
	const int32_t shard = truth.loaded_shard(node);
	if (shard == no_shard || !simulated_node.device.is_core_free())
		return;
	const Lane &lane = process_of(node).lane();
	const LaneRecord &lane_record = lane.record();
	const bool computes =
		lane_record.computing_step != no_step || simulated_node.compute.steps.contains(lane.run_number());
	if (!lane.run() || !lane_record.has_request || lane_record.kv_cache_step == no_step || computes)
		return;
	const uint32_t request = request_of(node);
	const RequestSteps &steps = cluster.env.references.at(request).steps;
	const int32_t next = lane_record.kv_cache_step + 1;
	// A node that waits for its storage to write earlier steps is not idle.
	if (next >= steps.step_count() || lane.is_blocked_by_storage())
		return;
	// By what the storage held when the shard was loaded, as in the node's own steps.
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

double RecoveryBound::longest_s(const RequestSteps &steps, int32_t next, int32_t behind, int pulls) const
{
	const auto step_s = [&](int32_t step) { return steps.token_count(step) > 1 ? chunk_s : token_s; };
	next = std::clamp(next, 0, steps.step_count() - 1);
	double again_s = (stages - 1) * step_s(next);
	for (int32_t step = std::max(next - behind, 0); step <= next; step++)
		again_s += step_s(step);
	return detect_s + std::min(pulls, max_pulls) * pull_s + load_s + again_s;
}

bool Oracle::is_over(uint32_t request) const
{
	const Requester *requester = cluster.process_of_request(request);
	if (!requester)
		return false;
	if (requester->has_all_tokens() || !cluster.has_process(requester->id) || cluster.is_given_up(request))
		return true;
	if (!cluster.network.is_cut_off_for_good(requester->id))
		return false;
	const std::set<int> there = cluster.present_nodes();
	const int32_t last_produced_step = truth.last_produced_step(request, { there.begin(), there.end() });
	return last_produced_step == no_step || last_produced_step == cluster.env.references.at(request).last_step();
}

std::vector<Oracle::NodePosition> Oracle::positions_for(uint32_t request, const std::vector<int> &connected_nodes) const
{
	std::vector<NodePosition> positions((size_t)cluster.env.layout.N);
	for (int node : connected_nodes)
		positions[(size_t)node] = NodePosition{ .power_epoch = cluster.nodes[(size_t)node].device.power_epoch,
			.shard = truth.current_shard(node),
			.step = truth.kv_cache_step(node, request) };
	return positions;
}

// Whether the request lost something it stood on. Either a node failed or is no longer connected, and no other node on
// its shard is as far as it was, or one step less. (The nodes of a shard are often a step apart, so one step less is no
// loss.) Or a node moved, and its shard has no node now. (Moving is the protocol's own decision: only a shard left
// empty is a loss.)
bool Oracle::is_position_lost(const std::vector<NodePosition> &before, const std::vector<NodePosition> &now) const
{
	for (size_t node = 0; node < before.size(); node++) {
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

// Checks once a second whether each request should make progress, and for how long it has not. The count starts again
// only when the request makes progress or loses something it stood on. Nothing else excuses it: not a fault elsewhere,
// and not data that is still on its way.
void Oracle::on_second()
{
	for (int node = 0; node < cluster.env.layout.N; node++)
		if (cluster.is_running(node))
			check_not_idle(node);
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

// The pulls still to come: one for each node whose storage lacks its shard's weights, and one for each vacant shard.
int Oracle::pulls_to_come(const std::vector<int> &connected_nodes) const
{
	std::set<int> served;
	int missing_shards = 0;
	for (int node : connected_nodes) {
		const int shard = truth.current_shard(node);
		if (shard == no_shard)
			continue;
		served.insert(shard);
		missing_shards += !cluster.nodes[(size_t)node].storage.shards.contains(shard);
	}
	return missing_shards + cluster.env.layout.S - (int)served.size();
}

// Updates how far the request is and what it stands on. Starts its count again if it lost something or made progress.
void Oracle::update_progress(uint32_t request, const std::vector<int> &connected_nodes, WatchedRequest &watched) const
{
	Progress &progress = watched.progress;
	const size_t had = cluster.process_of_request(request)->tokens().tokens.size();
	std::vector<NodePosition> positions = positions_for(request, connected_nodes);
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

// Whether the request should make progress, given that these nodes can compute a request. If its last step is made, it
// should when its requester is connected to them, to get a further token. Before that, it must be its turn: it is the
// request to compute now (`to_compute`), or there is none yet (0). And the nodes must have it, or its requester must be
// connected to them.
bool Oracle::should_progress(
	uint32_t request, const std::vector<int> &connected_nodes, uint32_t to_compute, const Progress &progress) const
{
	const Requester &requester = *cluster.process_of_request(request);
	const bool has_requester = requester.has_started() && truth.is_connected_to(requester.id, connected_nodes);
	if (progress.last_produced_step == cluster.env.references.at(request).last_step())
		return has_requester;
	const bool is_in_turn = to_compute == 0 || to_compute == request;
	return is_in_turn && (has_requester || truth.is_known_to(request, connected_nodes));
}

// The last step of the shard furthest behind. Each shard counts by its most advanced node (before_first_step: that
// shard has no node, or no step).
int32_t Oracle::slowest_shard_step(const std::vector<NodePosition> &positions) const
{
	std::vector<int32_t> farthest((size_t)cluster.env.layout.S, before_first_step);  // by shard
	for (const NodePosition &position : positions)
		if (position.is_connected() && position.shard != no_shard)
			farthest[(size_t)position.shard] = std::max(farthest[(size_t)position.shard], position.step);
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
		cluster.env.queue.now / 1e9, request, progress.stalled_s, max_s,
		describe_stall(request, watched.positions, progress.last_produced_step)));
	cluster.env.record.write_note(stalled_requests.back());
	if (!cluster.env.record.verbose)
		return;
	// With --verbose, every node says what it waits for. The node that holds the request up is often another than
	// the one named above.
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

// What the request waits at after `last_step`, its last step made: the shard furthest behind, that shard's nodes, and
// what the most advanced of them waits for.
std::string Oracle::describe_stall(
	uint32_t request, const std::vector<NodePosition> &positions, int32_t last_step) const
{
	const Reference &reference = cluster.env.references.at(request);
	const std::string has = std::format("{} of {} tokens at its requester",
		cluster.process_of_request(request)->tokens().tokens.size(), reference.n_gen);
	if (last_step == reference.last_step())
		return "its last step is made, " + has;
	if (last_step == no_step)
		return "no node has it";

	// By shard: its most advanced node, the lowest of equals.
	std::vector<int> farthest_nodes((size_t)cluster.env.layout.S, no_node);
	for (size_t node = 0; node < positions.size(); node++) {
		if (!positions[node].is_connected() || positions[node].shard == no_shard)
			continue;
		int &best = farthest_nodes[(size_t)positions[node].shard];
		if (best == no_node || positions[node].step > positions[(size_t)best].step)
			best = (int)node;
	}
	// A shard with no node is behind all others.
	const auto step_of = [&](int node) { return node == no_node ? no_step - 1 : positions[(size_t)node].step; };
	const auto slowest = std::ranges::min_element(farthest_nodes, {}, step_of);
	const int slowest_shard = (int)(slowest - farthest_nodes.begin());
	const int slowest_node = *slowest;

	std::string nodes;
	for (size_t node = 0; node < positions.size(); node++)
		if (positions[node].is_connected() && positions[node].shard == slowest_shard)
			nodes += std::format(" {}:{}", node, describe_step(positions[node].step));
	return std::format(
		"step {} is not made, {}; the furthest behind, shard {}, by node the step its KV cache is after:{}{}",
		last_step + 1, has, slowest_shard, nodes.empty() ? " no node" : nodes,
		slowest_node == no_node ? "" : "; " + process_of(slowest_node).describe_waiting());
}

// A line for each unfinished request, then what each node waits for. The nodes are the connected ones, or all that run
// if there are none.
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

static void append_first(std::vector<std::string> &problems, const std::vector<std::string> &lines)
{
	constexpr size_t max_lines = 5;
	const size_t added_lines = std::min(lines.size(), max_lines);
	problems.insert(problems.end(), lines.begin(), lines.begin() + (ptrdiff_t)added_lines);
	if (lines.size() > max_lines)
		problems.push_back(std::format("... {} of them", lines.size()));
}

Oracle::Verdict Oracle::verify() const
{
	Verdict verdict;
	std::vector<std::string> &problems = verdict.problems;
	verdict.wrong_count = cluster.env.record.failed_checks.size();
	append_first(problems, cluster.env.record.failed_checks);
	append_first(problems, violated_rules);
	append_first(problems, false_records);
	append_first(problems, stalled_requests);
	append_first(problems, unexcused_rollbacks);
	append_first(problems, pace.find_slow_parts());
	if (idle_count > 0)
		problems.push_back(std::format("a node idle with its next step's inputs, {} times seen; the first {}",
			idle_count, first_idle));
	append_first(problems, describe_emptied_shards());
	// Every request must have come to its end, with the reference's tokens at its requester and in every storage.
	for (const auto &[request, reference] : cluster.env.references) {
		const Requester *requester = cluster.process_of_request(request);
		if (!requester || !requester->has_started()) {
			// A requester that went away before it asked is no problem.
			if (!requester || cluster.has_process(requester->id))
				problems.push_back(std::format("request {}: no requester started", request));
			continue;
		}
		if (!is_over(request))
			problems.push_back(std::format("request {}: no progress to its end: {} of {} tokens", request,
				requester->tokens().tokens.size(), reference.n_gen));
		verdict.wrong_count += check_requester_tokens(request, problems);
		check_node_tokens(request, problems);
	}
	problems.insert(problems.end(), cluster.over_memory_events.begin(), cluster.over_memory_events.end());
	return verdict;
}

std::vector<std::string> Oracle::describe_emptied_shards() const
{
	std::vector<std::string> lines;
	for (const EmptiedShard &emptied : emptied_shards)
		lines.push_back(std::format(
			"at {:.3f} node {} left shard {} on node {}'s word, and no node is on it; no node of the words it went by failed",
			emptied.at / 1e9, emptied.node, emptied.shard, emptied.confirmed_by));
	return lines;
}

// The reference's token at this index (nullopt: it has none there).
static std::optional<int32_t> token_at(const Reference &reference, int64_t place)
{
	if (place < 0 || place >= (int64_t)reference.tokens.size())
		return std::nullopt;
	return reference.tokens[(size_t)place];
}

// Reports the first of the requester's tokens that differs from the reference. Returns how many differ.
size_t Oracle::check_requester_tokens(uint32_t request, std::vector<std::string> &problems) const
{
	const std::vector<int32_t> &tokens = cluster.process_of_request(request)->tokens().tokens;
	size_t wrong_count = 0;
	for (size_t place = 0; place < tokens.size(); place++) {
		const std::optional<int32_t> expected = token_at(cluster.env.references.at(request), (int64_t)place);
		if (tokens[place] == expected)
			continue;
		if (wrong_count == 0)
			problems.push_back(std::format("request {}: the requester's token {} is {}, the reference's {}",
				request, place, tokens[place], expected.value_or(no_token)));
		wrong_count++;
	}
	return wrong_count;
}

void Oracle::check_node_tokens(uint32_t request, std::vector<std::string> &problems) const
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
				problems.push_back(std::format(
					"request {}: node {}'s token of step {} is {}, the reference's {}", request,
					simulated_node.device.id, name.step, token, expected.value_or(no_token)));
				break;
			}
		}
}

// NothingKeptOnceOver (spec/decisions/log-replay): once the requester has every token or asks its next request, every
// node that takes part must know that the request ended, and keep no KV cache, no log and no header of it. A request
// whose requester is gone or cut off for good is skipped: nobody can tell the nodes that it ended.
std::vector<std::string> Oracle::find_unreleased_state() const
{
	std::vector<std::string> lines;
	for (const auto &[request, reference] : cluster.env.references) {
		const Requester *requester = cluster.process_of_request(request);
		const bool has_ended = requester && (requester->has_all_tokens() || cluster.is_given_up(request));
		if (!has_ended || !cluster.is_part_of_group(requester->id))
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
	for (const auto &[run, kv_cache] : cluster.nodes[(size_t)node].compute.kv_caches)
		if (cluster.env.number_in_run(kv_cache.request) == request)
			lines.push_back(
				std::format("node {}'s compute side still holds request {}'s KV cache", node, request));
	if (truth.has_log(node, request))
		lines.push_back(std::format(
			"node {}'s storage still holds something of request {}, which ended", node, request));
	return lines;
}

}  // namespace simulator
