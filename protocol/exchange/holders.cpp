#include "protocol/exchange/holders.h"

#include <algorithm>
#include <array>
#include <climits>
#include <format>
#include <map>
#include <utility>

#include "protocol/membership/candidate_choice.h"

namespace protocol {

Holders::Holders(const Env &env, const Verifier &verify, const PeerRecords &peer_records, const Placement &placement,
	const HostedShard &hosted_shard)
	: env_(env),
	  verify_(verify),
	  peer_records_(peer_records),
	  placement_(placement),
	  hosted_shard_(hosted_shard),
	  log_progress_(env.layout.G, 0)
{
}

// ---- the lane's request

void Holders::switch_request(const RequestId *request)
{
	request_id_ = request ? *request : RequestId{};
	log_progress_ = PeerLogProgress(env_.layout.G, request ? env_.layout.N : 0);
	request_holder_ = no_node;
	has_read_all_ = false;
}

std::vector<int32_t> Holders::update_nodes(const std::vector<int32_t> &changed_nodes, uint64_t now)
{
	std::vector<int32_t> nodes = changed_nodes;
	if (!has_read_all_) {
		has_read_all_ = true;
		nodes.clear();
		for (const auto &[node, peer] : peer_records_.records_by_node)
			nodes.push_back(node);
	}
	for (int32_t node : nodes) {
		update_progress_of(log_progress_, node, now);
		const PeerRecord *peer = find_record_of_request(node);
		if (peer && peer->lane.record.has_request && is_other_node(node))
			request_holder_ = node;
	}
	verify_.check([&] {
		PeerLogProgress rebuilt(env_.layout.G, env_.layout.N);
		for (const auto &[node, peer] : peer_records_.records_by_node)
			update_progress_of(rebuilt, node, now);
		return rebuilt == log_progress_;
	}, "the index of the nodes' log progress differs from one rebuilt from their records");
	return nodes;
}

// This must read the same record, and the log of the same stage, as holds() does (Graph::log_stage): the two must agree
// on which nodes hold a step's values.
void Holders::update_progress_of(PeerLogProgress &log_progress, int32_t node, uint64_t now) const
{
	if (!is_other_node(node))
		return;
	const PeerRecord *peer = peer_records_.find_fresh_and_responsive(node, now);
	const LaneRecord *lane_record = peer ? find_lane_record(*peer, request_id_, now) : nullptr;
	const int stage = lane_record ? env_.graph.log_stage(peer->node_record) : no_stage;
	log_progress.set_progress(node, stage, stage != no_stage ? lane_record->log_progress.shared_through : no_step);
}

const PeerRecord *Holders::find_record_of_request(int32_t node) const
{
	const auto found = peer_records_.records_by_node.find(node);
	if (found == peer_records_.records_by_node.end() || found->second.lane.request != request_id_)
		return nullptr;
	return &found->second;
}

// ---- one node and one value

bool Holders::should_probe(int32_t node, uint64_t now) const
{
	return !peer_records_.find_fresh_and_responsive(node, now) && peer_records_.is_ask_due(node, now);
}

bool Holders::is_counterpart_silent(const FetchState &fetch, uint64_t now) const
{
	return fetch.is_ask_left_with_counterpart() &&
		!peer_records_.find_fresh_and_responsive(fetch.asked_node(), now) &&
		!peer_records_.is_unresponsive(fetch.asked_node(), now);
}

bool Holders::holds(int32_t endpoint, const ValueName &name, uint64_t now) const
{
	const PeerRecord *peer =
		has_address(endpoint) ? peer_records_.find_fresh_and_responsive(endpoint, now) : nullptr;
	return peer && holds(endpoint, *peer, name, now);
}

// A value of no request (weights, tables) is judged by what the node says of itself alone.
bool Holders::holds(int32_t endpoint, const PeerRecord &peer, const ValueName &name, uint64_t now) const
{
	if (env_.layout.is_requester(endpoint)) {
		if (peer.lane.request != name.request || !is_request_or_token(name))
			return false;
		return name.kind == ValueKind::request || name.step < peer.lane.record.first_missing_token_step;
	}
	const LaneRecord *lane_record = name.request ? find_lane_record(peer, name.request, now) : &not_started_record;
	return lane_record && env_.graph.holds(endpoint, peer.node_record, *lane_record, name);
}

const LaneRecord *Holders::find_lane_record(const PeerRecord &peer, const RequestId &request, uint64_t now) const
{
	return peer_records_.is_fresh(peer, now) && peer.lane.request == request ? &peer.lane.record : nullptr;
}

bool Holders::can_provide(int32_t endpoint, const MissingValue &missing_value, const FetchState &fetch,
	const ProviderSlots &slots, uint64_t now) const
{
	return !fetch.is_skipped(endpoint) && has_slot_for(endpoint, missing_value, slots, now) &&
		holds(endpoint, missing_value.name, now);
}

bool Holders::can_known_holder_provide(
	const MissingValue &missing_value, const FetchState &fetch, const ProviderSlots &slots, uint64_t now) const
{
	const int32_t node = fetch.known_holder();
	if (!has_address(node) || fetch.is_skipped(node) || !has_slot_for(node, missing_value, slots, now))
		return false;
	return peer_records_.find_fresh_and_responsive(node, now) &&
		peer_records_.last_incarnation(node) == fetch.known_holder_incarnation();
}

bool Holders::has_slot_for(
	int32_t endpoint, const MissingValue &missing_value, const ProviderSlots &slots, uint64_t now) const
{
	return !needs_slot(missing_value) || slots.can_ask(endpoint, now);
}

// A failed node is asked for no value until it is heard to be alive again.
bool Holders::can_be_tried(int32_t endpoint, uint64_t now) const
{
	if (!has_address(endpoint))
		return false;
	if (env_.layout.is_node(endpoint) && placement_.is_failed(endpoint))
		return false;
	return !peer_records_.is_unresponsive(endpoint, now) || peer_records_.is_ask_due(endpoint, now);
}

// ---- this node's own position

int Holders::own_stage() const
{
	return hosted_shard_.current_shard() != no_shard ? env_.layout.stage(hosted_shard_.current_shard()) : no_stage;
}

// The nodes of the stage are counted shard by shard, on each shard its home nodes before its guests. This node counts
// at its home shard if that is in this stage, else at the shard it is on. On no shard, its id is used. Ids would not
// spread the askers of a shard: they are all equal modulo the number of shards.
uint32_t Holders::position_in_stage() const
{
	const int stage = own_stage();
	if (stage == no_stage)
		return (uint32_t)env_.id;
	const int32_t home = env_.layout.home_shard(env_.id);
	const int32_t listed_shard = env_.layout.stage(home) == stage ? home : hosted_shard_.current_shard();
	return placement_.count_listed_before(stage, listed_shard) +
		placement_.position_in_listed_nodes(listed_shard, env_.id);
}

uint32_t Holders::rotation_offset(const MissingValue &missing_value) const
{
	const bool one_of_several = missing_value.is_for_log || is_stored_object(missing_value.name);
	return position_in_stage() + (one_of_several ? (uint32_t)missing_value.name.step : 0);
}

int32_t Holders::own_start_node(const MissingValue &missing_value, int stage) const
{
	const Candidates::ShardRange shards{ .first = stage * env_.layout.P, .end = (stage + 1) * env_.layout.P };
	return placement_.home_node_at(shards, rotation_offset(missing_value));
}

int32_t Holders::counterpart(const MissingValue &missing_value) const
{
	if (missing_value.only_from_likely_holder || missing_value.is_for_log ||
		hosted_shard_.current_shard() == no_shard)
		return no_node;
	return placement_.counterpart(missing_value.name, hosted_shard_.current_shard(), env_.id);
}

// ---- which nodes may be asked

Candidates Holders::candidates_of(const MissingValue &missing_value) const
{
	if (!missing_value.is_for_log)
		return env_.graph.candidates(missing_value.name);
	return own_stage() != no_stage ? env_.graph.stage_log_candidates(own_stage()) : Candidates{};
}

void Holders::add_if_new(std::vector<int32_t> &nodes, int32_t endpoint) const
{
	if (has_address(endpoint) && std::find(nodes.begin(), nodes.end(), endpoint) == nodes.end())
		nodes.push_back(endpoint);
}

std::vector<int32_t> Holders::candidates_from_own_offset(const MissingValue &missing_value) const
{
	const Candidates candidates = candidates_of(missing_value);
	const uint64_t begin = placement_.start_key_for(candidates, rotation_offset(missing_value));
	std::vector<int32_t> nodes;
	size_t before_wrap = 0;  // how many of them come before the wrap
	Placement::CandidateCursor cursor;
	for (int visited = 0; visited < max_candidates_looked_at; visited++) {
		const std::optional<int32_t> node = placement_.advance_cursor(candidates, cursor, begin);
		if (!node)
			break;
		if (has_address(*node))
			nodes.push_back(*node);
		if (!cursor.has_wrapped)
			before_wrap = nodes.size();
	}
	// Back into the candidates' own order, which is the same for every asker: each asker's rotation offset then
	// picks a different one.
	std::rotate(nodes.begin(), nodes.begin() + (std::ptrdiff_t)before_wrap, nodes.end());
	add_if_new(nodes, candidates.requester);
	add_if_new(nodes, missing_value.likely_holder);
	return nodes;
}

int Holders::count_nodes_to_pull_from(uint64_t now) const
{
	if (!hosted_shard_.pull_progress())
		return 0;
	const ValueName &object = hosted_shard_.pull_progress()->object;
	const std::vector<int32_t> nodes = candidates_from_own_offset(MissingValue{ object });
	return (int)std::count_if(nodes.begin(), nodes.end(), [&](int32_t node) { return holds(node, object, now); });
}

std::vector<int32_t> Holders::all_candidates(const MissingValue &missing_value) const
{
	std::vector<int32_t> nodes;
	for (int32_t node : placement_.candidate_nodes(candidates_of(missing_value)))
		if (has_address(node))
			nodes.push_back(node);
	add_if_new(nodes, missing_value.likely_holder);
	return nodes;
}

// ---- a node that can provide the value

// How many values that no step waits for are asked of each node. Empty for a value that a step waits for: a node sends
// that one before all of those.
static const std::map<int32_t, int> &asked_counts_for(const MissingValue &missing_value, const ProviderSlots &slots)
{
	static const std::map<int32_t, int> none;
	return missing_value.priority == Priority::step ? none : slots.asked_counts();
}

int32_t Holders::choose_holder(
	const MissingValue &missing_value, const FetchState &fetch, const ProviderSlots &slots, uint64_t now) const
{
	const std::optional<Graph::SharedLogStages> stages = env_.graph.shared_log_stages(missing_value.name);
	return stages ? choose_logged_holder(missing_value, *stages, fetch, slots, now)
		      : choose_unlogged_holder(missing_value, fetch, slots, now);
}

// Takes a nearby candidate, the node asked last or the counterpart first (CandidateChoice). Values that no step waits
// for are spread: over nodes that are asked for none yet, until max_providers nodes are asked, and after that to the
// node asked for the fewest.
int32_t Holders::choose_unlogged_holder(
	const MissingValue &missing_value, const FetchState &fetch, const ProviderSlots &slots, uint64_t now) const
{
	CandidateChoice choice(fetch.asked_node(), fetch.counterpart());
	for (int32_t node : candidates_from_own_offset(missing_value))
		choice.add(node, can_provide(node, missing_value, fetch, slots, now));

	const std::map<int32_t, int> &asked_counts = asked_counts_for(missing_value, slots);
	const bool enough_nodes = asked_counts.size() >= (size_t)env_.max_providers();
	const auto asked_count = [&](int32_t node) {
		const auto found = asked_counts.find(node);
		if (found != asked_counts.end())
			return found->second;
		return enough_nodes ? INT_MAX : 0;
	};
	return choice.choose(rotation_offset(missing_value), asked_count).node;
}

// For a value that every node of a stage logs. The search starts at this node's own offset and takes the logs that just
// reached the step first. The farthest nodes are left for askers that are behind and can ask nobody else. The log
// backfill tries the own stage first. Values that no step waits for are spread as in choose_unlogged_holder.
//
// If any node can provide the value by its record, this finds one: only the producing and the consuming stage log it.
int32_t Holders::choose_logged_holder(const MissingValue &missing_value, const Graph::SharedLogStages &stages,
	const FetchState &fetch, const ProviderSlots &slots, uint64_t now) const
{
	const std::map<int32_t, int> &asked_counts = asked_counts_for(missing_value, slots);
	int32_t least_asked = no_node;
	int least_count = INT_MAX;
	for (const auto &[node, count] : asked_counts)
		if (count < least_count && can_provide(node, missing_value, fetch, slots, now)) {
			least_asked = node;
			least_count = count;
		}
	const bool enough_nodes = asked_counts.size() >= (size_t)env_.max_providers();
	if (enough_nodes && least_asked != no_node)
		return least_asked;

	const auto is_new_provider = [&](int32_t node) {
		return !asked_counts.count(node) && can_provide(node, missing_value, fetch, slots, now);
	};
	int first_stage = stages.producer_stage;
	int second_stage = stages.consumer_stage;
	if (missing_value.is_for_log && own_stage() == stages.consumer_stage)
		std::swap(first_stage, second_stage);
	for (int stage : { first_stage, second_stage }) {
		if (stage == no_stage)
			continue;
		const int32_t node = log_progress_.find_holder(
			stage, missing_value.name.step, own_start_node(missing_value, stage), is_new_provider);
		if (node != no_node)
			return node;
	}
	return least_asked;
}

void Holders::verify_none_provides(
	const MissingValue &missing_value, const FetchState &fetch, const ProviderSlots &slots, uint64_t now) const
{
	verify_.check([&] {
		if (!env_.graph.shared_log_stages(missing_value.name))
			return true;
		const std::vector<int32_t> nodes = all_candidates(missing_value);
		return std::none_of(nodes.begin(), nodes.end(),
			[&](int32_t node) { return can_provide(node, missing_value, fetch, slots, now); });
	}, [&] {
		return std::format("no node was found to provide {}, though a candidate's record says it holds it",
			missing_value.name.str());
	});
}

// ---- the next candidate of the round

bool Holders::may_be_next(int32_t endpoint, const FetchState &fetch, Search search, uint64_t now) const
{
	const bool is_unresponsive_counterpart = fetch.is_counterpart_unresponsive() && endpoint == fetch.counterpart();
	const bool is_asked_otherwise = search == Search::extra &&
		(endpoint == fetch.asked_node() || placement_.is_listed_on(endpoint, hosted_shard_.current_shard()));
	return can_be_tried(endpoint, now) && !fetch.is_skipped(endpoint) && !is_unresponsive_counterpart &&
		!is_asked_otherwise;
}

Holders::NextCandidate Holders::next_candidate(
	const MissingValue &missing_value, const FetchState &fetch, const ProviderSlots &slots, uint64_t now) const
{
	return next_in_round(missing_value, fetch, slots, Search::first, now);
}

Holders::NextCandidate Holders::next_extra_candidate(
	const MissingValue &missing_value, const FetchState &fetch, const ProviderSlots &slots, uint64_t now) const
{
	return next_in_round(missing_value, fetch, slots, Search::extra, now);
}

Holders::NextCandidate Holders::next_in_round(const MissingValue &missing_value, const FetchState &fetch,
	const ProviderSlots &slots, Search search, uint64_t now) const
{
	const Candidates candidates = candidates_of(missing_value);
	const uint64_t begin = placement_.start_key_for(candidates, rotation_offset(missing_value));
	// Takes the node and moves the cursor past it. If it has no slot, the cursor stays before it.
	const auto take_or_wait = [&](int32_t node, const Placement::CandidateCursor &before,
					  const Placement::CandidateCursor &past) {
		if (has_slot_for(node, missing_value, slots, now))
			return NextCandidate{ .node = node, .cursor = past };
		return NextCandidate{ .cursor = before, .waits_for_slot = true };
	};

	Placement::CandidateCursor cursor = fetch.cursor();
	// One of these is asked before the round starts, the first that may be: the likely holder, or for the request
	// itself its requester. The round passes over both.
	const std::array<int32_t, 2> asked_first{ missing_value.likely_holder,
		missing_value.name.kind == ValueKind::request ? candidates.requester : no_node };
	if (!cursor.is_started) {
		const Placement::CandidateCursor begun{ .is_started = true, .start = begin, .next_key = begin };
		for (int32_t node : asked_first)
			if (may_be_next(node, fetch, search, now))
				return take_or_wait(node, cursor, begun);
		cursor = begun;
	}
	for (int skipped = 0; skipped < max_skipped; skipped++) {
		const Placement::CandidateCursor before = cursor;
		const std::optional<int32_t> node = placement_.advance_cursor(candidates, cursor, begin);
		if (!node)
			return NextCandidate{ .cursor = cursor, .round_done = true };
		const bool was_asked_first = *node == asked_first[0] || *node == asked_first[1];
		if (!was_asked_first && may_be_next(*node, fetch, search, now))
			return take_or_wait(*node, before, cursor);
	}
	return NextCandidate{ .cursor = cursor };
}

std::vector<int32_t> Holders::likely_other_holders(
	const MissingValue &missing_value, const FetchState &fetch, uint64_t now) const
{
	const Candidates candidates = candidates_of(missing_value);
	const auto may_hold = [&](int32_t node) {
		return node != fetch.asked_node() && can_be_tried(node, now) &&
			placement_.candidate_key(candidates, node);
	};
	std::vector<int32_t> nodes;
	if (may_hold(fetch.counterpart()))
		nodes.push_back(fetch.counterpart());
	for (int32_t node : placement_.listed_nodes(hosted_shard_.current_shard()))
		if (node != fetch.counterpart() && may_hold(node))
			nodes.push_back(node);
	return nodes;
}

}  // namespace protocol
