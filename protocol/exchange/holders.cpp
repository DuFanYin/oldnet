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
	const Liveness &liveness, const HostedShard &hosted_shard, const ProviderSlots &slots)
	: env_(env),
	  verify_(verify),
	  peer_records_(peer_records),
	  placement_(placement),
	  liveness_(liveness),
	  hosted_shard_(hosted_shard),
	  slots_(slots),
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
	is_holding_up_ = false;
	others_on_shard_ = {};
	log_search_ = {};
}

std::vector<int32_t> Holders::update_nodes(const std::vector<int32_t> &changed_nodes, Time now)
{
	std::vector<int32_t> nodes = changed_nodes;
	if (!has_read_all_) {
		has_read_all_ = true;
		nodes.clear();
		for (const auto &[node, peer] : peer_records_.records())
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
		for (const auto &[node, peer] : peer_records_.records())
			update_progress_of(rebuilt, node, now);
		return rebuilt == log_progress_;
	}, "the index of the nodes' log progress differs from one rebuilt from their records");
	return nodes;
}

// This must read the same record, and the log of the same stage, as holds() does: the two must agree on which nodes
// hold a step's values (verify_none_provides).
void Holders::update_progress_of(PeerLogProgress &log_progress, int32_t node, Time now) const
{
	if (!is_other_node(node))
		return;
	const PeerRecord *peer = peer_records_.find_fresh_and_responsive(node, now);
	const LaneRecord *lane_record = peer ? find_lane_record(*peer, request_id_, now) : nullptr;
	const int32_t stage = lane_record ? env_.graph.log_stage(peer->node_record) : no_stage;
	LogPosition own, other;
	if (stage != no_stage)
		own = { .stage = stage, .step = lane_record->log_progress.shared_through };
	if (const OtherStageLog *log = lane_record ? find_other_log(*peer) : nullptr)
		other = { .stage = log->stage, .step = log->through };
	log_progress.set_progress(node, own, other);
}

void Holders::update_is_holding_up(int32_t kv_cache_step, int32_t last_token_step, Time now)
{
	OthersOnShard &others = others_on_shard_;
	const int32_t shard = hosted_shard_.current_shard(), log_step = max_stage_log_step();
	if (shard != others.shard || log_step > others.log_step) {
		others.shard = shard;
		others.log_step = log_step;
		others.since_stamp = peer_records_.last_stamp();
	}
	const int32_t made = std::max(kv_cache_step, before_first_step);  // no KV cache yet: no step made either
	others.silent.clear();
	others.have_all_said = false;
	if (shard != no_shard && std::max(log_step, last_token_step) > made + 1)
		hear_others_on_shard(now);
	is_holding_up_ = log_step > made + 1 && is_none_past(made);
}

void Holders::hear_others_on_shard(Time now)
{
	OthersOnShard &others = others_on_shard_;
	others.farthest_kv_cache_step = no_step;
	const Candidates candidates = env_.graph.snapshot_taker_candidates(others.shard);
	std::optional<uint64_t> key = placement_.next_key_from(candidates, 0);
	for (int looked_at = 0; key && looked_at < max_candidates_looked_at; looked_at++) {
		const int32_t node = Placement::node_of_key(*key);
		key = placement_.next_key_from(candidates, *key + 1);
		if (!has_address(node) || placement_.is_failed(node))
			continue;
		const PeerRecord *peer = peer_records_.find_fresh_and_responsive(node, now);
		if (!peer || !peer_records_.find_answer_after(node, others.since_stamp))
			others.silent.push_back(node);
		else if (const LaneRecord *lane = find_lane_record(*peer, request_id_, now);
			lane && peer->node_record.shard == others.shard)
			others.farthest_kv_cache_step = std::max(others.farthest_kv_cache_step, lane->kv_cache_step);
	}
	others.have_all_said = !key && others.silent.empty();
}

std::vector<int32_t> Holders::nodes_to_ask_how_far(Time now) const
{
	std::vector<int32_t> nodes = others_on_shard_.silent;
	std::erase_if(nodes, [&](int32_t node) {
		const PeerRecord *peer = peer_records_.find_record(node);
		const bool was_asked = peer && peer->last_ask_stamp > others_on_shard_.since_stamp;
		return was_asked && !peer_records_.is_ask_due(node, now);
	});
	return nodes;
}

std::vector<int32_t> Holders::nodes_to_ask_for_log(int32_t own_log_step, int32_t last_token_step, Time now)
{
	const int32_t shard = hosted_shard_.current_shard(), stage = own_stage();
	if (shard != log_search_.shard)
		log_search_ = { .shard = shard, .since_stamp = peer_records_.last_stamp() };
	const int32_t wanted_step = last_token_step - 1;
	std::vector<int32_t> nodes;
	if (shard == no_shard || own_log_step >= wanted_step ||
		log_progress_.have_step(env_.max_providers(), stage, wanted_step))
		return nodes;
	for (int looked_at = 0; looked_at < max_candidates_looked_at; looked_at++) {
		const Candidates candidates = log_search_.is_among_storing ? env_.graph.snapshot_candidates(shard)
									   : env_.graph.stage_log_candidates(stage);
		const std::optional<int32_t> node = placement_.advance_cursor(
			candidates, log_search_.cursor, placement_.start_key_for(candidates, place_in_stage(), 0));
		if (node && is_to_ask_for_log(*node, now))
			nodes.push_back(*node);
		if (node)
			continue;
		log_search_.cursor = {};
		log_search_.is_among_storing =
			!log_search_.is_among_storing && env_.config.last_snapshot_step(last_token_step) > own_log_step;
		if (!log_search_.is_among_storing)
			break;
	}
	std::ranges::sort(nodes);
	const auto repeated = std::ranges::unique(nodes);
	nodes.erase(repeated.begin(), repeated.end());
	return nodes;
}

bool Holders::is_to_ask_for_log(int32_t node, Time now) const
{
	if (!has_address(node) || placement_.is_failed(node) || placement_.is_on_stage(node, own_stage()))
		return false;
	const Time since = log_search_.since_stamp;
	if (const PeerRecord *peer = peer_records_.find_answer_after(node, since)) {
		const bool has_said_it_has_none = peer->lane.request == request_id_ && !find_other_log(*peer);
		if (peer_records_.is_fresh(*peer, now) || has_said_it_has_none)
			return false;
	}
	const PeerRecord *peer = peer_records_.find_record(node);
	const bool was_asked = peer && peer->last_ask_stamp > since;
	return !was_asked || peer_records_.is_ask_due(node, now);
}

const PeerRecord *Holders::find_record_of_request(int32_t node) const
{
	const PeerRecord *peer = peer_records_.find_record(node);
	return peer && peer->lane.request == request_id_ ? peer : nullptr;
}

// ---- one node and one value

bool Holders::should_probe(int32_t node, Time now) const
{
	return !peer_records_.find_fresh_and_responsive(node, now) && peer_records_.is_ask_due(node, now);
}

bool Holders::is_counterpart_silent(const FetchState &fetch, Time now) const
{
	return fetch.is_ask_left_with_counterpart() &&
		!peer_records_.find_fresh_and_responsive(fetch.asked_node(), now) &&
		!peer_records_.is_unresponsive(fetch.asked_node(), now);
}

bool Holders::holds(int32_t endpoint, const ValueName &name, Time now) const
{
	const PeerRecord *peer =
		has_address(endpoint) ? peer_records_.find_fresh_and_responsive(endpoint, now) : nullptr;
	return peer && holds(endpoint, *peer, name, now);
}

// A value of no request (weights, tables) does not depend on the lane record.
bool Holders::holds(int32_t endpoint, const PeerRecord &peer, const ValueName &name, Time now) const
{
	if (env_.layout.is_requester(endpoint)) {
		if (peer.lane.request != name.request || !is_request_or_token(name))
			return false;
		return name.kind == ValueKind::request || name.step < peer.lane.record.first_missing_token_step;
	}
	const LaneRecord *lane_record = name.request ? find_lane_record(peer, name.request, now) : &not_started_record;
	if (!lane_record)
		return false;
	const OtherStageLog *log = find_other_log(peer);
	return (log && name.step <= log->through && env_.graph.is_in_stage_log(name, log->stage)) ||
		env_.graph.holds(endpoint, peer.node_record, *lane_record, name);
}

const OtherStageLog *Holders::find_other_log(const PeerRecord &peer) const
{
	const std::optional<OtherStageLog> &log = peer.lane.receiver_stage_log;
	return log && log->stage != env_.graph.log_stage(peer.node_record) ? &*log : nullptr;
}

bool Holders::will_counterpart_produce_soon(const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	const int32_t node = fetch.counterpart();
	if (node == no_node || fetch.is_skipped(node) || fetch.is_counterpart_unresponsive())
		return false;
	const PeerRecord *peer = peer_records_.find_fresh_and_responsive(node, now);
	if (!peer)
		return false;
	const ValueName &name = missing_value.name;
	const LaneRecord *lane_record = name.request ? find_lane_record(*peer, name.request, now) : &not_started_record;
	return lane_record && !env_.graph.holds(node, peer->node_record, *lane_record, name) &&
		env_.graph.will_produce_soon(node, peer->node_record, *lane_record, name);
}

const LaneRecord *Holders::find_lane_record(const PeerRecord &peer, const RequestId &request, Time now) const
{
	return peer_records_.is_fresh(peer, now) && peer.lane.request == request ? &peer.lane.record : nullptr;
}

bool Holders::can_provide(int32_t endpoint, const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	const PeerRecord *peer =
		has_address(endpoint) ? peer_records_.find_fresh_and_responsive(endpoint, now) : nullptr;
	return peer && !fetch.is_still_skipped(endpoint, peer->record_stamp) &&
		has_slot_for(endpoint, missing_value, fetch, now) && holds(endpoint, *peer, missing_value.name, now);
}

bool Holders::is_holder_full(const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	if (!missing_value.is_for_log())
		return false;
	return std::ranges::any_of(slots_.asked_counts(), [&](const auto &entry) {
		const auto &[node, count] = entry;
		return count >= max_backfill_asks(missing_value.priority) && !fetch.is_skipped(node) &&
			holds(node, missing_value.name, now);
	});
}

bool Holders::can_known_holder_provide(const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	const int32_t node = fetch.known_holder();
	if (!has_address(node) || fetch.is_skipped(node) || !has_slot_for(node, missing_value, fetch, now))
		return false;
	return peer_records_.find_fresh_and_responsive(node, now) &&
		peer_records_.last_incarnation(node) == fetch.known_holder_incarnation();
}

bool Holders::has_slot_for(int32_t endpoint, const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	if (!needs_slot(missing_value))
		return true;
	const bool is_asked_already = fetch.asked_node() == endpoint;
	const bool has_place = !missing_value.is_for_log() || is_asked_already ||
		slots_.asked_count(endpoint) < max_backfill_asks(missing_value.priority);
	return has_place && slots_.can_ask(endpoint, now);
}

int Holders::max_backfill_asks(Priority priority) const
{
	return common::narrow<int>(env_.timing.max_kept_asks(env_.config.link)[priority]);
}

// A failed node is asked for no value until it is heard to be alive again.
bool Holders::can_be_tried(int32_t endpoint, Time now) const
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

// The nodes of the stage are counted shard by shard, each shard's in the order of Placement::listed_nodes. This node
// counts at its home shard if that is in this stage, else at the shard it is on; on no shard, at its home. Its id
// would not spread the askers of a shard: the ids of a shard's home nodes are all equal modulo the number of shards.
Placement::AskerPlace Holders::place_in_stage() const
{
	const int32_t home = env_.layout.home_shard(env_.id);
	const int32_t stage = own_stage() != no_stage ? own_stage() : env_.layout.stage(home);
	const int32_t listed_shard = env_.layout.stage(home) == stage ? home : hosted_shard_.current_shard();
	const uint32_t position_in_shard = placement_.position_in_listed_nodes(listed_shard, env_.id);
	return { .shard_in_stage = static_cast<uint32_t>(env_.layout.rank(listed_shard)),
		.position_in_shard = position_in_shard,
		.position_in_stage = placement_.count_listed_before(stage, listed_shard) + position_in_shard };
}

uint32_t Holders::places_after(const MissingValue &missing_value) const
{
	if (is_range(missing_value.name))
		return static_cast<uint32_t>(missing_value.name.range());
	return missing_value.is_for_log() ? static_cast<uint32_t>(missing_value.name.step) : 0;
}

uint32_t Holders::rotation_offset(const MissingValue &missing_value) const
{
	return place_in_stage().position_in_stage + places_after(missing_value);
}

int32_t Holders::home_node_after_own_place(const MissingValue &missing_value, int32_t stage, uint32_t places) const
{
	const ShardSpan shards = env_.layout.shards_of_stage(stage);
	return placement_.home_node_at(shards, place_in_stage(), places_after(missing_value) + places);
}

int32_t Holders::counterpart(const MissingValue &missing_value) const
{
	if (missing_value.only_from_likely_holder || missing_value.is_for_log() ||
		hosted_shard_.current_shard() == no_shard)
		return no_node;
	return placement_.counterpart(missing_value.name, hosted_shard_.current_shard(), env_.id);
}

Pairing Holders::pairing(const MissingValue &missing_value) const
{
	const bool is_produced = env_.graph.producer_location(missing_value.name).stage != no_stage;
	if (missing_value.only_from_likely_holder || missing_value.is_for_log() || !is_produced)
		return Pairing::any;
	const bool has_own_counterpart = counterpart(missing_value) != no_node &&
		placement_.is_paired_first(missing_value.name, hosted_shard_.current_shard(), env_.id);
	return has_own_counterpart ? Pairing::counterpart : Pairing::nobody_asked;
}

// ---- which nodes may be asked

Candidates Holders::candidates_of(const MissingValue &missing_value) const
{
	const ValueName &name = missing_value.name;
	if (!missing_value.is_for_log())
		return env_.graph.candidates(name);
	// A shard's partial sum of the handoff is in no log but those of the shard's own nodes and of the nodes that
	// pull its snapshots.
	if (name.kind == ValueKind::partial_sum)
		return env_.graph.snapshot_candidates(name.shard());
	return env_.graph.stage_log_candidates(missing_value.log_stage);
}

void Holders::add_if_new(std::vector<int32_t> &nodes, int32_t endpoint) const
{
	if (has_address(endpoint) && std::find(nodes.begin(), nodes.end(), endpoint) == nodes.end())
		nodes.push_back(endpoint);
}

// Of a snapshot and the partial sums pulled with it, the nodes on the shard: of the many that store its weights only
// those hold them by their records, and askers that looked near their own places would see none, or all the same one.
std::vector<int32_t> Holders::candidates_from_own_offset(const MissingValue &missing_value) const
{
	const ValueName &name = missing_value.name;
	const bool is_kept_with_snapshot =
		is_snapshot(name) || (missing_value.is_for_log() && name.kind == ValueKind::partial_sum);
	const Candidates candidates = is_kept_with_snapshot ? env_.graph.snapshot_taker_candidates(name.shard())
							    : candidates_of(missing_value);
	const uint64_t begin = placement_.start_key_for(candidates, place_in_stage(), places_after(missing_value));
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
	std::rotate(nodes.begin(), nodes.begin() + static_cast<std::ptrdiff_t>(before_wrap), nodes.end());
	add_if_new(nodes, candidates.requester);
	add_if_new(nodes, missing_value.likely_holder);
	return nodes;
}

int Holders::count_nodes_to_pull_from(Time now) const
{
	const StoredObjects::PullProgress *pull = hosted_shard_.pull_progress();
	if (!pull)
		return 0;
	const ValueName &object = pull->object;
	const std::vector<int32_t> nodes = candidates_from_own_offset(MissingValue{ object });
	return common::narrow<int>(
		std::count_if(nodes.begin(), nodes.end(), [&](int32_t node) { return holds(node, object, now); }));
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

// How many values that need a slot are asked of each node. Empty for a value that needs none.
static const std::map<int32_t, int> &asked_counts_for(const MissingValue &missing_value, const ProviderSlots &slots)
{
	static const std::map<int32_t, int> none;
	return needs_slot(missing_value) ? slots.asked_counts() : none;
}

int32_t Holders::choose_holder(const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	const std::optional<Graph::SharedLogStages> stages = env_.graph.shared_log_stages(missing_value.name);
	return stages ? choose_logged_holder(missing_value, *stages, fetch, now)
		      : choose_unlogged_holder(missing_value, fetch, now);
}

// Takes a nearby candidate, the node asked last or the counterpart first (CandidateChoice). Values that need a slot
// are spread: over nodes that are asked for none yet, until max_providers nodes are asked, and after that to the
// node asked for the fewest.
int32_t Holders::choose_unlogged_holder(const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	CandidateChoice choice(fetch.asked_node(), fetch.counterpart());
	for (int32_t node : candidates_from_own_offset(missing_value))
		choice.add(node, can_provide(node, missing_value, fetch, now));

	const std::map<int32_t, int> &asked_counts = asked_counts_for(missing_value, slots_);
	const bool enough_nodes = asked_counts.size() >= static_cast<size_t>(env_.max_providers());
	const auto asked_count = [&](int32_t node) {
		const auto found = asked_counts.find(node);
		if (found != asked_counts.end())
			return found->second;
		return enough_nodes ? INT_MAX : 0;
	};
	return choice.choose(rotation_offset(missing_value), asked_count).node;
}

// For a value that every node of a stage logs. The asker goes round the stage's home nodes from its own place and takes
// the first that can provide the value: askers at different places take different nodes, and a node is taken by no
// more askers than there are nodes in a row before it that cannot provide. How far a node's log is does not count: by
// that every asker would choose the same node, and the node, slowed by all of them, would be chosen all the more. Only
// if none of the max_candidates_looked_at nodes it looks at can provide does it take one by the order of the logs
// (PeerLogProgress::find_holder). Values that need a slot are spread as in choose_unlogged_holder.
//
// If any node can provide the value by its record, this finds one: only the producing and the consuming stage log it.
int32_t Holders::choose_logged_holder(const MissingValue &missing_value, const Graph::SharedLogStages &stages,
	const FetchState &fetch, Time now) const
{
	const std::map<int32_t, int> &asked_counts = asked_counts_for(missing_value, slots_);
	int32_t least_asked = no_node;
	int least_count = INT_MAX;
	for (const auto &[node, count] : asked_counts)
		if (count < least_count && can_provide(node, missing_value, fetch, now)) {
			least_asked = node;
			least_count = count;
		}
	const bool enough_nodes = asked_counts.size() >= static_cast<size_t>(env_.max_providers());
	if (enough_nodes && least_asked != no_node)
		return least_asked;

	const auto is_new_provider = [&](int32_t node) {
		return !asked_counts.count(node) && can_provide(node, missing_value, fetch, now);
	};
	int32_t first_stage = stages.producer_stage;
	int32_t second_stage = stages.consumer_stage;
	if (missing_value.is_for_log() && missing_value.log_stage == stages.consumer_stage)
		std::swap(first_stage, second_stage);
	for (int32_t stage : { first_stage, second_stage }) {
		if (stage == no_stage)
			continue;
		const int32_t step = missing_value.name.step;
		for (uint32_t places = 0; places < static_cast<uint32_t>(max_candidates_looked_at); places++) {
			const int32_t node = home_node_after_own_place(missing_value, stage, places);
			if (log_progress_.has_step(node, stage, step) && is_new_provider(node))
				return node;
		}
		const int32_t node = log_progress_.find_holder(stage, step, rotation_offset(missing_value),
			static_cast<size_t>(max_candidates_looked_at), is_new_provider);
		if (node != no_node)
			return node;
	}
	return least_asked;
}

void Holders::verify_none_provides(const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	verify_.check([&] {
		if (!env_.graph.shared_log_stages(missing_value.name))
			return true;
		const std::vector<int32_t> nodes = all_candidates(missing_value);
		return std::none_of(nodes.begin(), nodes.end(),
			[&](int32_t node) { return can_provide(node, missing_value, fetch, now); });
	}, [&] {
		return std::format("no node was found to provide {}, though a candidate's record says it holds it",
			missing_value.name.str());
	});
}

// ---- the next candidate of the round

bool Holders::may_be_next(int32_t endpoint, const FetchState &fetch, Search search, Time now) const
{
	const bool is_unresponsive_counterpart = fetch.is_counterpart_unresponsive() && endpoint == fetch.counterpart();
	const bool is_asked_already = search == Search::extra && endpoint == fetch.asked_node();
	return can_be_tried(endpoint, now) && !fetch.is_skipped(endpoint) && !is_unresponsive_counterpart &&
		!is_asked_already;
}

Holders::NextCandidate Holders::next_candidate(
	const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	return next_in_round(missing_value, fetch, Search::first, now);
}

Holders::NextCandidate Holders::next_extra_candidate(
	const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	return next_in_round(missing_value, fetch, Search::extra, now);
}

Holders::NextCandidate Holders::next_in_round(
	const MissingValue &missing_value, const FetchState &fetch, Search search, Time now) const
{
	const Candidates candidates = candidates_of(missing_value);
	const uint64_t begin = placement_.start_key_for(candidates, place_in_stage(), places_after(missing_value));
	std::optional<Placement::CandidateCursor> stop;  // before the first that cannot get a slot
	const auto take = [&](int32_t node, const Placement::CandidateCursor &before,
				  const Placement::CandidateCursor &past) -> std::optional<NextCandidate> {
		if (has_slot_for(node, missing_value, fetch, now))
			return NextCandidate{
				.node = node, .cursor = stop.value_or(past), .is_past_stop = stop.has_value()
			};
		if (!stop)
			stop = before;
		return std::nullopt;
	};

	Placement::CandidateCursor cursor = fetch.cursor();
	const std::array<int32_t, 2> asked_first{ missing_value.likely_holder,
		missing_value.name.kind == ValueKind::request ? candidates.requester : no_node };
	if (!cursor.is_started) {
		const Placement::CandidateCursor begun{ .is_started = true, .start = begin, .next_key = begin };
		for (int32_t node : asked_first)
			if (may_be_next(node, fetch, search, now))
				if (const auto next = take(node, cursor, begun))
					return *next;
		cursor = begun;
	}
	for (int skipped = 0; skipped < max_skipped; skipped++) {
		const Placement::CandidateCursor before = cursor;
		const std::optional<int32_t> node = placement_.advance_cursor(candidates, cursor, begin);
		if (!node && !stop)
			return NextCandidate{ .cursor = cursor, .round_done = true };
		if (!node)
			break;
		const bool was_asked_first = *node == asked_first[0] || *node == asked_first[1];
		if (!was_asked_first && may_be_next(*node, fetch, search, now))
			if (const auto next = take(*node, before, cursor))
				return *next;
	}
	return NextCandidate{ .cursor = stop.value_or(cursor), .waits_for_slot = stop.has_value() };
}

bool Holders::is_stand_in(const MissingValue &missing_value, int32_t counterpart, Time now) const
{
	const ValueName &name = missing_value.name;
	const int32_t shard = hosted_shard_.current_shard();
	if (placement_.counterpart(name, shard, env_.id, Placement::Present::alive_and_failed) == counterpart)
		return false;
	return placement_.is_any_left_out_of_pairing(name, shard,
		[&](int32_t node) { return now < liveness_.fails_at(node) + env_.timing.failure_timeout; });
}

}  // namespace protocol
