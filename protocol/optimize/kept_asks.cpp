#include "protocol/optimize/kept_asks.h"

#include <algorithm>
#include <utility>

#include "common/find_in.h"
#include "protocol/membership/candidate_choice.h"

namespace protocol {

// These asks as one message: how many they are, and a digest of their names.
static KeptAskRefresh make_refresh(const std::set<ValueName> &names)
{
	KeptAskRefresh refresh;
	refresh.count = common::narrow<uint16_t>(names.size());
	for (const ValueName &name : names)
		refresh.digest ^= name_digest(name);
	return refresh;
}

// ---- the fetching side: which node an ask is left with

KeptAskFetcher::KeptAskFetcher(const Env &env, const PeerRecords &peer_records, const Lane &lane,
	const HostedShard &hosted_shard, const RequestHeaders &headers, const Fetcher &fetcher)
	: env_(env),
	  peer_records_(peer_records),
	  lane_(lane),
	  hosted_shard_(hosted_shard),
	  request_headers_(headers),
	  fetcher_(fetcher),
	  produced_through_(env.layout.G, before_first_step)
{
}

Time KeptAskFetcher::KeptAskState::suspended_until(Duration answer_lifetime) const
{
	const Time answer_expires_at = kept_answer.echo + answer_lifetime;
	return late_at.is_set() ? std::min(answer_expires_at, late_at) : answer_expires_at;
}

bool KeptAskFetcher::is_ask_kept_by(int32_t node, const KeptAskState &kept_ask, const FetchState &fetch)
{
	const bool says_so = kept_ask.kept_answer.echo.is_set() && kept_ask.kept_answer.node == node;
	return says_so && fetch.asked_node() == node && !fetch.is_from_holder();
}

std::vector<std::pair<ValueName, const FetchState *>> KeptAskFetcher::fetches_kept_by(
	int32_t node, LocalPlace local_place) const
{
	std::vector<std::pair<ValueName, const FetchState *>> kept;
	const std::set<ValueName> *names = common::find_in(names_by_keeping_node_[local_place], node);
	if (!names)
		return kept;
	for (const ValueName &name : *names) {
		const FetchState *fetch = fetcher_.find_table(local_place)->find(name);
		if (fetch && is_ask_kept_by(node, states_[local_place].at(name), *fetch))
			kept.push_back({ name, fetch });
	}
	return kept;
}

void KeptAskFetcher::set_kept_answer(LocalPlace local_place, const ValueName &name, const AnswerSource &answer)
{
	std::map<int32_t, std::set<ValueName>> &names_by_node = names_by_keeping_node_[local_place];
	AnswerSource &kept_answer = states_[local_place][name].kept_answer;
	if (kept_answer.echo.is_set()) {
		const auto names = names_by_node.find(kept_answer.node);
		names->second.erase(name);
		if (names->second.empty())
			names_by_node.erase(names);
	}
	kept_answer = answer;
	if (answer.echo.is_set())
		names_by_node[answer.node].insert(name);
}

KeptAskFetcher::ProducerPreference KeptAskFetcher::preference_by_record(
	int32_t node, const ValueName &name, Time now) const
{
	const PeerRecord *peer =
		env_.layout.is_node(node) ? peer_records_.find_fresh_and_responsive(node, now) : nullptr;
	if (!peer || fetcher_.holders().holds(node, name, now))
		return ProducerPreference::not_producer;
	// A node that does not compute the request yet counts as being at its start: the ask tells it about the
	// request.
	const LaneRecord *lane_record =
		name.request ? peer_records_.find_fresh_lane_record(node, name.request, now) : &not_started_record;
	if (!lane_record)
		return ProducerPreference::not_producer;
	if (env_.graph.will_produce_soon(node, peer->node_record, *lane_record, name))
		return ProducerPreference::soon;
	return env_.graph.will_produce(node, peer->node_record, *lane_record, name) ? ProducerPreference::later
										    : ProducerPreference::not_producer;
}

// Only the counterpart counts. The one that the layout gives counts as `soon`: when a request starts nobody has heard
// anybody, and all askers would otherwise go to the few nodes they have heard. One that stands in for a failed node is
// `unconfirmed`: any node that answers and will produce the value comes first.
KeptAskFetcher::ProducerPreference KeptAskFetcher::preference_for_silent_node(
	int32_t node, const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	const bool is_counterpart_to_ask = node == fetch.counterpart() && !fetch.is_counterpart_unresponsive() &&
		!peer_records_.is_unresponsive(node, now);
	if (!is_counterpart_to_ask)
		return ProducerPreference::not_producer;
	return fetcher_.holders().is_stand_in(missing_value, node, now) ? ProducerPreference::unconfirmed
									: ProducerPreference::soon;
}

// A node that answers is judged by its record, which says how it was when it spoke. So nothing is held against the
// counterpart by a record from before the value went missing (FetchState::missing_since), whatever it says: it may have
// loaded its weights, taken up the request or advanced since. It counts as `soon` until a later record says otherwise.
KeptAskFetcher::ProducerPreference KeptAskFetcher::preference_to_leave_ask_with(
	int32_t node, const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	const PeerRecord *peer = peer_records_.find_fresh_and_responsive(node, now);
	if (!peer)
		return preference_for_silent_node(node, missing_value, fetch, now);
	const bool is_outdated = peer->echo < fetch.missing_since();
	if (is_outdated && node == fetch.counterpart())
		return ProducerPreference::soon;
	// A node provides the head's partial sum and table rows only for the request it computes. An older record does
	// not count against it: it may have taken up this request since.
	const bool is_of_its_request_alone =
		env_.graph.is_on_demand(missing_value.name) || missing_value.name.kind == ValueKind::table_rows;
	const bool computes_another = peer->lane.request && peer->lane.request != missing_value.name.request;
	if (is_of_its_request_alone && computes_another && !is_outdated)
		return ProducerPreference::not_producer;
	return preference_by_record(node, missing_value.name, now);
}

// The counterpart or the node asked now, if it will produce the value soon. The counterpart comes first: an ask that
// went elsewhere, say because the counterpart had not heard of the request yet, goes back to it while nothing was sent.
// The other node gives the value late to an asker that it is not the counterpart of, and its own shard may be behind.
// Else, for a value that every node of a stage logs, the first node that will produce it soon, going round the
// producing stage from this node's own place, and if there is none nearby, the producer whose log is closest behind the
// value (Holders::visit_producers). Else the best of the nearby candidates.
KeptAskFetcher::PreferredProducer KeptAskFetcher::find_producer(
	const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	const Holders &holders = fetcher_.holders();
	PreferredProducer best;
	// Of equal preferences the first is taken.
	const auto consider = [&](int32_t node) {
		if (!holders.has_address(node) || fetch.is_skipped(node))
			return;
		const ProducerPreference preference = preference_to_leave_ask_with(node, missing_value, fetch, now);
		if (preference > best.preference)
			best = PreferredProducer{ .node = node, .preference = preference };
	};
	consider(fetch.counterpart());
	consider(fetch.asked_node());
	if (best.preference == ProducerPreference::soon)
		return best;
	// Going round, only a node that will produce the value soon ends the search. Among the lagging logs that
	// follow, as before, the first that will produce it at all does.
	uint32_t visited = 0;
	const auto is_found_with = [&](int32_t node) {
		consider(node);
		const bool is_going_round = visited++ < static_cast<uint32_t>(Holders::max_candidates_looked_at);
		return best.preference >= (is_going_round ? ProducerPreference::soon : ProducerPreference::later);
	};
	if (!missing_value.is_for_log() && holders.visit_producers(missing_value, is_found_with))
		return best;
	CandidateChoice choice(fetch.asked_node(), fetch.counterpart());
	for (int32_t node : holders.candidates_from_own_offset(missing_value))
		if (!fetch.is_skipped(node))
			choice.add(node,
				std::to_underlying(preference_to_leave_ask_with(node, missing_value, fetch, now)));
	const ChosenCandidate chosen = choice.choose(holders.rotation_offset(missing_value));
	return chosen.node != no_node ? PreferredProducer{ .node = chosen.node,
		.preference = static_cast<ProducerPreference>(chosen.preference) }
				      : best;
}

// A kept ask is repeated after a refresh interval, so that a failed node is noticed, and when the node has restarted.
// Once the value is late it is asked for at every retry interval.
FetchHook::ProducerChoice KeptAskFetcher::choose_producer(
	LocalPlace local_place, const MissingValue &missing_value, const FetchState &fetch, Time now)
{
	KeptAskState &kept_ask = states_[local_place][missing_value.name];
	const PreferredProducer producer = find_producer(missing_value, fetch, now);
	const bool is_ask_kept = is_ask_kept_by(fetch.asked_node(), kept_ask, fetch);
	const bool will_ask_next_candidate = producer.node == no_node;
	const bool is_with_producer = is_ask_kept && producer.node != no_node && producer.node == fetch.asked_node();
	// The ask is with another node than the one that said it keeps it, or goes to one in this attempt.
	if (!is_ask_kept || will_ask_next_candidate)
		set_kept_answer(local_place, missing_value.name, {});

	ProducerChoice choice{ .node = producer.node, .is_soon = producer.preference == ProducerPreference::soon };
	const Time suspended_until = kept_ask.suspended_until(env_.timing.refresh_interval);
	const bool stays_suspended = is_with_producer &&
		kept_ask.kept_answer.incarnation == peer_records_.last_incarnation(producer.node) &&
		now < suspended_until;
	if (!stays_suspended)
		return choice;
	choice.is_ask_kept = true;
	// Nothing waits for the value, so the ask is looked at only when it must be repeated.
	if (missing_value.blocked_since == BlockedSince::not_blocking)
		choice.suspended_until = suspended_until;
	return choice;
}

// ---- the fetching side: looking for other holders

void KeptAskFetcher::record_produced(int32_t shard, int32_t step)
{
	if (shard == no_shard)
		return;
	for (int32_t stage = env_.layout.stage(shard); stage >= 0 && produced_through_[stage] < step; stage--)
		produced_through_[stage] = step;
}

void KeptAskFetcher::on_nodes_changed(const std::vector<int32_t> &nodes)
{
	record_produced(hosted_shard_.current_shard(), lane_.run()->kv_cache().last_step);
	for (int32_t node : nodes)
		if (const PeerRecord *peer = fetcher_.holders().find_record_of_request(node))
			record_produced(peer->node_record.shard, peer->lane.record.kv_cache_step);
}

// By what the nodes said, or by the last generated token: every stage computed its step. The prompt's tokens are there
// from the start and prove nothing.
int32_t KeptAskFetcher::last_produced_step(int32_t stage) const
{
	if (stage == no_stage)
		return before_first_step;
	const int32_t last_token_step =
		lane_.loaded_request() ? request_headers_.last_token_step(lane_.request()) : before_first_step;
	return std::max(produced_through_[stage], last_token_step);
}

// Whether the node that the ask is left with is behind its stage by more than one step (its record may be one step
// old), or nothing fresh is known of it. Then others likely have the value, even if their records do not show it.
bool KeptAskFetcher::is_producer_behind(const MissingValue &missing_value, const FetchState &fetch, Time now) const
{
	if (!fetch.is_ask_left_with_producer())
		return false;
	const LaneRecord *producer_record = missing_value.name.request
		? peer_records_.find_fresh_lane_record(fetch.asked_node(), missing_value.name.request, now)
		: &not_started_record;
	return !producer_record ||
		last_computed_step(*producer_record) + 1 <
		last_produced_step(env_.graph.producer_location(missing_value.name).stage);
}

// Whether a search is due: none was made since `since`, or the last one is `interval` ago. If so, it counts as made
// now.
static bool start_search_if_due(Time &searched_at, Time since, Duration interval, Time now)
{
	if (searched_at >= since && now - searched_at < interval)
		return false;
	searched_at = now;
	return true;
}

// Other holders are looked for only once the value blocks a step. If the node that the ask is left with is behind, the
// search starts at once, or after a retry interval if nothing fresh is known of that node, and a node is asked at every
// retry interval.
//
// If it is not behind, the other producers have the value at about the same moment, and asking them just then would
// bring it twice. So a search is made once per refresh interval, and a node whose record shows the value is not asked
// by the search that first finds it but by the next: by then its record has shown the value for a refresh interval.
//
// The node asked is one that has said it holds the value, else one whose record shows it, else the next candidate of
// the round. So how long the value is waited for does not grow with the nodes that might hold it: a node whose record
// shows it is asked within two refresh intervals. The ask stays with the producer all the while: at most two nodes
// give a value at a time, its producer and the one found.
//
// Who holds the value is looked up only when a search is due. It is the work of many records, and an ask that waits
// for a step is looked at every retry interval.
FetchHook::ExtraSearch KeptAskFetcher::find_extra_search(
	LocalPlace local_place, const MissingValue &missing_value, const FetchState &fetch, Time now)
{
	if (missing_value.blocked_since == BlockedSince::not_blocking)
		return {};
	const Duration refresh_interval = env_.timing.refresh_interval;
	const Duration retry_interval = env_.retry_interval();
	const bool is_behind = is_producer_behind(missing_value, fetch, now);
	const bool has_fresh_record = !missing_value.name.request ||
		peer_records_.find_fresh_lane_record(fetch.asked_node(), missing_value.name.request, now);
	// Since when the value blocks the step.
	Time since = fetch.missing_since();
	if (missing_value.blocked_since == BlockedSince::compute_stopped && lane_.run())
		since = std::max(since, lane_.run()->kv_cache().idle_since.value_or(since));
	Duration wait = refresh_interval;
	if (is_behind)
		wait = has_fresh_record ? Duration{} : retry_interval;
	if (now - since < wait)
		return {};
	KeptAskState &kept_ask = states_[local_place][missing_value.name];
	if (!start_search_if_due(kept_ask.searched_at, since, is_behind ? retry_interval : refresh_interval, now))
		return {};
	// One that has said so has begun to give the value, and goes on.
	const Holders &holders = fetcher_.holders();
	const bool has_said_so = holders.can_known_holder_provide(missing_value, fetch, now);
	const int32_t holder = has_said_so ? fetch.known_holder() : holders.choose_holder(missing_value, fetch, now);
	const bool was_seen = kept_ask.holder_seen_at.is_set() && kept_ask.holder_seen_at >= since;
	if (holder == no_node)
		kept_ask.holder_seen_at = {};
	else if (!was_seen)
		kept_ask.holder_seen_at = now;
	const bool is_first_seen_now = holder != no_node && !has_said_so && !was_seen;
	if (is_first_seen_now && !is_behind)
		return {};
	return { .is_due = true, .holder = holder };
}

// ---- the fetching side: repeating kept asks

// When the refresh interval of this ask is over, the other asks its node keeps are repeated with it, and their
// intervals start again with it, so that from then on they are due together. An ask whose pieces are arriving is left
// out: the pieces make it due.
std::vector<Ask> KeptAskFetcher::take_asks_to_repeat(LocalPlace local_place, const MissingValue &missing_value,
	const FetchState &fetch, bool says_something_new, Time now)
{
	std::vector<Ask> repeated_asks;
	std::map<ValueName, KeptAskState> &states = states_[local_place];
	const int32_t node = fetch.asked_node();
	const KeptAskState &own_state = states[missing_value.name];
	if (!is_ask_kept_by(node, own_state, fetch))
		return repeated_asks;
	if (says_something_new)
		nodes_told_something_new_.insert(node);
	if (own_state.kept_answer.echo + env_.timing.refresh_interval > now)
		return repeated_asks;
	refreshed_nodes_.insert(node);
	for (const auto &[name, other] : fetches_kept_by(node, local_place)) {
		if (other == &fetch || fetcher_.find_table(local_place)->find_assembly(name))
			continue;
		repeated_asks.push_back(Ask{ .name = name,
			.offset = other->window_offset(),
			.length = other->window_length(),
			.priority = other->priority() });
		// The refresh interval starts again, as if the node had answered now.
		states.at(name).kept_answer.echo = now;
	}
	return repeated_asks;
}

std::optional<std::set<ValueName>> KeptAskFetcher::names_to_refresh(int32_t node) const
{
	std::set<ValueName> names;
	for (LocalPlace local_place : all_local_places)
		for (const auto &[name, fetch] : fetches_kept_by(node, local_place)) {
			const AnswerSource &kept_answer = states_[local_place].at(name).kept_answer;
			if (kept_answer.incarnation != peer_records_.last_incarnation(node) ||
				fetcher_.find_table(local_place)->find_assembly(name))
				return std::nullopt;
			names.insert(name);
		}
	return names;
}

// A refresh replaces the asks only if none of them says anything new and the node said, in its present incarnation,
// that it keeps each. It is not used again while the last one is unconfirmed: what the node keeps may differ from what
// is thought here. The asks are then repeated one by one, and the node answers for each.
std::map<int32_t, FetchHook::CombinedRefresh> KeptAskFetcher::take_refreshes()
{
	std::map<int32_t, CombinedRefresh> refreshes;
	for (int32_t node : std::exchange(refreshed_nodes_, {})) {
		const bool was_unconfirmed = unconfirmed_digests_.erase(node) > 0;
		if (was_unconfirmed || nodes_told_something_new_.count(node) > 0)
			continue;
		std::optional<std::set<ValueName>> names = names_to_refresh(node);
		if (!names)
			continue;
		const KeptAskRefresh refresh = make_refresh(*names);
		unconfirmed_digests_[node] = refresh.digest;
		refreshes[node] = CombinedRefresh{ .refresh = refresh, .names = std::move(*names) };
	}
	nodes_told_something_new_.clear();
	return refreshes;
}

// ---- the fetching side: what comes

void KeptAskFetcher::on_answer(LocalPlace local_place, const Answer &answer, const AnswerSource &source)
{
	const FetchState *fetch = fetcher_.find_table(local_place)->find(answer.name);
	const bool is_left_there = fetch && fetch->asked_node() == source.node && !fetch->is_from_holder();
	if (is_left_there && !answer.is_held)
		set_kept_answer(local_place, answer.name, answer.is_ask_kept ? source : AnswerSource{});
}

void KeptAskFetcher::on_answer(const KeptAskRefresh::Answer &answer, const AnswerSource &source)
{
	const auto unconfirmed = unconfirmed_digests_.find(source.node);
	if (unconfirmed == unconfirmed_digests_.end() || !answer.matches ||
		answer.refresh_digest != unconfirmed->second)
		return;
	unconfirmed_digests_.erase(unconfirmed);
	for (LocalPlace local_place : all_local_places)
		for (const auto &[name, fetch] : fetches_kept_by(source.node, local_place)) {
			Time &echo = states_[local_place].at(name).kept_answer.echo;
			echo = std::max(echo, source.echo);
		}
}

// A piece of the value shows that it does not wait to be produced any more. The first piece shows more: whatever its
// node produced earlier (Graph::is_produced_before), and was asked for at the same priority, it sent before this one.
// What is still missing of that one max jitter later was lost (Link::max_jitter).
std::vector<FetchHook::Deadline> KeptAskFetcher::on_piece(
	LocalPlace local_place, const ValueName &name, const FetchTable::PieceResult &result, int32_t sender, Time now)
{
	if (result.is_added && states_[local_place].contains(name))
		set_kept_answer(local_place, name, {});
	std::vector<Deadline> deadlines;
	if (!result.is_first)
		return deadlines;
	const Time deadline = now + env_.config.link.max_jitter;
	for (const auto &[other, fetch] : fetches_kept_by(sender, local_place))
		if (fetch->priority() == result.priority && env_.graph.is_produced_before(other, name))
			deadlines.push_back({ .name = other, .at = deadline });
	return deadlines;
}

// What is produced together with this value (Graph::are_produced_at_same_point) exists too. If it is still missing
// after a retry interval, it is late.
std::vector<FetchHook::Deadline> KeptAskFetcher::on_value_put(const ValueName &name, Time now)
{
	std::vector<Deadline> deadlines;
	const Time late_at = now + env_.retry_interval();
	for (const auto &[other, fetch] : fetcher_.find_table(LocalPlace::run)->all()) {
		if (!env_.graph.are_produced_at_same_point(name, other))
			continue;
		KeptAskState &kept_ask = states_[LocalPlace::run][other];
		if (kept_ask.late_at.is_set() && kept_ask.late_at <= late_at)
			continue;
		kept_ask.late_at = late_at;
		deadlines.push_back({ .name = other, .at = late_at });
	}
	return deadlines;
}

void KeptAskFetcher::on_fetch_ended(LocalPlace local_place, const ValueName &name)
{
	set_kept_answer(local_place, name, {});
	states_[local_place].erase(name);
}

void KeptAskFetcher::on_run_changed()
{
	states_[LocalPlace::run].clear();
	names_by_keeping_node_[LocalPlace::run].clear();
	produced_through_.assign(produced_through_.size(), before_first_step);
}

bool will_produce_token(const Graph &graph, int32_t node, const PeerRecord &peer, const ValueName &token)
{
	return peer.lane.request == token.request &&
		graph.will_produce(node, peer.node_record, peer.lane.record, token);
}

// ---- the providing side

KeptAskProvider::KeptAskProvider(const Env &env, const Verifier &verify, const LocalValues &local_values)
	: local_values_(local_values),
	  asks_(env, verify, local_values, LocalPlace::run, max_counts(env.layout, env.config))
{
}

ByPriority<size_t> KeptAskProvider::max_counts(const Layout &layout, const GroupConfig &group_config)
{
	size_t allreduce_count = 1;  // of a step: those of its stage, and one more, the handoff or the head
	for (const ModelShape::StageShape &stage_shape : group_config.model.stages)
		allreduce_count = std::max(allreduce_count, static_cast<size_t>(stage_shape.allreduces.size()) + 1);
	const size_t P = static_cast<size_t>(layout.P);
	const size_t most_home_nodes = static_cast<size_t>(layout.home_node_count(0));  // no shard has more
	const size_t askers_per_shard = std::max<size_t>(2, most_home_nodes);
	constexpr size_t values_per_allreduce = 2;         // the partial sum and a slice of the sum
	constexpr size_t steps_asked_at_once = 2;          // the step an asker computes and the one after it
	constexpr size_t values_of_a_next_stage_step = 2;  // the stage output and the partial sum of the handoff
	const size_t of_stage = (P - 1) * values_per_allreduce * allreduce_count * steps_asked_at_once;
	const size_t of_next_stage = P * values_of_a_next_stage_step * (1 + static_cast<size_t>(fetch_ahead_steps));
	const size_t of_one_a_shard = of_stage + of_next_stage;
	// An ask of the other two priorities is only for what is held (needs_slot), and is never kept here.
	return { { of_one_a_shard, (askers_per_shard - 1) * of_one_a_shard, 0, 0 } };
}

bool KeptAskProvider::try_keep(const Ask &ask, int32_t asker, const NodeRecord &node_record, const AskTimes &times)
{
	if (!local_values_.will_hold(LocalPlace::run, node_record, ask.name) || !asks_.add(ask, asker, times))
		return false;
	names_by_asker_[asker].insert(ask.name);
	return true;
}

void KeptAskProvider::erase_name(const ValueName &name, int32_t asker)
{
	const auto names = names_by_asker_.find(asker);
	if (names == names_by_asker_.end())
		return;
	names->second.erase(name);
	if (names->second.empty())
		names_by_asker_.erase(names);
}

void KeptAskProvider::drop_ask(const ValueName &name, int32_t asker)
{
	asks_.drop_ask(name, asker);
	erase_name(name, asker);
}

KeptAskRefresh KeptAskProvider::expected_refresh_from(int32_t asker) const
{
	const auto names = names_by_asker_.find(asker);
	return names != names_by_asker_.end() ? make_refresh(names->second) : KeptAskRefresh{};
}

ProvideHook::RefreshResult KeptAskProvider::check_refresh(const KeptAskRefresh &refresh, int32_t asker) const
{
	const bool is_same = expected_refresh_from(asker) == refresh;
	RefreshResult result{ .answer = { .matches = is_same, .refresh_digest = refresh.digest }, .repeated_asks = {} };
	const auto names = names_by_asker_.find(asker);
	if (!is_same || names == names_by_asker_.end())
		return result;
	for (const ValueName &name : names->second) {
		const KeptAsk &kept_ask = *asks_.find(name, asker);
		for (const KeptAsk::Range &range : kept_ask.ranges)
			result.repeated_asks.push_back(Ask{ .name = name,
				.offset = range.offset,
				.length = range.length,
				.priority = kept_ask.priority });
	}
	return result;
}

std::vector<KeptAskTable::EndedAsk> KeptAskProvider::take_ended(
	const std::vector<ValueName> &held_changed, const NodeRecord &node_record, Time now)
{
	std::vector<KeptAskTable::EndedAsk> ended = asks_.take_ended(held_changed, node_record, now);
	for (const KeptAskTable::EndedAsk &ended_ask : ended)
		erase_name(ended_ask.name, ended_ask.asker);
	return ended;
}

void KeptAskProvider::drop_step_asks(int32_t asker, const RequestId &request)
{
	for (const ValueName &name : asks_.drop_step_asks(asker, request))
		erase_name(name, asker);
}

void KeptAskProvider::on_run_changed()
{
	asks_.clear();
	names_by_asker_.clear();
}

}  // namespace protocol
