#include "protocol/exchange/fetcher.h"

#include <algorithm>
#include <array>
#include <optional>
#include <set>
#include <utility>

#include "protocol/base/formats.h"

namespace protocol {

Fetcher::Fetcher(const Env &env, const Verifier &verify, const PeerRecords &peer_records, const Placement &placement,
	const Liveness &liveness, StoredObjects &stored_objects, const HostedShard &hosted_shard, NodeStorage &storage,
	RequestHeaders &headers, Logs &logs, Lane &lane)
	: env_(env),
	  verify_(verify),
	  peer_records_(peer_records),
	  stored_objects_(stored_objects),
	  hosted_shard_(hosted_shard),
	  storage_(storage),
	  request_headers_(headers),
	  logs_(logs),
	  lane_(lane),
	  holders_(env, verify, peer_records, placement, liveness, hosted_shard, slots_)
{
}

void Fetcher::on_run_changed(const OnDemandValues *on_demand_values)
{
	if (run_fetch_)
		earlier_duplicate_counts_ += run_fetch_->table.duplicate_counts();
	run_fetch_.reset();
	on_demand_values_ = on_demand_values;
	if (on_demand_values)
		run_fetch_.emplace(&slots_);
	holders_.switch_request(on_demand_values ? &lane_.request() : nullptr);
	if (hook_)
		hook_->on_run_changed();
}

// ---- all local places together

FetchTable::DuplicateCounts Fetcher::duplicate_counts() const
{
	FetchTable::DuplicateCounts counts = earlier_duplicate_counts_;
	for (LocalPlace local_place : all_local_places)
		if (const FetchTable *fetch_table = find_table(local_place))
			counts += fetch_table->duplicate_counts();
	return counts;
}

size_t Fetcher::asked_name_count() const
{
	size_t names = 0;
	for (LocalPlace local_place : all_local_places)
		if (const FetchTable *fetch_table = find_table(local_place))
			names += fetch_table->size();
	return names;
}

uint64_t Fetcher::memory_bytes() const
{
	const uint64_t run_bytes = run_fetch_ ? run_fetch_->table.memory_bytes() : 0;
	return stored_objects_table_.memory_bytes() + headers_table_.memory_bytes() + run_bytes;
}

uint64_t Fetcher::max_memory_bytes(
	const Layout &layout, const GroupConfig &group_config, int tokens, uint64_t more_for_storage_names)
{
	const uint64_t kept_parity_bytes = piece_bytes;
	const uint64_t request_bytes = max_request_bytes(group_config.n_ctx) + kept_parity_bytes;
	const uint64_t names = max_asked_names(layout, group_config, tokens, more_for_storage_names);
	return FetchTable::max_memory_bytes(names, group_config.range_bytes) +
		static_cast<uint64_t>(group_config.max_requesters) * request_bytes;
}

bool Fetcher::is_fetched_with_slot(const ValueName &name) const
{
	for (LocalPlace local_place : all_local_places) {
		const FetchTable *fetch_table = find_table(local_place);
		if (const FetchState *fetch = fetch_table ? fetch_table->find(name) : nullptr)
			return needs_slot(fetch_table->missing_value(*fetch));
	}
	return false;
}

std::string Fetcher::describe_waiting(LocalPlace local_place, Time now) const
{
	const FetchTable *fetch_table = find_table(local_place);
	return fetch_table ? fetch_table->describe_waiting(now) : std::string();
}

// ---- asking

bool Fetcher::lacks_more_urgent(const MoreForStorage &more_for_storage) const
{
	const RequestRun *run = lane_.run();
	if (run && run->lacks_log_values(holders_.max_stage_log_step(), env_.max_providers()))
		return true;
	const auto is_found_nowhere = [&](const MissingValue &missing_value) {
		const FetchState *fetch = stored_objects_table_.find(missing_value.name);
		return fetch && fetch->is_found_nowhere();
	};
	const std::vector<MissingValue> &values = more_for_storage.missing_values;
	const bool is_hopeless = !values.empty() && std::ranges::all_of(values, is_found_nowhere);
	return more_for_storage.priority != Priority::extra_copy && !is_hopeless;
}

// The order matters: the run's log backfill gets the provider slots that the weights leave, and the headers leave out
// what the run is fetching. So lacks_more_urgent goes by the other nodes' logs as of the previous reconcile.
OutgoingAsks Fetcher::prepare_asks(
	const ChangeList &changes, const ShardPeers &shard_peers, const MoreForStorage &more_for_storage, Time now)
{
	OutgoingAsks out;

	const Priority weights_priority = pull_priority(hosted_shard_, shard_peers.should_pull_first_copy());
	const bool has_more_urgent = lacks_more_urgent(more_for_storage);
	const int provider_count = std::clamp(holders_.count_nodes_to_pull_from(now), 1, env_.max_providers());
	const WeightsToFetch weights = find_weights_to_fetch(
		hosted_shard_, stored_objects_table_, provider_count, weights_priority, has_more_urgent);
	// What only adds a copy waits for the run, as an extra copy of weights does, and for the weights too.
	const bool may_start = more_for_storage.priority != Priority::extra_copy ||
		(!has_more_urgent && weights.missing_values.empty());
	std::vector<MissingValue> missing_values = weights.missing_values;
	for (const MissingValue &missing_value : more_for_storage.missing_values)
		if (may_start || stored_objects_table_.find(missing_value.name))
			missing_values.push_back(missing_value);
	stored_objects_table_.replace_all(missing_values);
	ask_due_values(out, LocalPlace::stored_objects, changes.changed_nodes, now);

	if (run_fetch_) {
		update_run_missing(out, changes, weights.slot_count, now);
		ask_due_values(out, LocalPlace::run, changes.changed_nodes, now);
	}

	header_sources_.drop_outdated(request_headers_);
	headers_table_.replace_all(find_header_values_to_fetch(
		peer_records_, request_headers_, header_sources_.sources(), find_table(LocalPlace::run), now));
	ask_due_values(out, LocalPlace::logs, changes.changed_nodes, now);

	if (hook_)
		out.refreshes = hook_->take_refreshes();
	return out;
}

// Runs at every reconcile while there is a run: each change is in the change list only once, and is applied here or
// nowhere.
void Fetcher::update_run_missing(OutgoingAsks &out, const ChangeList &changes, int weights_slot_count, Time now)
{
	RunFetch &run_fetch = *run_fetch_;
	const RequestRun &run = *lane_.run();
	limit_suspensions_for(changes.run_value_puts, now);
	const std::vector<int32_t> changed_nodes = holders_.update_nodes(changes.changed_nodes, now);
	if (hook_)
		hook_->on_nodes_changed(changed_nodes);
	holders_.update_is_holding_up(
		lane_.record().kv_cache_step, request_headers_.last_token_step(lane_.request()), now);
	for (int32_t node : holders_.nodes_to_ask_how_far(now))
		out.add_probe(node);
	for (int32_t node : holders_.nodes_to_ask_for_log(lane_.record().log_progress.shared_through,
		     request_headers_.last_token_step(lane_.request()), now))
		out.add_probe(node);
	const std::vector<ValueName> log_backfill = find_log_backfill(
		env_, run, holders_.max_stage_log_step(), weights_slot_count, holders_.is_holding_up());
	const Priority backfill_priority = holders_.is_holding_up() ? Priority::step : Priority::background;
	const RunContext run_context{ .run = run,
		.hosted_shard = hosted_shard_,
		.on_demand_values = *on_demand_values_,
		.request_holder = holders_.request_holder() };
	std::optional<std::vector<RunInput>> new_inputs;
	if (run_fetch.key.update(make_missing_values_key(run_context, log_backfill, backfill_priority)))
		new_inputs = list_inputs_with_backfill(run, hosted_shard_, log_backfill, backfill_priority);
	run_fetch.inputs.update(run_context, new_inputs ? &*new_inputs : nullptr, changes, run_fetch.table);
	verify_.check([&] {
		return run_fetch.table.missing_values() ==
			find_missing_values(run_context,
				list_inputs_with_backfill(run, hosted_shard_, log_backfill, backfill_priority));
	}, "the run's missing values in the table differ from those computed from scratch");
}

void Fetcher::limit_suspensions_for(const std::vector<ValueName> &run_value_puts, Time now)
{
	if (!hook_)
		return;
	FetchTable &fetch_table = run_fetch_->table;
	for (const ValueName &name : run_value_puts)
		for (const FetchHook::Deadline &deadline : hook_->on_value_put(name, now))
			if (FetchState *fetch = fetch_table.find(deadline.name))
				fetch_table.limit_suspension(*fetch, deadline.at);
}

void Fetcher::ask_due_values(
	OutgoingAsks &out, LocalPlace local_place, const std::vector<int32_t> &changed_nodes, Time now)
{
	FetchTable &fetch_table = *find_table(local_place);
	const std::vector<ValueName> ended = fetch_table.take_ended();
	if (hook_)
		for (const ValueName &name : ended)
			hook_->on_fetch_ended(local_place, name);
	const std::vector<FetchState *> due = fetch_table.collect_due(changed_nodes, now, retry_interval());
	verify_.check([&] { return fetch_table.verify_due(due, now, retry_interval()); },
		"the fetches taken as due differ from those found by walking the whole list");
	for (FetchState *fetch : due)
		ask_value(Attempt{ .out = out,
			.local_place = local_place,
			.fetch_table = fetch_table,
			.fetch = *fetch,
			.missing_value = fetch_table.missing_value(*fetch),
			.now = now });
}

void Fetcher::ask_value(const Attempt &attempt)
{
	FetchTable &fetch_table = attempt.fetch_table;
	FetchState &fetch = attempt.fetch;
	const MissingValue &missing_value = attempt.missing_value;
	const Time now = attempt.now;
	const FetchState::LostPieces lost = fetch.take_lost_pieces(now);
	fetch.start_attempt(holders_.counterpart(missing_value), holders_.pairing(missing_value),
		holders_.is_counterpart_silent(fetch, now), now);
	const FetchTarget target = take_target(attempt);

	// Whether there is something the node asked has not been told: another priority, that pieces have arrived, or
	// that pieces were lost. Read before set_asked_node, which overwrites the priority.
	const bool loss_covers_all_missing = lost.covers_all_missing && lost.sender == target.node;
	const bool says_something_new = fetch.priority() != fetch.priority_for(missing_value, target.node) ||
		fetch_table.find_assembly(missing_value.name) || loss_covers_all_missing;
	fetch_table.set_asked_node(fetch, target.node, target.role, now);
	probe_other_nodes(attempt, target.node);
	if (target.node == no_node)
		return;
	if (target.producer_choice.is_ask_kept && !says_something_new)
		wait_for_producer(attempt, target);
	else
		send_asks(attempt, target, lost, says_something_new);
}

void Fetcher::probe_other_nodes(const Attempt &attempt, int32_t asked_node) const
{
	// Ranges are pulled from as many nodes as are known to hold them. So every nearby candidate that is silent is
	// asked whether it is there, not only the node the range is asked from.
	if (is_range(attempt.missing_value.name))
		probe_nodes(attempt.out, holders_.candidates_from_own_offset(attempt.missing_value), asked_node,
			attempt.now);
	// The counterpart is asked too while another node is asked for the value: once it answers, the next value can
	// be asked from it.
	const int32_t counterpart = attempt.fetch.counterpart();
	if (asked_node != no_node && counterpart != no_node)
		probe_nodes(attempt.out, { counterpart }, asked_node, attempt.now);
}

void Fetcher::wait_for_producer(const Attempt &attempt, const FetchTarget &target)
{
	ask_extra_nodes(attempt, 0, env_.timing.window_bytes(env_.config.link));
	if (target.producer_choice.suspended_until.is_set())
		attempt.fetch_table.suspend_until(attempt.fetch,
			std::min(target.producer_choice.suspended_until, attempt.now + env_.timing.refresh_interval));
}

void Fetcher::send_asks(
	const Attempt &attempt, const FetchTarget &target, const FetchState::LostPieces &lost, bool says_something_new)
{
	const Link &link = env_.config.link;
	const Time now = attempt.now;
	for (const Ask &ask : attempt.fetch_table.prepare_asks(attempt.fetch, env_.timing.window_bytes(link), lost))
		attempt.out.add(target.node, ask);
	if (needs_slot(attempt.missing_value))
		slots_.take_slot(target.node, now, now + env_.timing.provider_slot_expires_after(link));
	if (target.producer_choice.node != no_node)
		for (const Ask &ask : hook_->take_asks_to_repeat(
			     attempt.local_place, attempt.missing_value, attempt.fetch, says_something_new, now))
			attempt.out.add(target.node, ask);
	ask_extra_nodes(attempt, attempt.fetch.window_offset(), attempt.fetch.window_length());
}

void Fetcher::probe_nodes(OutgoingAsks &out, const std::vector<int32_t> &nodes, int32_t excluded_node, Time now) const
{
	for (int32_t node : nodes)
		if (node != excluded_node && holders_.should_probe(node, now))
			out.add_probe(node);
}

FetchTarget Fetcher::choose_target(const Attempt &attempt) const
{
	const MissingValue &missing_value = attempt.missing_value;
	const FetchState &fetch = attempt.fetch;
	const Time now = attempt.now;
	const bool is_due_soon = missing_value.can_be_summed_here
		? attempt.fetch_table.are_partial_sums_expected(fetch)
		: holders_.will_counterpart_produce_soon(missing_value, fetch, now);
	const FetchTarget target = choose_provider(holders_, missing_value, fetch, is_due_soon, now);
	if (target.node != no_node || missing_value.only_from_likely_holder)
		return target;
	if (holders_.is_holder_full(missing_value, fetch, now))
		return FetchTarget{ .waits_for_slot = true };
	// The sum is being added up here.
	if (missing_value.can_be_summed_here && is_due_soon)
		return FetchTarget();
	// A node that holds the value had no place for the ask (FetchState::has_full_holder): what is waited for is a
	// place, so the ask is not left with a node that will produce the value. The round goes on, for a holder that
	// this node does not know of, and asks only for what is held (FetchTable::prepare_asks).
	if (hook_ && !needs_slot(missing_value) && !fetch.has_full_holder()) {
		const FetchHook::ProducerChoice choice =
			hook_->choose_producer(attempt.local_place, missing_value, fetch, now);
		if (choice.node != no_node)
			return target_of(choice);
	}
	// likely_holder asked this node for the head's partial sum, so it has the input or will have it shortly. While
	// it can be asked, no other candidate is tried.
	if (missing_value.likely_holder != no_node && env_.graph.is_head_input(missing_value.name) &&
		holders_.can_be_asked(missing_value.likely_holder, now))
		return target_at(missing_value.likely_holder);
	return target_of(holders_.next_candidate(missing_value, fetch, now));
}

FetchTarget Fetcher::take_target(const Attempt &attempt)
{
	FetchState &fetch = attempt.fetch;
	FetchTarget target = choose_target(attempt);
	if (target.round_done) {
		fetch.start_new_round();
		const bool is_retry_due = attempt.now - fetch.last_asked_at() >= retry_interval();
		target = is_retry_due ? choose_target(attempt) : FetchTarget();
	}
	if (target.round_done)
		fetch.start_new_round();
	else if (target.cursor)
		fetch.set_cursor(*target.cursor);
	fetch.set_waits_for_slot(target.waits_for_slot);
	fetch.set_is_asked_past_stop(target.is_past_stop);
	return target;
}

void Fetcher::ask_extra_nodes(const Attempt &attempt, uint32_t window_offset, uint32_t window_length)
{
	const MissingValue &missing_value = attempt.missing_value;
	FetchState &fetch = attempt.fetch;
	const Time now = attempt.now;
	// A value that needs a slot is asked from one node at a time.
	if (!hook_ || fetch.is_from_holder() || needs_slot(missing_value))
		return;
	const auto extra_ask_to = [&](int32_t node) {
		return Ask{ .name = missing_value.name,
			.offset = window_offset,
			.length = window_length,
			.only_if_held = true,
			.priority = fetch.priority_for(missing_value, node) };
	};
	const FetchHook::ExtraSearch search = hook_->find_extra_search(attempt.local_place, missing_value, fetch, now);
	if (!search.is_due)
		return;
	fetch.set_extra_asked_node(search.holder);
	if (search.holder != no_node) {
		attempt.out.add(search.holder, extra_ask_to(search.holder));
		return;
	}
	// One try may only end the round.
	constexpr int max_tries = 2;
	for (int i = 0; i < max_tries; i++) {
		const Holders::NextCandidate next = holders_.next_extra_candidate(missing_value, fetch, now);
		if (next.round_done)
			fetch.start_new_round();
		else
			fetch.set_cursor(next.cursor);
		if (next.node != no_node) {
			attempt.out.add(next.node, extra_ask_to(next.node));
			return;
		}
	}
}

// ---- what comes

// Each local place is checked only after the one before has taken the piece: a token that has reached the headers is
// not missing for the run.
Fetcher::PieceResult Fetcher::take_piece(const Piece &piece, int32_t sender, const Incarnation &incarnation, Time now)
{
	PieceResult result;
	for (LocalPlace local_place : all_local_places) {
		if (!find_table(local_place) || !can_use(local_place, piece.name, lane_, request_headers_))
			continue;
		const PieceResult put_result = take_piece_for(local_place, piece, sender, incarnation, now);
		result.is_used |= put_result.is_used;
		result.needs_reconcile |= put_result.needs_reconcile;
	}
	return result;
}

Fetcher::PieceResult Fetcher::take_piece_for(
	LocalPlace local_place, const Piece &piece, int32_t sender, const Incarnation &incarnation, Time now)
{
	FetchTable &fetch_table = *find_table(local_place);
	const Duration max_jitter = env_.config.link.max_jitter;
	FetchTable::PieceResult result = fetch_table.take_piece(piece, sender, incarnation, now, max_jitter);
	if (!result.is_used)
		return {};
	if (hook_)
		for (const FetchHook::Deadline &deadline :
			hook_->on_piece(local_place, piece.name, result, sender, now))
			fetch_table.set_loss_deadline(deadline.name, deadline.at, sender);
	const FetchState *fetch = fetch_table.find(piece.name);
	const bool is_due = fetch && fetch->is_due_now();
	const bool needs_reconcile = result.whole || is_due || fetch_table.is_loss_due(now);
	if (result.whole)
		put_value(local_place, piece.name, std::move(result));
	return PieceResult{ .is_used = true, .needs_reconcile = needs_reconcile };
}

void Fetcher::put_value(LocalPlace local_place, const ValueName &name, FetchTable::PieceResult &&piece_result)
{
	std::vector<char> &bytes = *piece_result.whole;
	switch (local_place) {
	case LocalPlace::stored_objects:
		if (is_range(name))
			// What waits for a range waits for its object to be loaded: the writes and the load take turns.
			stored_objects_.write_range(
				name, std::move(bytes), std::max(piece_result.priority, Priority::background));
		else
			logs_.put(LogId{ name.request, piece_result.log_stage }, name, share(std::move(bytes)),
				storage_, LoggedFor::snapshot);
		break;
	case LocalPlace::logs:
		request_headers_.put_value(name, std::move(bytes));
		break;
	case LocalPlace::run:
		lane_.run()->put_value(name, std::move(bytes));
		break;
	}
}

// By priority: how far apart two answers of a node must be to be compared (FetchTable::record_answer).
static ByPriority<Duration> min_answer_comparison_gaps(const Timing &timing, const Link &link)
{
	ByPriority<Duration> min_gaps;
	for (Priority priority : all_priorities)
		min_gaps[priority] = timing.min_answer_comparison_gap(link, priority);
	return min_gaps;
}

void Fetcher::record_answers(const Datagram &datagram)
{
	const FetchHook::AnswerSource source{
		.node = datagram.sender, .incarnation = datagram.stamp.incarnation, .echo = datagram.echo.time
	};
	const ByPriority<Duration> min_gaps = min_answer_comparison_gaps(env_.timing, env_.config.link);
	for (const Answer &answer : datagram.answers)
		for (LocalPlace local_place : all_local_places) {
			FetchTable *fetch_table = find_table(local_place);
			if (!fetch_table || !can_use(local_place, answer.name, lane_, request_headers_))
				continue;
			if (hook_)
				hook_->on_answer(local_place, answer, source);
			fetch_table->record_answer(answer, datagram.sender, datagram.stamp, min_gaps);
		}
	if (datagram.kept_ask_refresh_answer && hook_)
		hook_->on_answer(*datagram.kept_ask_refresh_answer, source);
}

}  // namespace protocol
