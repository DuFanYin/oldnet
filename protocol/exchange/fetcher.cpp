#include "protocol/exchange/fetcher.h"

#include <algorithm>
#include <array>
#include <optional>
#include <set>
#include <utility>

#include "protocol/base/formats.h"

namespace protocol {

Fetcher::Fetcher(const Env &env, const Verifier &verify, const PeerRecords &peer_records, const Placement &placement,
	HostedShard &hosted_shard, NodeStorage &storage, RequestHeaders &headers, Lane &lane, ChangeList &changes)
	: env_(env),
	  verify_(verify),
	  peer_records_(peer_records),
	  placement_(placement),
	  hosted_shard_(hosted_shard),
	  storage_(storage),
	  request_headers_(headers),
	  lane_(lane),
	  changes_(changes),
	  holders_(env, verify, peer_records, placement, hosted_shard)
{
}

void Fetcher::on_run_changed(const OnDemandValues *on_demand_values)
{
	if (run_fetch_)
		earlier_duplicate_counts_ += run_fetch_->table.duplicate_counts();
	run_fetch_.reset();
	on_demand_values_ = on_demand_values;
	if (on_demand_values)
		run_fetch_.emplace(&slots_, &changes_.arriving_changed);
	holders_.switch_request(on_demand_values ? &lane_.request() : nullptr);
	if (hook_)
		hook_->on_run_changed();
}

// ---- all local stores together

const FetchTable *Fetcher::find_table(LocalStore store) const
{
	switch (store) {
	case LocalStore::weights:
		return &weights_table_;
	case LocalStore::logs:
		return &headers_table_;
	case LocalStore::run:
		return run_fetch_ ? &run_fetch_->table : nullptr;
	}
	return nullptr;
}

FetchTable::DuplicateCounts Fetcher::duplicate_counts() const
{
	FetchTable::DuplicateCounts counts = earlier_duplicate_counts_;
	for (LocalStore store : all_local_stores)
		if (const FetchTable *fetch_table = find_table(store))
			counts += fetch_table->duplicate_counts();
	return counts;
}

size_t Fetcher::asked_name_count() const
{
	size_t names = 0;
	for (LocalStore store : all_local_stores)
		if (const FetchTable *fetch_table = find_table(store))
			names += fetch_table->size();
	return names;
}

uint64_t Fetcher::memory_bytes() const
{
	const uint64_t run_bytes = run_fetch_ ? run_fetch_->table.memory_bytes() : 0;
	return weights_table_.memory_bytes() + headers_table_.memory_bytes() + run_bytes;
}

uint64_t Fetcher::max_memory_bytes(const Layout &layout, const GroupConfig &group_config, int tokens)
{
	const uint64_t request_bytes = max_request_bytes(group_config.n_ctx) + piece_bytes;  // (and a parity)
	const uint64_t names = max_asked_names(layout, group_config, tokens);
	return FetchTable::max_memory_bytes(names) + (uint64_t)group_config.max_requesters * request_bytes;
}

bool Fetcher::is_fetched_with_slot(const ValueName &name) const
{
	for (LocalStore store : all_local_stores) {
		const FetchTable *fetch_table = find_table(store);
		if (const FetchState *fetch = fetch_table ? fetch_table->find(name) : nullptr)
			return needs_slot(fetch_table->missing_value(*fetch));
	}
	return false;
}

std::string Fetcher::describe_waiting(LocalStore store, uint64_t now) const
{
	const FetchTable *fetch_table = find_table(store);
	return fetch_table ? fetch_table->describe_waiting(now) : std::string();
}

// ---- asking

// The order matters. The headers leave out what the run is fetching, so the run comes before them.
// has_more_urgent_fetch looks at what the run asked for at the previous reconcile, so it comes before the run is
// updated.
OutgoingAsks Fetcher::make_asks(const ChangeList &changes, bool should_pull_first_copy, uint64_t now)
{
	const HostedShard &hosted_shard = hosted_shard_;
	OutgoingAsks out;

	const bool has_more_urgent_fetch = is_pulling_extra_copy(hosted_shard, should_pull_first_copy) && run_fetch_ &&
		run_fetch_->table.is_fetching(Priority::background);
	const int provider_count = std::clamp(holders_.count_nodes_to_pull_from(now), 1, env_.max_providers());
	const WeightsToFetch weights = find_weights_to_fetch(
		hosted_shard, weights_table_, provider_count, should_pull_first_copy, has_more_urgent_fetch);
	weights_table_.replace_all(weights.missing_values);
	ask_due_values(out, LocalStore::weights, changes.changed_nodes, now);

	if (run_fetch_) {
		update_run_missing(changes, weights.slot_count, now);
		ask_due_values(out, LocalStore::run, changes.changed_nodes, now);
	}

	header_sources_.drop_outdated(request_headers_);
	headers_table_.replace_all(find_header_values_to_fetch(
		peer_records_, request_headers_, header_sources_.sources(), find_table(LocalStore::run), now));
	ask_due_values(out, LocalStore::logs, changes.changed_nodes, now);

	if (hook_)
		out.refreshes = hook_->take_refreshes();
	return out;
}

// Runs at every reconcile while there is a run: each change is in the change list only once, and is applied here or
// nowhere. The missing inputs are laid out again only when their key differs (MissingValuesKey).
void Fetcher::update_run_missing(const ChangeList &changes, int weights_slot_count, uint64_t now)
{
	RunFetch &run_fetch = *run_fetch_;
	const Lane &lane = lane_;
	// Before ask_due_values: this can make a fetch due.
	limit_suspensions_for(changes.run_value_puts, now);
	const std::vector<int32_t> changed_nodes = holders_.update_nodes(changes.changed_nodes, now);
	if (hook_)
		hook_->on_nodes_changed(changed_nodes);
	const std::vector<ValueName> log_backfill =
		find_log_backfill(env_, lane, holders_.max_stage_log_step(), weights_slot_count);
	const RunContext run_context{ .lane = lane,
		.hosted_shard = hosted_shard_,
		.on_demand_values = *on_demand_values_,
		.request_holder = holders_.request_holder() };
	std::optional<std::vector<RunInput>> new_inputs;
	if (run_fetch.key.update(make_missing_values_key(run_context, placement_, log_backfill)))
		new_inputs = list_inputs_with_backfill(lane, hosted_shard_, log_backfill);
	run_fetch.inputs.update(run_context, new_inputs ? &*new_inputs : nullptr, changes, run_fetch.table);
	verify_.check([&] {
		return run_fetch.table.missing_values() ==
			find_missing_values(run_context, list_inputs_with_backfill(lane, hosted_shard_, log_backfill));
	}, "the run's missing values in the table differ from those computed from scratch");
}

void Fetcher::limit_suspensions_for(const std::vector<ValueName> &run_value_puts, uint64_t now)
{
	if (!hook_)
		return;
	FetchTable &fetch_table = run_fetch_->table;
	for (const ValueName &name : run_value_puts)
		for (const FetchHook::Deadline &deadline : hook_->on_value_stored(name, now))
			if (FetchState *fetch = fetch_table.find(deadline.name))
				fetch_table.limit_suspension(*fetch, deadline.at);
}

void Fetcher::ask_due_values(
	OutgoingAsks &out, LocalStore store, const std::vector<int32_t> &changed_nodes, uint64_t now)
{
	FetchTable &fetch_table = *find_table(store);
	const std::vector<ValueName> ended = fetch_table.take_ended();
	if (hook_)
		for (const ValueName &name : ended)
			hook_->on_fetch_ended(store, name);
	const std::vector<FetchState *> due = fetch_table.collect_due(changed_nodes, now, env_.retry_interval());
	verify_.check([&] { return fetch_table.verify_due(due, now, env_.retry_interval()); },
		"the fetches taken as due differ from those found by walking the whole list");
	for (FetchState *fetch : due)
		ask_value(out, store, *fetch, now);
}

void Fetcher::ask_value(OutgoingAsks &out, LocalStore store, FetchState &fetch, uint64_t now)
{
	FetchTable &fetch_table = *find_table(store);
	const MissingValue &missing_value = fetch_table.missing_value(fetch);
	const FetchState::LostPieces lost = fetch.take_lost_pieces(now);
	fetch.start_attempt(holders_.counterpart(missing_value), holders_.is_counterpart_silent(fetch, now), now);
	const FetchTarget target = take_target(store, fetch, now);

	// The partial sums of this sum are on their way (MissingValue::can_be_summed_here), and no node is known to
	// hold the sum: nobody is asked.
	const bool waits_for_partial_sums =
		missing_value.can_be_summed_here && !target.is_holder && fetch_table.are_partial_sums_expected(fetch);
	if (waits_for_partial_sums) {
		fetch_table.restart_retry_interval(fetch, now);
		return;
	}

	// Whether there is something the node has not been told: another priority, that pieces have arrived, or that
	// pieces were lost. Read before set_asked_node, which overwrites the priority.
	const bool loss_covers_all_missing = lost.covers_all_missing && lost.sender == target.node;
	const bool says_something_new = fetch.priority() != missing_value.priority ||
		fetch_table.find_assembly(missing_value.name) || loss_covers_all_missing;
	fetch_table.set_asked_node(fetch, target.node, target.role(), now);
	probe_other_nodes(out, missing_value, fetch, target.node, now);
	if (target.node == no_node)
		return;
	if (target.producer_choice.is_ask_kept && !says_something_new)
		wait_for_producer(out, store, fetch, target, now);
	else
		send_asks(out, store, fetch, target, lost, says_something_new, now);
}

void Fetcher::probe_other_nodes(OutgoingAsks &out, const MissingValue &missing_value, const FetchState &fetch,
	int32_t asked_node, uint64_t now) const
{
	// Ranges are pulled from as many nodes as answer and hold them. So every unresponsive node that may hold this
	// one is asked for an answer now, rather than when it next happens to talk to this node.
	if (is_stored_object(missing_value.name))
		probe_nodes(out, holders_.candidates_from_own_offset(missing_value), asked_node, now);
	// The same for the counterpart while another node is asked: once it answers, the next value can be asked from
	// it.
	if (asked_node != no_node && fetch.counterpart() != no_node)
		probe_nodes(out, { fetch.counterpart() }, asked_node, now);
}

void Fetcher::wait_for_producer(
	OutgoingAsks &out, LocalStore store, FetchState &fetch, const FetchTarget &target, uint64_t now)
{
	FetchTable &fetch_table = *find_table(store);
	const MissingValue &missing_value = fetch_table.missing_value(fetch);
	ask_extra_nodes(out, store, fetch,
		Ask{ .name = missing_value.name,
			.offset = 0,
			.length = env_.timing.window_bytes(peer_records_.link_to(target.node)),
			.only_if_held = true,
			.priority = missing_value.priority },
		now);
	// Whatever the hook says, a suspension lasts at most one refresh interval.
	if (target.producer_choice.suspended_until != 0)
		fetch_table.suspend_until(
			fetch, std::min(target.producer_choice.suspended_until, now + env_.timing.refresh_interval));
}

void Fetcher::send_asks(OutgoingAsks &out, LocalStore store, FetchState &fetch, const FetchTarget &target,
	const FetchState::LostPieces &lost, bool says_something_new, uint64_t now)
{
	FetchTable &fetch_table = *find_table(store);
	const MissingValue &missing_value = fetch_table.missing_value(fetch);
	const Link &link = peer_records_.link_to(target.node);
	for (const Ask &ask : fetch_table.make_asks(fetch, env_.timing.window_bytes(link), lost))
		out.add(target.node, ask);
	if (needs_slot(missing_value))
		slots_.take_slot(target.node, now, now + env_.timing.provider_slot_expires_after(link));
	if (target.producer_choice.node != no_node)
		for (const Ask &ask : hook_->take_asks_to_repeat(store, missing_value, fetch, says_something_new, now))
			out.add(target.node, ask);
	ask_extra_nodes(out, store, fetch,
		Ask{ .name = missing_value.name,
			.offset = fetch.window_offset(),
			.length = fetch.window_length(),
			.only_if_held = true,
			.priority = missing_value.priority },
		now);
}

void Fetcher::probe_nodes(
	OutgoingAsks &out, const std::vector<int32_t> &nodes, int32_t excluded_node, uint64_t now) const
{
	for (int32_t node : nodes)
		if (node != excluded_node && holders_.should_probe(node, now))
			out.add_probe(node);
}

FetchTarget Fetcher::choose_target(LocalStore store, const FetchState &fetch, uint64_t now) const
{
	const MissingValue &missing_value = find_table(store)->missing_value(fetch);
	const FetchTarget target = choose_provider(holders_, missing_value, fetch, slots_, now);
	if (target.node != no_node || missing_value.only_from_likely_holder)
		return target;
	if (hook_ && !needs_slot(missing_value)) {
		const FetchHook::ProducerChoice choice = hook_->choose_producer(store, missing_value, fetch, now);
		if (choice.node != no_node)
			return FetchTarget(choice);
	}
	// An input of the head's partial sum, which likely_holder asked this node to make. That node has the input or
	// will have it shortly. While it answers, it is asked, and there is no round through the candidates.
	if (missing_value.likely_holder != no_node && env_.graph.is_head_input(missing_value.name) &&
		holders_.can_be_asked(missing_value.likely_holder, now))
		return FetchTarget(missing_value.likely_holder);
	return FetchTarget(holders_.next_candidate(missing_value, fetch, slots_, now));
}

FetchTarget Fetcher::take_target(LocalStore store, FetchState &fetch, uint64_t now)
{
	FetchTarget target = choose_target(store, fetch, now);
	if (target.round_done) {
		fetch.start_new_round();
		const bool is_retry_due = now - fetch.last_asked_at() >= env_.retry_interval();
		target = is_retry_due ? choose_target(store, fetch, now) : FetchTarget();
	}
	if (target.round_done)
		fetch.set_cursor({});
	else if (target.cursor)
		fetch.set_cursor(*target.cursor);
	fetch.set_waits_for_slot(target.waits_for_slot);
	return target;
}

void Fetcher::ask_extra_nodes(
	OutgoingAsks &out, LocalStore store, FetchState &fetch, const Ask &extra_ask, uint64_t now)
{
	const MissingValue &missing_value = find_table(store)->missing_value(fetch);
	// A value that needs a slot is asked from one node at a time.
	if (!hook_ || fetch.is_from_holder() || needs_slot(missing_value))
		return;
	const FetchHook::ExtraSearch search = hook_->choose_extra_search(store, missing_value, fetch, now);
	if (search.likely_nodes)
		for (int32_t node : holders_.likely_other_holders(missing_value, fetch, now))
			out.add(node, extra_ask);
	if (!search.next_candidate)
		return;
	// One try may only end the round, and one may find the counterpart, which is not asked here.
	constexpr int max_tries = 3;
	for (int i = 0; i < max_tries; i++) {
		const Holders::NextCandidate next = holders_.next_extra_candidate(missing_value, fetch, slots_, now);
		fetch.set_cursor(next.round_done ? Placement::CandidateCursor{} : next.cursor);
		if (next.node != no_node && next.node != fetch.counterpart()) {
			out.add(next.node, extra_ask);
			return;
		}
	}
}

// ---- what comes

// Each local store is checked only after the one before has taken the piece: a token that is now in the headers is no
// longer missing for the run.
Fetcher::PieceResult Fetcher::take_piece(
	const Piece &piece, int32_t sender, const Incarnation &incarnation, uint64_t now)
{
	PieceResult result;
	for (LocalStore store : all_local_stores) {
		if (!find_table(store) || !accepts_name(store, piece.name, lane_, request_headers_))
			continue;
		const PieceResult store_result = take_piece_for(store, piece, sender, incarnation, now);
		result.is_accepted |= store_result.is_accepted;
		result.needs_reconcile |= store_result.needs_reconcile;
	}
	return result;
}

Fetcher::PieceResult Fetcher::take_piece_for(
	LocalStore store, const Piece &piece, int32_t sender, const Incarnation &incarnation, uint64_t now)
{
	FetchTable &fetch_table = *find_table(store);
	const uint64_t jitter_span = peer_records_.link_to(sender).jitter_ns;
	FetchTable::PieceResult result = fetch_table.take_piece(piece, sender, incarnation, now, jitter_span);
	if (!result.is_accepted)
		return {};
	if (hook_)
		for (const FetchHook::Deadline &deadline : hook_->on_piece(store, piece.name, result, sender, now))
			fetch_table.set_loss_deadline(deadline.name, deadline.at, sender);
	const FetchState *fetch = fetch_table.find(piece.name);
	const bool is_due = fetch && fetch->is_due_now();
	const bool needs_reconcile = result.whole || is_due || fetch_table.is_loss_due(now);
	if (result.whole)
		store_value(store, piece.name, std::move(*result.whole));
	return PieceResult{ .is_accepted = true, .needs_reconcile = needs_reconcile };
}

void Fetcher::store_value(LocalStore store, const ValueName &name, std::vector<char> &&bytes)
{
	switch (store) {
	case LocalStore::weights:
		hosted_shard_.write_range(name, std::move(bytes), storage_);
		break;
	case LocalStore::logs:
		request_headers_.store_value(name, std::move(bytes));
		break;
	case LocalStore::run:
		lane_.store_value(name, std::move(bytes));
		break;
	}
}

// By priority: how far apart two answers of a node must be to be compared (FetchTable::record_answer).
static std::array<uint64_t, priority_count> min_answer_comparison_gaps(const Timing &timing, const Link &link)
{
	std::array<uint64_t, priority_count> min_gaps{};
	for (Priority priority : { Priority::step, Priority::background, Priority::extra_copy })
		min_gaps[(size_t)priority] = timing.min_answer_comparison_gap(link, priority);
	return min_gaps;
}

void Fetcher::record_answers(const Datagram &datagram)
{
	const FetchHook::AnswerSource source{
		.node = datagram.sender, .incarnation = datagram.stamp.incarnation, .echo = datagram.echo.time
	};
	const std::array<uint64_t, priority_count> min_gaps =
		min_answer_comparison_gaps(env_.timing, peer_records_.link_to(datagram.sender));
	for (const Answer &answer : datagram.answers)
		for (LocalStore store : all_local_stores) {
			FetchTable *fetch_table = find_table(store);
			if (!fetch_table || !accepts_name(store, answer.name, lane_, request_headers_))
				continue;
			if (hook_)
				hook_->on_answer(store, answer, source);
			fetch_table->record_answer(answer, datagram.sender, datagram.stamp, min_gaps);
		}
	if (datagram.kept_ask_refresh_answer && hook_)
		hook_->on_answer(*datagram.kept_ask_refresh_answer, source);
}

}  // namespace protocol
