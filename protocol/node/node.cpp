// A node's loop: where each input goes, what the node does then (reconcile), where a run in its lane begins and ends,
// and how the node moves to another shard. What it hears and says is in messages.cpp.
#include "protocol/node/node.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <variant>

namespace protocol {

namespace {

Env make_env(const Layout &layout, const ModelShape &model, const Settings &settings, int32_t id)
{
	const GroupConfig group_config = make_group_config(settings, model);
	const Timing timing = make_timing(settings, layout.P, group_config);
	return Env{ .id = id,
		.layout = layout,
		.config = group_config,
		.timing = timing,
		.group_id = make_group_id(layout, group_config, timing) };
}

void print_mismatch(int32_t node, const std::string &what)
{
	std::fputs(std::format("node {}: {}\n", node, what).c_str(), stderr);
}

}  // namespace

Node::Node(const Layout &layout, const ModelShape &model, const Settings &settings, int32_t id, NodeNetwork &network,
	ComputeSide &compute, NodeStorage &storage)
	: env(make_env(layout, model, settings, id)),
	  network_(network),
	  compute_(compute),
	  storage_(storage),
	  verifier_(settings.verify != 0, [id](const std::string &what) { print_mismatch(id, what); }),
	  membership_(env, changes_.changed_nodes),
	  uplink_(env.timing, env.own_link,
		  make_optimizations(settings).parity ? env.timing.max_parity_group(env.own_link) : 0,
		  env.config.range_bytes),
	  stored_objects_(env, storage_),
	  hosted_shard_(env, stored_objects_),
	  request_headers_(logs_, storage_, env.config.n_ctx, changes_.new_header_values),
	  request_reporter_(layout.N),
	  lane_(env, verifier_, hosted_shard_, compute_, storage_, logs_, request_headers_, stored_objects_, changes_),
	  local_values_(env, lane_, request_headers_, logs_, hosted_shard_, stored_objects_, storage_,
		  max_step_value_bytes(env.config.model, settings.chunk_len), changes_),
	  provider_(env, verifier_, uplink_, local_values_),
	  fetcher_(env, verifier_, membership_.peer_records(), membership_.placement(), membership_.liveness(),
		  stored_objects_, hosted_shard_, storage_, request_headers_, logs_, lane_),
	  snapshots_(env, verifier_, stored_objects_, hosted_shard_, request_headers_, lane_)
{
	if (make_optimizations(settings).kept_asks) {
		provider_.attach(&kept_ask_provider_.emplace(env, verifier_, local_values_));
		fetcher_.attach(&kept_ask_fetcher_.emplace(
			env, membership_.peer_records(), lane_, hosted_shard_, request_headers_, fetcher_));
	}
}

void Node::start(Time now, Incarnation incarnation, const std::set<int32_t> &stored_shards,
	const std::set<int32_t> &stored_tables)
{
	now_ = now;
	membership_.start_process(now, incarnation);
	stored_objects_.restore(stored_shards, stored_tables, storage_.stored_snapshots());
	const std::vector<StoredLog> stored_logs = storage_.stored_logs();
	logs_.restore(stored_logs);
	request_headers_.restore(storage_.stored_marks(), stored_logs);
	hosted_shard_.move_to_shard(env.layout.home_shard(env.id));
	// As in move_to_shard: it has heard nobody yet, and takes the others to be where the layout has them.
	shard_peers_ = find_shard_peers(env, membership_, hosted_shard_.current_shard(), {}, now);
	refresh_at_ = gossip_at_ = now;
	// It goes on from what its storage holds.
	reconcile();
}

// ---- what comes in

void Node::input(Time now, DatagramInput &&datagram)
{
	now_ = std::max(now_, now);
	membership_.set_reading_lag(datagram.waited);
	receive_datagram(datagram.sender, std::move(datagram.bytes));
}

void Node::input(Time now, WakeupInput wakeup)
{
	now_ = std::max(now_, now);
	if (wakeup == WakeupInput::link)
		use_free_uplink();
	else
		tick();
}

void Node::input(Time now, ComputeAnswer &&answer)
{
	now_ = std::max(now_, now);
	if (std::visit([&](auto &computed) { return take(computed); }, answer))
		reconcile();
}

bool Node::take(PartialSumComputed &partial_sum)
{
	RequestRun *run = current_run(partial_sum.ticket, AnswerScope::step);
	if (run)
		run->on_partial_sum(partial_sum.ticket.step, partial_sum.allreduce, std::move(partial_sum.bytes));
	return run != nullptr;
}

bool Node::take(SumComputed &sum)
{
	RequestRun *run = current_run(sum.ticket, AnswerScope::kv_cache);
	if (run)
		run->on_sum(sum.ticket.step, sum.allreduce, std::move(sum.bytes));
	return run != nullptr;
}

bool Node::take(StageOutputComputed &output)
{
	RequestRun *run = current_run(output.ticket, AnswerScope::kv_cache);
	if (run)
		run->on_stage_output(output.ticket.step, std::move(output.hidden_state));
	return run != nullptr;
}

bool Node::take(StepDone &done)
{
	RequestRun *run = current_run(done.ticket, AnswerScope::step);
	if (run) {
		run->on_step_done(done.ticket.step, done.result);
		snapshots_.take_after(*run, done.ticket.step, compute_);
	}
	return run != nullptr;
}

bool Node::take(HeadPartialSumComputed &head)
{
	// The value is of the shard whose weights produced it, so those must still be loaded.
	RequestRun *run = current_run(head.ticket, AnswerScope::run);
	if (!run || hosted_shard_.loaded_shard() == no_shard)
		return false;
	run->put_on_demand_value(on_demand_values_->finish_head(head.ticket.step, now_), std::move(head.entry));
	return true;
}

bool Node::take(KvCacheLost &lost)
{
	if (!current_run(lost.ticket, AnswerScope::kv_cache))
		return false;
	lane_.drop_kv_cache();
	return true;
}

// A load fails when the storage has no weights of a shard that the node took it to hold. So what the node says it holds
// is not so: the storage counts as lost, as with a read that fails.
bool Node::take(ShardLoaded &loaded)
{
	if (loaded.ok)
		return hosted_shard_.finish_load(loaded.load_epoch);
	if (loaded.load_epoch == hosted_shard_.load_epoch())
		storage_.wipe_and_restart();
	return false;
}

bool Node::take(SnapshotSaved &saved)
{
	stored_objects_.record_stored(saved.snapshot, saved.bytes);
	return true;
}

// A snapshot that is held and cannot be read is a read that fails, too.
bool Node::take(KvCacheLoaded &loaded)
{
	RequestRun *run = current_run(loaded.ticket, AnswerScope::kv_cache);
	if (!run || run->kv_cache().installing_step != loaded.ticket.step)
		return false;
	if (!loaded.ok && stored_objects_.holds(loaded.snapshot)) {
		storage_.wipe_and_restart();
		return false;
	}
	run->on_kv_cache_loaded(loaded.ticket.step, loaded.ok);
	return true;
}

// If the storage cannot read a value it holds, the node cannot provide what it said it holds, and a log with a step
// missing cannot rebuild a KV cache past that step. So the whole storage counts as lost, and the process comes back as
// a wiped node does (spec/decisions/log-replay-partial-view: AfterUnreadableStep).
void Node::input(Time now, StorageAnswer &&answer)
{
	now_ = std::max(now_, now);
	if (std::visit([&](auto &stored) { return take(stored); }, answer))
		reconcile();
}

bool Node::take(RangeRead &read)
{
	// One dropped before its turn to be read came was not there to be read.
	if (!read.ok && stored_objects_.holds(read.range)) {
		storage_.wipe_and_restart();
		return false;
	}
	local_values_.finish_range_read(read.range, read.ok, std::move(read.data), now_);
	return true;
}

bool Node::take(RangeWritten &written)
{
	stored_objects_.record_range_written(written);
	return true;
}

bool Node::take(RowsRead &read)
{
	if (!read.ok) {
		storage_.wipe_and_restart();
		return false;
	}
	local_values_.finish_rows_read(read.rows, std::move(read.data), now_);
	return true;
}

// The node does not reconcile for a written value. What it decides by them (RequestRun::log_values_to_fetch,
// RequestRun::start_step) is looked at in its next reconcile, a tick later at most.
bool Node::take(LogWritten &written)
{
	// The request's last token: the lane may be done with the request.
	if (is_header_log(written.log))
		return request_headers_.record_token_written(written.log, written.value);
	if (Log *log = logs_.find(written.log))
		log->record_written(written.value);
	return false;
}

bool Node::take(MarkWritten &written)
{
	const RequestHeaders::MarkEffect effect = request_headers_.record_mark_written(written.mark);
	if (effect != RequestHeaders::MarkEffect::unknown_requester)
		request_reporter_.add_news(written.mark.request.requester);
	return effect == RequestHeaders::MarkEffect::request_queued;
}

// read for another node or for the run's own step
bool Node::take(LogRead &read)
{
	if (is_header_log(read.log) ? !request_headers_.finish_read(read.value, read.ok, read.data)
				    : !logs_.finish_read(read.log, read.value, read.ok))
		storage_.wipe_and_restart();
	// The run may need the value too, whoever it was read for.
	if (RequestRun *run = lane_.run(); run && read.ok)
		run->put_logged_value(read.value, read.data);
	local_values_.finish_log_read(read.value, read.ok, std::move(read.data), now_);
	return true;
}

void Node::tick()
{
	// Work that goes over every endpoint heard of is done once per refresh interval, not for every input.
	if (now_ - refresh_at_ >= env.timing.refresh_interval) {
		refresh_at_ = now_;
		uplink_.expire_records(now_);
		membership_.forget_timed_out_requesters(now_);
	}
	request_reporter_.update_news(now_, env.timing.refresh_interval);
	const bool is_new_interval = now_ - gossip_at_ >= env.timing.gossip_interval;
	if (is_new_interval) {
		gossip_at_ = now_;
		move_if_needed();
	}
	reconcile();
	// Asks again the nodes that have not answered. This comes after reconcile, because an ask for a value counts
	// too: a node that was just sent one is not asked again.
	for (int32_t endpoint : membership_.update_due_retries(now_))
		send_probe(endpoint);
	start_gossip(is_new_interval);
}

// ---- what it does now

void Node::reconcile()
{
	snapshots_.drop_unneeded(stored_objects_);
	while (take_next_action()) {
	}
	if (RequestRun *run = lane_.run()) {
		run->record_idle_since(now_);
		run->record_backfill_start(fetcher_.holders().max_stage_log_step());
		drop_unneeded_values(*run);
		on_demand_values_->start_ready_jobs();
	}
	snapshots_.update_pull(stored_objects_);
	update_own_entry();
	node_record_ = NodeRecord{ .shard = hosted_shard_.current_shard(),
		.is_loaded = hosted_shard_.is_loaded(),
		.storage_diff = membership_.roster().own_entry().storage_diff };
	lane_.update_record();
	// The change list is taken here and nowhere else, each list once. held_changed has two readers,
	// answer_kept_asks and prepare_asks, and both read this one copy. changed_nodes is taken before prepare_asks,
	// which reads the placement: taking it writes there which nodes have failed.
	ChangeList taken_changes;
	if (lane_.run()) {
		// the run's values, then those that came into its header's memory, then the table rows that were read:
		// the run is asked for these, though they are read with the values of the logs
		taken_changes.held_changed = ChangeList::take(changes_.held_changed);
		for (const ValueName &name : ChangeList::take(changes_.new_header_values))
			taken_changes.held_changed.push_back(name);
		for (const ValueName &name : changes_.logs_read_for_peers)
			if (name.kind == ValueKind::table_rows)
				taken_changes.held_changed.push_back(name);
		tell_value_will_not_come(
			provider_.answer_kept_asks(LocalPlace::run, taken_changes.held_changed, node_record_, now_));
	}
	tell_value_will_not_come(provider_.answer_kept_asks(
		LocalPlace::stored_objects, ChangeList::take(changes_.ranges_read_for_peers), node_record_, now_));
	tell_value_will_not_come(provider_.answer_kept_asks(
		LocalPlace::logs, ChangeList::take(changes_.logs_read_for_peers), node_record_, now_));
	taken_changes.changed_nodes = membership_.take_changed_nodes(now_);
	verifier_.check([&] { return membership_.find_liveness_mismatch(now_) == no_node; }, [&] {
		return std::format("node {} has failed by the placement but not by the liveness, or the reverse",
			membership_.find_liveness_mismatch(now_));
	});
	taken_changes.run_value_puts = ChangeList::take(changes_.run_value_puts);
	send_asks(fetcher_.prepare_asks(taken_changes, shard_peers_,
		snapshots_.values_to_fetch(logs_, shard_peers_, fetcher_.holders()), now_));
	use_free_uplink();
}

bool Node::take_next_action()
{
	if (update_request())
		return true;
	if (hosted_shard_.should_load()) {
		lane_.drop_kv_cache();
		hosted_shard_.start_load(compute_);
		return true;
	}
	if (hosted_shard_.should_drop_load()) {
		hosted_shard_.drop_load(compute_);
		return true;
	}
	if (hosted_shard_.start_pull())
		return true;
	// A step needs the weights of the shard the node is on.
	if (hosted_shard_.loaded_shard() != hosted_shard_.current_shard())
		return false;
	RequestRun *run = lane_.run();
	if (!run || !run->loaded_request())
		return false;
	if (run->advance())
		return true;
	return take_own_rows(*run);
}

// The next step lacks its table rows, and the storage may have them: its tables came after the weights were loaded.
// They are read as for another node that asks.
bool Node::take_own_rows(RequestRun &run)
{
	const std::optional<ValueName> rows = run.find_missing_rows();
	if (!rows)
		return false;
	if (const SharedBytes bytes = local_values_.find_bytes(LocalPlace::run, *rows, Priority::step)) {
		run.take_own_rows(*rows, *bytes);
		return true;
	}
	local_values_.record_ask(LocalPlace::run, *rows, env.id, Priority::step, now_);
	return false;
}

// Switching drops the KV cache. So RequestHeaders::choose_request is told which request has steps in its KV cache, and
// may then wait up to a failure timeout before it returns another. With none to compute, the lane keeps its request
// until that is over: it lacks tokens that another node has.
bool Node::update_request()
{
	// the request whose KV cache has steps in it (an empty one costs nothing to drop)
	std::optional<RequestId> request_with_kv_cache;
	if (lane_.run() && lane_.run()->kv_cache().last_step >= 0)
		request_with_kv_cache = lane_.request();
	const auto is_there = [this](int32_t node) { return this->is_alive(node); };
	std::optional<RequestId> request =
		request_headers_.choose_request(is_there, request_with_kv_cache, now_, env.timing.failure_timeout);
	if (!request && request_headers_.is_unfinished(lane_.request()))
		request = lane_.request();
	if (!lane_.switch_request(request))
		return false;
	changes_.clear_run();
	// What belongs to a run is made and dropped with it, in this one place.
	if (const RequestRun *run = lane_.run())
		on_demand_values_.emplace(*run, hosted_shard_, compute_);
	else
		on_demand_values_.reset();
	local_values_.on_run_changed(on_demand_values_ ? &*on_demand_values_ : nullptr);
	provider_.on_run_changed();
	fetcher_.on_run_changed(on_demand_values_ ? &*on_demand_values_ : nullptr);
	return true;
}

// Drops what the run need not keep (RequestRun::drop_unneeded_values), and what it produced for others once no one has
// asked for it for a failure timeout.
void Node::drop_unneeded_values(RequestRun &run)
{
	run.drop_unneeded_values(on_demand_values_->asked_head_steps(), on_demand_values_->version());
	run.drop_on_demand_values(on_demand_values_->take_expired(now_, env.timing.failure_timeout, verifier_));
}

RequestRun *Node::current_run(const Ticket &ticket, AnswerScope scope)
{
	RequestRun *run = lane_.run();
	const bool is_run_over = !run || run->id().number != ticket.run_number;
	if (ticket.load_epoch != hosted_shard_.load_epoch() || is_run_over)
		return nullptr;
	if (scope == AnswerScope::run)
		return run;
	const KvCacheState &kv_cache = run->kv_cache();
	if (ticket.kv_cache_version != kv_cache.version)
		return nullptr;
	const bool is_of_scope =
		scope == AnswerScope::kv_cache || (kv_cache.step && kv_cache.step->step == ticket.step);
	return is_of_scope ? run : nullptr;
}

// ---- what moves it

// While the node waits for a lower node's word, it asks for it once per gossip interval, and it decides again as soon
// as the word is heard (handle_datagram). What it has computed is in its logs, so its KV cache is dropped at once, even
// in the middle of a step.
void Node::move_if_needed()
{
	const MoveDecision decision =
		decide_move(env, membership_, hosted_shard_.current_shard(), vacancy_match_, now_);
	shard_peers_ = decision.shard_peers;
	vacancy_match_ = decision.match;
	if (decision.node_to_confirm != no_node)
		send_probe(decision.node_to_confirm);
	if (decision.shard_to_move_to == no_shard)
		return;
	move_to_shard(decision.shard_to_move_to);
	counts_.moves++;
}

void Node::move_to_shard(int32_t shard)
{
	lane_.drop_kv_cache();
	hosted_shard_.move_to_shard(shard);
	move_confirmed_by_ = shard_peers_.lowest_confirmed_below_self;
	// Those of the shard it is on now. By an empty list it would take itself for the only node there until it
	// next looks, and pull the weights as the copy that the shard waits for.
	shard_peers_ = find_shard_peers(env, membership_, shard, {}, now_);
	vacancy_match_ = {};
}

// ---- what is read of it

NodeState Node::state() const
{
	NodeState state;
	state.shard = node_record_.shard;
	state.is_loaded = node_record_.is_loaded;
	state.stored_shards.append_range(hosted_shard_.stored_shards());
	state.stored_tables.append_range(hosted_shard_.stored_tables());
	const StoredObjects::PullProgress *pulled = hosted_shard_.pull_progress();
	if (pulled && pulled->object.kind == ValueKind::weights)
		state.pull = NodeState::PullState{ .shard = pulled->object.shard(),
			.written_count = pulled->written_count,
			.range_count = pulled->range_count };
	state.request = lane_.request();
	state.kv_cache_version = lane_.run() ? lane_.run()->kv_cache().version : 0;
	state.installed_step = lane_.run() ? lane_.run()->kv_cache().installed_step : no_step;
	state.lane_record = lane_.record();
	if (lane_.run() && lane_.run()->kv_cache().step && lane_.run()->kv_cache().step->waiting_allreduce)
		state.waiting_allreduce = *lane_.run()->kv_cache().step->waiting_allreduce;
	return state;
}

Node::Counts Node::counts() const
{
	Counts counts = counts_;
	counts.steps_blocked_by_storage = lane_.storage_blocked_count();
	const FetchTable::DuplicateCounts duplicate_counts = fetcher_.duplicate_counts();
	counts.provider_switches = duplicate_counts.switches;
	counts.pieces_left_in_flight = duplicate_counts.left_in_flight;
	counts.duplicate_pieces_after_switch = duplicate_counts.after_switch;
	counts.duplicate_pieces_from_search = duplicate_counts.from_search;
	counts.step_piece_bytes_out =
		uplink_.sent_piece_bytes(Priority::step) + uplink_.sent_piece_bytes(Priority::unpaired_step);
	counts.background_piece_bytes_out = uplink_.sent_piece_bytes(Priority::background);
	counts.extra_copy_piece_bytes_out = uplink_.sent_piece_bytes(Priority::extra_copy);
	return counts;
}

std::string Node::describe_waiting() const
{
	const bool is_loaded = hosted_shard_.loaded_shard() == hosted_shard_.current_shard();
	std::string line = std::format(
		"node {}: shard {}{}", env.id, hosted_shard_.current_shard(), is_loaded ? "" : " (not loaded)");
	line += fetcher_.describe_waiting(LocalPlace::stored_objects, now_);
	if (const RequestRun *run = lane_.run())
		line += run->describe_waiting() + fetcher_.describe_waiting(LocalPlace::run, now_);
	return line;
}

Node::HeldBytes Node::held_bytes() const
{
	const auto arriving_bytes = [&](LocalPlace local_place) {
		const FetchTable *const table = fetcher_.find_table(local_place);
		return table ? table->memory_bytes() : 0;
	};
	HeldBytes held{ .run_values = arriving_bytes(LocalPlace::run),
		.for_peers = local_values_.memory_bytes(),
		.request_headers = request_headers_.memory_bytes() + arriving_bytes(LocalPlace::logs),
		.arriving_ranges = arriving_bytes(LocalPlace::stored_objects),
		.uplink_queues = uplink_.waiting_bytes() };
	if (lane_.run())
		for (const auto &[name, value] : lane_.run()->values().all())
			(value.reason == RunValues::RetainReason::step ? held.run_values : held.for_peers) +=
				value.bytes().size();
	// What the storage has not written yet, unless the run's memory shares its bytes.
	for (const auto &[id, log] : logs_.all()) {
		for (LoggedFor logged_for : { LoggedFor::step, LoggedFor::backfill })
			for (const auto &[name, bytes] : log.unwritten_values(logged_for))
				if (!lane_.run() || !lane_.run()->values().find(name))
					held.run_values += bytes;
		for (const auto &[name, bytes] : log.unwritten_values(LoggedFor::snapshot))
			held.unwritten_ranges += bytes;
	}
	held.unwritten_ranges += stored_objects_.unwritten_bytes();
	return held;
}

void Node::MostHeld::note(const HeldBytes &held)
{
	of_each.run_values = std::max(of_each.run_values, held.run_values);
	of_each.for_peers = std::max(of_each.for_peers, held.for_peers);
	of_each.request_headers = std::max(of_each.request_headers, held.request_headers);
	of_each.arriving_ranges = std::max(of_each.arriving_ranges, held.arriving_ranges);
	of_each.unwritten_ranges = std::max(of_each.unwritten_ranges, held.unwritten_ranges);
	of_each.uplink_queues = std::max(of_each.uplink_queues, held.uplink_queues);
	values_at_once = std::max(values_at_once, held.values());
}

Node::StoredBytes Node::stored_bytes() const
{
	StoredBytes stored;
	for (const auto &[object, bytes] : stored_objects_.held())
		(object.kind == ValueKind::weights ? stored.weights : stored.tables) += bytes;
	for (const auto &[request_and_shard, snapshots] : stored_objects_.held_snapshots())
		for (const StoredObjects::HeldSnapshot &held : snapshots)
			stored.snapshots += held.bytes;
	return stored;
}

}  // namespace protocol
