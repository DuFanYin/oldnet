// A node's loop: where each input goes, what the node does then (reconcile), where a run in its lane begins and ends,
// and how the node moves to another shard. What it hears and says is in messages.cpp.
#include "protocol/node/node.h"

#include <algorithm>
#include <cstdio>
#include <format>

namespace protocol {

namespace {

Env make_env(const Layout &layout, const ModelShape &model, const Settings &settings, int id)
{
	const GroupConfig group_config = make_group_config(settings, model);
	const Timing timing = make_timing(settings, layout.P, group_config);
	return Env(id, layout, group_config, timing, make_group_id(layout, group_config, timing));
}

void print_mismatch(int node, const std::string &what)
{
	std::fputs(std::format("node {}: {}\n", node, what).c_str(), stderr);
}

}  // namespace

Node::Node(const Layout &layout, const ModelShape &model, const Settings &settings, int id, NodeNetwork &network,
	ComputeSide &compute, NodeStorage &storage)
	: env(make_env(layout, model, settings, id)),
	  network_(network),
	  compute_(compute),
	  storage_(storage),
	  verifier_(settings.verify != 0, [id](const std::string &what) { print_mismatch(id, what); }),
	  membership_(env, changes_.changed_nodes),
	  uplink_(env.timing, env.own_link,
		  make_switches(settings).parity ? env.timing.max_parity_group(env.own_link) : 0,
		  env.config.range_bytes),
	  hosted_shard_(env),
	  request_headers_(logs_, storage_, env.config.n_ctx, changes_.new_header_values),
	  request_reporter_(layout.N),
	  lane_(env, verifier_, hosted_shard_, compute_, storage_, logs_, request_headers_, changes_),
	  local_values_(env, lane_, request_headers_, logs_, hosted_shard_, membership_.placement, storage_, changes_),
	  provider_(env, verifier_, membership_.peer_records, uplink_, local_values_),
	  fetcher_(env, verifier_, membership_.peer_records, membership_.placement, hosted_shard_, storage_,
		  request_headers_, lane_, changes_)
{
	// the optimizations that are switched on
	if (make_switches(settings).kept_asks) {
		provider_.attach(&kept_ask_provider_.emplace(env, verifier_, local_values_));
		fetcher_.attach(&kept_ask_fetcher_.emplace(
			env, membership_.peer_records, lane_, hosted_shard_, request_headers_, fetcher_));
	}
}

void Node::start(
	uint64_t now, Incarnation incarnation, const std::set<int> &stored_shards, const std::set<int> &stored_tables)
{
	now_ = now;
	membership_.start_process(now, incarnation);
	hosted_shard_.restore(stored_shards, stored_tables);
	const std::vector<StoredLog> stored_logs = storage_.stored_logs();
	logs_.restore(stored_logs);
	request_headers_.restore(storage_.stored_marks(), stored_logs);
	hosted_shard_.move_to_shard(env.layout.home_shard(env.id));
	refresh_at_ = gossip_at_ = now;
	reconcile();  // it goes on from what its storage holds
}

// ---- what comes in

void Node::input(uint64_t now, DatagramInput &&datagram)
{
	now_ = std::max(now_, now);
	receive_datagram(datagram.sender, std::move(datagram.bytes));
}

void Node::input(uint64_t now, WakeupInput wakeup)
{
	now_ = std::max(now_, now);
	if (wakeup == WakeupInput::link)
		use_free_uplink();
	else
		tick();
}

void Node::input(uint64_t now, ComputeAnswer &&answer)
{
	now_ = std::max(now_, now);
	// An answer is taken only if what it was asked in still stands (is_current). Then the node reconciles.
	//
	// A sum or a stage output is stored by its name, whatever step is current. A partial sum stops the current step
	// and `done` ends it, so these two must be of that step.
	switch (answer.kind) {
	case ComputeAnswer::Kind::partial_sum:
		if (!is_current(answer.ticket, AnswerScope::step))
			return;
		lane_.on_partial_sum(answer.ticket.step, answer.allreduce, std::move(answer.bytes));
		break;
	case ComputeAnswer::Kind::sum:
		if (!is_current(answer.ticket, AnswerScope::kv_cache))
			return;
		lane_.on_sum(answer.ticket.step, answer.allreduce, std::move(answer.bytes));
		break;
	case ComputeAnswer::Kind::stage_output:
		if (!is_current(answer.ticket, AnswerScope::kv_cache))
			return;
		lane_.on_stage_output(answer.ticket.step, std::move(answer.bytes));
		break;
	case ComputeAnswer::Kind::done:
		if (!is_current(answer.ticket, AnswerScope::step))
			return;
		lane_.on_step_done(answer.ticket.step, std::move(answer.result));
		break;
	case ComputeAnswer::Kind::head_partial_sum:
		// The value is of the shard whose weights made it, so those must still be loaded.
		if (!is_current(answer.ticket, AnswerScope::run) || hosted_shard_.loaded_shard() == no_shard)
			return;
		lane_.store_on_demand_value(
			on_demand_values_->finish_head(answer.ticket.step, now_), std::move(answer.bytes));
		break;
	case ComputeAnswer::Kind::kv_cache_lost:
		if (!is_current(answer.ticket, AnswerScope::kv_cache))
			return;
		lane_.drop_kv_cache();
		break;
	case ComputeAnswer::Kind::loaded:
		if (!hosted_shard_.finish_load(answer.ticket.load_epoch, answer.ok))
			return;
		break;
	}
	reconcile();
}

void Node::input(uint64_t now, StorageAnswer &&answer)
{
	now_ = std::max(now_, now);
	switch (answer.kind) {
	case StorageAnswer::Kind::range_read:
		if (!answer.ok && hosted_shard_.stores_object(answer.range)) {
			restart_with_empty_storage();
			break;
		}
		local_values_.finish_weights_read(answer.range, answer.ok, std::move(answer.data), now_);
		reconcile();
		break;
	case StorageAnswer::Kind::range_written:
		hosted_shard_.mark_range_written(answer.range, storage_);
		reconcile();
		break;
	case StorageAnswer::Kind::rows_read:
		if (!answer.ok) {
			restart_with_empty_storage();
			break;
		}
		local_values_.finish_rows_read(answer.value, std::move(answer.data), now_);
		reconcile();
		break;
	// The node does not reconcile for a written value. What it decides by them (Lane::log_values_to_fetch,
	// Lane::start_step) is looked at in its next reconcile, a tick later at most.
	case StorageAnswer::Kind::log_written:
		if (is_header_log(answer.log)) {
			// If it was the request's last token, the request is no longer one to compute.
			if (request_headers_.record_token_written(answer.log, answer.value))
				reconcile();
		} else if (Log *log = logs_.find(answer.log)) {
			log->mark_written(answer.value);
		}
		break;
	case StorageAnswer::Kind::mark_written:
		if (request_headers_.record_mark_written(answer.mark))
			request_reporter_.add_news(answer.mark.request.requester);
		break;
	// read for another node or for the lane's own step
	case StorageAnswer::Kind::log_read:
		if (is_header_log(answer.log) ? !request_headers_.finish_read(answer.value, answer.ok, answer.data)
					      : !logs_.finish_read(answer.log, answer.value, answer.ok))
			restart_with_empty_storage();
		// The lane may need the value too, whoever it was read for.
		if (answer.ok)
			lane_.store_logged_value(answer.value, answer.data);
		local_values_.finish_log_read(answer.value, answer.ok, std::move(answer.data), now_);
		reconcile();
		break;
	}
}

// The storage could not read a value it holds. The node cannot give what it said it holds, and a log with a step
// missing cannot rebuild a KV cache past that step. So the whole storage counts as lost, and the process comes back as
// a wiped node does (spec/decisions/log-replay-partial-view: AfterUnreadableStep).
void Node::restart_with_empty_storage() { storage_.wipe_and_restart(); }

void Node::tick()
{
	// Work that goes over every endpoint heard of is done once per refresh interval, not for every input.
	if (now_ - refresh_at_ >= env.timing.refresh_interval) {
		refresh_at_ = now_;
		uplink_.expire_records(now_, env.timing.failure_timeout);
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
	for (int32_t endpoint : membership_.due_retries(now_))
		send_probe(endpoint);
	start_gossip(is_new_interval);
}

// ---- what it does now

void Node::reconcile()
{
	while (take_next_action()) {
	}
	if (lane_.run()) {
		lane_.record_idle_since(now_);
		lane_.record_backfill_start(fetcher_.holders().max_stage_log_step());
		drop_unneeded_values();
		on_demand_values_->start_ready_jobs();
	}
	update_own_entry();
	node_record_ = NodeRecord{ .shard = hosted_shard_.current_shard(),
		.is_loaded = hosted_shard_.is_loaded(),
		.storage_diff = membership_.roster.own_entry().storage_diff };
	lane_.update_record();
	// The change list is taken here and nowhere else, each list once, in this order. held_changed has two readers,
	// answer_kept_asks and make_asks, and both read this one copy. changed_nodes is taken after the kept asks are
	// looked at: taking it writes into the placement which nodes are failed, and the kept asks read the placement.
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
			provider_.answer_kept_asks(LocalStore::run, taken_changes.held_changed, node_record_, now_));
	}
	tell_value_will_not_come(provider_.answer_kept_asks(
		LocalStore::weights, ChangeList::take(changes_.weights_read_for_peers), node_record_, now_));
	tell_value_will_not_come(provider_.answer_kept_asks(
		LocalStore::logs, ChangeList::take(changes_.logs_read_for_peers), node_record_, now_));
	taken_changes.changed_nodes = membership_.take_changed_nodes(now_);  // by what they said, or by time alone
	verifier_.check([&] { return membership_.find_liveness_mismatch(now_) == no_node; }, [&] {
		return std::format("node {} has failed by the placement but not by the liveness, or the reverse",
			membership_.find_liveness_mismatch(now_));
	});
	taken_changes.run_value_puts = ChangeList::take(changes_.run_value_puts);
	taken_changes.arriving_changed = ChangeList::take(changes_.arriving_changed);
	send_asks(fetcher_.make_asks(taken_changes, shard_peers_.should_pull_first_copy(), now_));
	use_free_uplink();
}

bool Node::take_next_action()
{
	if (update_request())
		return true;
	// its shard's weights, which its storage holds
	if (hosted_shard_.should_load()) {
		drop_kv_cache();
		hosted_shard_.start_load(compute_);
		return true;
	}
	// The storage pulls what it should hold, whatever the node computes.
	if (hosted_shard_.start_pull())
		return true;
	// A step needs the weights of the shard the node is on.
	if (hosted_shard_.loaded_shard() != hosted_shard_.current_shard())
		return false;
	if (!lane_.loaded_request())
		return false;
	if (lane_.advance())
		return true;
	return take_own_rows();
}

// The next step lacks its table rows, and the storage may have them: its tables came after the weights were loaded.
// They are read as for another node that asks.
bool Node::take_own_rows()
{
	const std::optional<ValueName> rows = lane_.find_missing_rows();
	if (!rows)
		return false;
	if (const RunValues::Bytes bytes = local_values_.find_bytes(LocalStore::run, *rows, Priority::step)) {
		lane_.take_own_rows(*rows, *bytes);
		return true;
	}
	local_values_.request_value(LocalStore::run, *rows, env.id, Priority::step, now_);
	return false;
}

// The lane computes the first request in the queue (RequestHeaders::choose_request), whatever step it is at. Switching
// drops the KV cache. So if that has steps in it, the lane switches only after no live node has said for a failure
// timeout that it has every token of the other request. With none to compute, the lane keeps its request until that is
// over: it lacks tokens that another node has.
bool Node::update_request()
{
	// the request whose KV cache has steps in it (an empty one costs nothing to drop)
	std::optional<RequestId> request_with_kv_cache;
	if (lane_.run() && lane_.run()->kv_cache.last_step >= 0)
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
	if (lane_.run())
		on_demand_values_.emplace(lane_, hosted_shard_, compute_);
	else
		on_demand_values_.reset();
	local_values_.on_run_changed(on_demand_values_ ? &*on_demand_values_ : nullptr);
	provider_.on_run_changed();
	fetcher_.on_run_changed(on_demand_values_ ? &*on_demand_values_ : nullptr);
	return true;
}

void Node::drop_kv_cache()
{
	if (lane_.run())
		lane_.drop_kv_cache();
}

// Drops what the run need not keep (Lane::drop_unneeded_values), and what it made for others once no one has asked for
// it for a failure timeout.
void Node::drop_unneeded_values()
{
	lane_.drop_unneeded_values(on_demand_values_->asked_head_steps(), on_demand_values_->version());
	lane_.drop_on_demand_values(on_demand_values_->take_expired(now_, env.timing.failure_timeout, verifier_));
}

bool Node::is_current(const Ticket &ticket, AnswerScope scope) const
{
	if (ticket.load_epoch != hosted_shard_.load_epoch() || !is_current_run(ticket.run_number))
		return false;
	if (scope == AnswerScope::run)
		return true;
	const KvCacheState &kv_cache = lane_.run()->kv_cache;
	if (ticket.kv_cache_version != kv_cache.version)
		return false;
	return scope == AnswerScope::kv_cache || (kv_cache.step && kv_cache.step->step == ticket.step);
}

// ---- what moves it

// The nodes fill a vacant shard by themselves: each works out who goes where and whether it is the one to go
// (decide_move). It leaves on the word of a node that stays on its shard, said since it was matched. While it waits for
// that word it asks for it once per gossip interval, and it judges again as soon as the word is heard
// (handle_datagram). What it has computed is in its logs. Its KV cache is dropped, even in the middle of a step.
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
	drop_kv_cache();
	hosted_shard_.move_to_shard(shard);
	move_confirmed_by_ = shard_peers_.lowest_confirmed_below_self;
	shard_peers_ = {};
	vacancy_match_ = {};
}

// ---- what is read of it

NodeState Node::state() const
{
	NodeState state;
	state.shard = node_record_.shard;
	state.is_loaded = node_record_.is_loaded;
	state.stored_shards.assign(hosted_shard_.stored_shards().begin(), hosted_shard_.stored_shards().end());
	if (const auto &pulled = hosted_shard_.pull_progress(); pulled && pulled->object.kind == ValueKind::weights)
		state.pull = NodeState::PullState{ .shard = pulled->object.shard(),
			.written_count = pulled->written_count,
			.range_count = pulled->range_count };
	state.request = lane_.request();
	state.kv_cache_version = lane_.run() ? lane_.run()->kv_cache.version : 0;
	state.lane_record = lane_.record();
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
	return counts;
}

std::string Node::describe_waiting() const
{
	const bool is_loaded = hosted_shard_.loaded_shard() == hosted_shard_.current_shard();
	std::string line = std::format(
		"node {}: shard {}{}", env.id, hosted_shard_.current_shard(), is_loaded ? "" : " (not loaded)");
	line += fetcher_.describe_waiting(LocalStore::weights, now_);
	if (lane_.run())
		line += lane_.describe_waiting() + fetcher_.describe_waiting(LocalStore::run, now_);
	return line;
}

uint64_t Node::memory_bytes() const
{
	uint64_t total = request_headers_.memory_bytes() + local_values_.memory_bytes() + fetcher_.memory_bytes();
	if (lane_.run())
		total += lane_.run()->values.total_bytes();
	// What the storage has not written yet, unless the run's memory shares its bytes.
	for (const auto &[id, log] : logs_.all())
		for (const auto &[name, bytes] : log.unwritten_values())
			if (!lane_.run() || !lane_.run()->values.find(name))
				total += bytes;
	return total;
}

}  // namespace protocol
