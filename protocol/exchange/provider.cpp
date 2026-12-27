#include "protocol/exchange/provider.h"

#include <algorithm>
#include <utility>

namespace protocol {

static KeptAskTable make_table(
	const Env &env, const Verifier &verify, const LocalValues &local_values, LocalStore store)
{
	return KeptAskTable(env, verify, local_values, store,
		KeptAskTable::max_count_for_uplink(env.own_link, env.retry_interval()));
}

Provider::Provider(const Env &env, const Verifier &verify, const PeerRecords &peer_records, Uplink &uplink,
	LocalValues &local_values)
	: env_(env),
	  peer_records_(peer_records),
	  uplink_(uplink),
	  local_values_(local_values),
	  promised_asks_{ make_table(env, verify, local_values, LocalStore::weights),
		  make_table(env, verify, local_values, LocalStore::logs),
		  make_table(env, verify, local_values, LocalStore::run) }
{
}

// ---- answering asks

// One answer for a value that was asked for twice in one datagram. "Held" wins over "not held". Of two that say "held",
// the one by which the value comes sooner wins.
static Answer merge_answers(const Answer &first, const Answer &second)
{
	if (first.is_held != second.is_held)
		return first.is_held ? first : second;
	if (!first.is_held) {
		Answer merged = first;
		merged.is_ask_kept = first.is_ask_kept || second.is_ask_kept;
		return merged;
	}
	if (first.is_reading != second.is_reading)
		return first.is_reading ? second : first;
	return first.bytes_ahead <= second.bytes_ahead ? first : second;
}

Provider::Reply Provider::answer_asks(const Datagram &datagram, const NodeRecord &node_record, uint64_t now)
{
	Reply reply;
	if (datagram.kept_ask_refresh && hook_) {
		const ProvideHook::RefreshResult refreshed =
			hook_->check_refresh(*datagram.kept_ask_refresh, datagram.sender);
		reply.refresh_answer = refreshed.answer;
		// Each of these asks is handled as if it had been repeated by itself. So a value produced on demand
		// stays asked for.
		for (const Ask &ask : refreshed.repeated_asks)
			answer_ask(LocalStore::run, ask, datagram.sender, node_record, now);
	}
	std::vector<Answer> &answers = reply.answers;
	for (const Ask &ask : datagram.asks) {
		const std::optional<LocalStore> store = local_values_.find_store(ask.name);
		const Answer answer =
			store ? answer_ask(*store, ask, datagram.sender, node_record, now) : Answer{ .name = ask.name };
		const bool is_same_value = !answers.empty() && answers.back().name == ask.name;
		if (is_same_value)
			answers.back() = merge_answers(answers.back(), answer);
		else
			answers.push_back(answer);
	}
	return reply;
}

// A value produced on demand is answered like one that is being read: it is held, and the ask is kept until it is here.
// The asker then waits at this node and asks no other. An ask with only_if_held does not start production.
Answer Provider::answer_ask(
	LocalStore store, const Ask &ask, int32_t asker, const NodeRecord &node_record, uint64_t now)
{
	if (const RunValues::Bytes bytes = local_values_.find_bytes(store, ask.name, ask.priority))
		return answer_held(store, ask, asker, bytes, now);
	const bool is_produced_for_it = !ask.only_if_held && local_values_.can_produce_on_demand(store, ask.name);
	if (is_produced_for_it || local_values_.is_in_storage(store, ask.name))
		return answer_later(store, ask, asker, now);
	return answer_missing(store, ask, asker, node_record, now);
}

// Queues the pieces behind what already waits at this priority.
Answer Provider::answer_held(
	LocalStore store, const Ask &ask, int32_t asker, const RunValues::Bytes &bytes, uint64_t now)
{
	local_values_.record_provided(store, ask.name, asker, ask.priority, now);
	const uint32_t bytes_ahead = uplink_.enqueue_pieces(asker, ask, bytes, now, peer_records_.link_to(asker));
	const bool is_waiting_for_read = bytes_ahead > 0 && uplink_.is_reading_ahead_of_queue(ask.priority);
	if (is_waiting_for_read)
		return Answer{ .name = ask.name, .is_held = true, .is_reading = true };
	return Answer{ .name = ask.name, .is_held = true, .bytes_ahead = bytes_ahead };
}

// Answers that the value is held, and has it read or produced. The ask is kept and takes its place on the uplink now,
// so what is asked for later goes behind it.
//
// If the table is full, the answer is still "held", behind everything that waits, but nothing is kept, read or
// produced. The asker repeats its ask or goes to another node.
Answer Provider::answer_later(LocalStore store, const Ask &ask, int32_t asker, uint64_t now)
{
	if (!promised_asks_[(size_t)store].add(ask, asker, now)) {
		// At least 1, though nothing may be queued: this ask has no place yet. Once it is kept and next to
		// leave, the answer is 0, and the asker sees progress. Two answers of 0 in a row would count as none
		// (FetchState::update_stalled).
		const uint32_t bytes_ahead = std::max(uplink_.queued_bytes(ask.priority), 1u);
		return Answer{ .name = ask.name, .is_held = true, .bytes_ahead = bytes_ahead };
	}
	// An ask is kept in one table only.
	if (ProvideHook *hook = hook_for(store))
		hook->drop_ask(ask.name, asker);
	local_values_.request_value(store, ask.name, asker, ask.priority, now);
	uplink_.reserve_place(asker, ask, now);
	if (uplink_.is_reading_ahead_of_queue(ask.priority))
		return Answer{ .name = ask.name, .is_held = true, .is_reading = true };
	return Answer{ .name = ask.name, .is_held = true, .bytes_ahead = uplink_.bytes_ahead_of(asker, ask.name) };
}

// The answer is "not held". It also says whether the ask is kept: the hook may keep it if the run has yet to produce
// the value. A value that can be produced on demand becomes a job (LocalValues::request_value). An ask with
// only_if_held is not kept and starts nothing.
Answer Provider::answer_missing(
	LocalStore store, const Ask &ask, int32_t asker, const NodeRecord &node_record, uint64_t now)
{
	if (ask.only_if_held)
		return Answer{ .name = ask.name };
	local_values_.request_value(store, ask.name, asker, ask.priority, now);
	// The value may have been in storage when it was asked for before.
	uplink_.release_place(asker, ask.name);
	ProvideHook *hook = hook_for(store);
	const bool is_ask_kept = hook && hook->try_keep(ask, asker, node_record, now);
	if (is_ask_kept)
		// An ask is kept in one table only.
		promised_asks_[(size_t)store].drop_ask(ask.name, asker);
	return Answer{ .name = ask.name, .is_ask_kept = is_ask_kept };
}

void Provider::drop_step_asks(int32_t asker, const RequestId &request)
{
	for (KeptAskTable &table : promised_asks_)
		for (const ValueName &name : table.drop_step_asks(asker, request))
			uplink_.release_place(asker, name);
	if (hook_)
		hook_->drop_step_asks(asker, request);
}

void Provider::on_run_changed()
{
	for (const auto &[asker, name] : promised_asks_[(size_t)LocalStore::run].clear())
		uplink_.release_place(asker, name);
	if (hook_)
		hook_->on_run_changed();
}

// ---- the kept asks

// An asker whose value will not come is told at once, by this node's record. One example: the node took the sum of an
// all-reduce from another node, so it does not produce its own partial sum any more. If it were not told, the asker
// would look for another holder at only one candidate per refresh interval.
std::set<int32_t> Provider::answer_kept_asks(
	LocalStore store, const std::vector<ValueName> &held_changed, const NodeRecord &node_record, uint64_t now)
{
	std::set<int32_t> unavailable_askers;
	const std::vector<EndedAsk> ended = take_finished(store, held_changed, node_record, now);
	const KeptAskTable::FinishedAsk *last_provided = nullptr;
	// The value of *last_provided: one copy for all who ask for it.
	RunValues::Bytes bytes;
	for (const auto &[should_send, finished] : ended) {
		if (!should_send) {
			uplink_.release_place(finished.asker, finished.name);
			if (finished.outcome == KeptAskTable::Outcome::unavailable)
				unavailable_askers.insert(finished.asker);
			continue;
		}
		const KeptAsk &ask = finished.kept_ask;
		const bool is_same_value = last_provided && last_provided->name == finished.name &&
			last_provided->kept_ask.priority == ask.priority;
		if (!is_same_value)
			bytes = local_values_.find_bytes(store, finished.name, ask.priority);
		last_provided = &finished;
		local_values_.record_provided(store, finished.name, finished.asker, ask.priority, now);
		// The time given is that of the ask, not now: the uplink compares it with when pieces were sent.
		for (const KeptAsk::Range &range : ask.ranges) {
			const Ask ask_for_range{ .name = finished.name,
				.offset = range.offset,
				.length = range.length,
				.priority = ask.priority };
			uplink_.enqueue_pieces(finished.asker, ask_for_range, bytes, ask.last_asked_at,
				peer_records_.link_to(finished.asker));
		}
	}
	return unavailable_askers;
}

std::vector<Provider::EndedAsk> Provider::take_finished(
	LocalStore store, const std::vector<ValueName> &held_changed, const NodeRecord &node_record, uint64_t now)
{
	std::vector<EndedAsk> ended;
	for (KeptAskTable::FinishedAsk &finished :
		promised_asks_[(size_t)store].take_finished(held_changed, node_record, now)) {
		// An asker that stopped repeating its ask has the value or asks another node.
		const bool is_still_repeated = now - finished.kept_ask.last_asked_at <=
			env_.timing.ask_expires_after(peer_records_.link_to(finished.asker));
		ended.push_back(
			{ .should_send = finished.outcome == KeptAskTable::Outcome::available && is_still_repeated,
				.finished = std::move(finished) });
	}
	// An ask that the hook keeps is repeated only once per refresh interval, so ask_expires_after says nothing
	// about it. The hook's table drops it when it has expired.
	if (ProvideHook *hook = hook_for(store))
		for (KeptAskTable::FinishedAsk &finished : hook->take_finished(held_changed, node_record, now))
			ended.push_back({ .should_send = finished.outcome == KeptAskTable::Outcome::available,
				.finished = std::move(finished) });
	return ended;
}

}  // namespace protocol
