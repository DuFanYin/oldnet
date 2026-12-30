#include "protocol/exchange/provider.h"

#include <algorithm>
#include <utility>

namespace protocol {

static KeptAskTable make_table(
	const Env &env, const Verifier &verify, const LocalValues &local_values, LocalPlace local_place)
{
	return KeptAskTable(env, verify, local_values, local_place, env.timing.max_kept_asks(env.own_link));
}

Provider::Provider(const Env &env, const Verifier &verify, Uplink &uplink, LocalValues &local_values)
	: env_(env),
	  uplink_(uplink),
	  local_values_(local_values),
	  promised_asks_{ { make_table(env, verify, local_values, LocalPlace::stored_objects),
		  make_table(env, verify, local_values, LocalPlace::logs),
		  make_table(env, verify, local_values, LocalPlace::run) } }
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
	if (first.has_no_place != second.has_no_place)
		return first.has_no_place ? second : first;
	if (first.is_preparing != second.is_preparing)
		return first.is_preparing ? second : first;
	return first.bytes_ahead <= second.bytes_ahead ? first : second;
}

Provider::AnswerResult Provider::answer_asks(const Datagram &datagram, const NodeRecord &node_record, Time now)
{
	AnswerResult result;
	const AskTimes times{ .came_at = now, .read_through = read_through(datagram) };
	if (datagram.kept_ask_refresh && hook_) {
		const ProvideHook::RefreshResult refreshed =
			hook_->check_refresh(*datagram.kept_ask_refresh, datagram.sender);
		result.refresh_answer = refreshed.answer;
		// Each of these asks is handled as if it had been repeated by itself, so that a value produced on
		// demand stays asked for.
		for (const Ask &ask : refreshed.repeated_asks)
			answer_ask(LocalPlace::run, ask, datagram.sender, node_record, times);
	}
	std::vector<Answer> &answers = result.answers;
	for (const Ask &ask : datagram.asks) {
		const std::optional<LocalPlace> local_place = local_values_.find_local_place(ask.name);
		const Answer answer = local_place ? answer_ask(*local_place, ask, datagram.sender, node_record, times)
						  : Answer{ .name = ask.name };
		const bool is_same_value = !answers.empty() && answers.back().name == ask.name;
		if (is_same_value)
			answers.back() = merge_answers(answers.back(), answer);
		else
			answers.push_back(answer);
	}
	return result;
}

Answer Provider::answer_ask(
	LocalPlace local_place, const Ask &ask, int32_t asker, const NodeRecord &node_record, const AskTimes &times)
{
	if (const SharedBytes bytes = local_values_.find_bytes(local_place, ask.name, ask.priority))
		return answer_held(local_place, ask, asker, bytes, times);
	const bool is_produced_for_it = !ask.only_if_held && local_values_.can_produce_on_demand(local_place, ask.name);
	if (is_produced_for_it || local_values_.is_in_storage(local_place, ask.name))
		return answer_later(local_place, ask, asker, times);
	return answer_missing(local_place, ask, asker, node_record, times);
}

Answer Provider::answer_held(
	LocalPlace local_place, const Ask &ask, int32_t asker, const SharedBytes &bytes, const AskTimes &times)
{
	local_values_.record_provided(local_place, ask.name, asker, ask.priority, times.came_at);
	const uint32_t bytes_ahead = uplink_.enqueue_pieces(asker, ask, bytes, times, env_.config.link);
	if (bytes_ahead == 0)
		return Answer{ .name = ask.name, .is_held = true };
	return held_answer(local_place, ask, bytes_ahead);
}

// "Being read" is said only of what is on its way from the storage, or is produced: that comes to an end by itself. A
// read that is held up does not (LocalValues::is_read_held_up), and the asker is to see whether what is ahead of it
// moves. That is the bytes ahead on the uplink in both cases: while the node loads its shard, no more is read to leave
// before the value, and none leaves. The bytes are then at least 1, though all may have left: 0 says that the value
// leaves next, which the asker must see as progress (FetchState::update_stalled).
Answer Provider::held_answer(LocalPlace local_place, const Ask &ask, uint32_t bytes_ahead) const
{
	if (!uplink_.is_preparing_ahead_of_queue(ask.priority))
		return Answer{ .name = ask.name, .is_held = true, .bytes_ahead = bytes_ahead };
	if (!local_values_.is_read_held_up(local_place, ask.name, ask.priority))
		return Answer{ .name = ask.name, .is_held = true, .is_preparing = true };
	return Answer{ .name = ask.name, .is_held = true, .bytes_ahead = std::max(bytes_ahead, 1u) };
}

// The ask takes its place on the uplink before the value is here, so what is asked for later goes behind it.
//
// If the table is full, nothing is kept, read or produced, and the answer says so (Answer::has_no_place): the asker
// goes on to another node at once.
Answer Provider::answer_later(LocalPlace local_place, const Ask &ask, int32_t asker, const AskTimes &times)
{
	if (!promised_asks_[local_place].add(ask, asker, times))
		return Answer{ .name = ask.name, .is_held = true, .has_no_place = true };
	// An ask is kept in one table only.
	if (ProvideHook *hook = hook_for(local_place))
		hook->drop_ask(ask.name, asker);
	local_values_.record_ask(local_place, ask.name, asker, ask.priority, times.came_at);
	uplink_.reserve_place(asker, ask, times.came_at);
	return held_answer(local_place, ask, uplink_.bytes_ahead_of(asker, ask.name));
}

// The answer is "not held". The hook may keep the ask if the run has yet to produce the value. record_ask makes a job
// of what the run produces on demand but cannot produce yet, and of table rows that lack a token.
Answer Provider::answer_missing(
	LocalPlace local_place, const Ask &ask, int32_t asker, const NodeRecord &node_record, const AskTimes &times)
{
	if (ask.only_if_held)
		return Answer{ .name = ask.name };
	local_values_.record_ask(local_place, ask.name, asker, ask.priority, times.came_at);
	// The value may have been in storage when it was asked for before.
	uplink_.release_place(asker, ask.name);
	ProvideHook *hook = hook_for(local_place);
	const bool is_ask_kept = hook && hook->try_keep(ask, asker, node_record, times);
	if (is_ask_kept)
		// An ask is kept in one table only.
		promised_asks_[local_place].drop_ask(ask.name, asker);
	return Answer{ .name = ask.name, .is_ask_kept = is_ask_kept };
}

void Provider::drop_step_asks(int32_t asker, const RequestId &request)
{
	for (KeptAskTable &table : promised_asks_.items)
		for (const ValueName &name : table.drop_step_asks(asker, request))
			uplink_.release_place(asker, name);
	if (hook_)
		hook_->drop_step_asks(asker, request);
}

void Provider::on_run_changed()
{
	for (const auto &[asker, name] : promised_asks_[LocalPlace::run].clear())
		uplink_.release_place(asker, name);
	if (hook_)
		hook_->on_run_changed();
}

// ---- the kept asks

std::set<int32_t> Provider::answer_kept_asks(
	LocalPlace local_place, const std::vector<ValueName> &held_changed, const NodeRecord &node_record, Time now)
{
	std::set<int32_t> unavailable_askers;
	const std::vector<EndedAsk> ended = take_ended(local_place, held_changed, node_record, now);
	const KeptAskTable::EndedAsk *last_provided = nullptr;
	// The value of *last_provided: one copy for all who ask for it.
	SharedBytes bytes;
	for (const auto &[should_send, ended_ask] : ended) {
		if (!should_send) {
			uplink_.release_place(ended_ask.asker, ended_ask.name);
			if (ended_ask.outcome == KeptAskTable::Outcome::unavailable)
				unavailable_askers.insert(ended_ask.asker);
			continue;
		}
		const KeptAsk &ask = ended_ask.kept_ask;
		const bool is_same_value = last_provided && last_provided->name == ended_ask.name &&
			last_provided->kept_ask.priority == ask.priority;
		if (!is_same_value)
			bytes = local_values_.find_bytes(local_place, ended_ask.name, ask.priority);
		last_provided = &ended_ask;
		local_values_.record_provided(local_place, ended_ask.name, ended_ask.asker, ask.priority, now);
		// The times given are those of the ask: the uplink compares them with when pieces were sent.
		const AskTimes times{ .came_at = ask.last_asked_at, .read_through = ask.read_through };
		for (const KeptAsk::Range &range : ask.ranges) {
			const Ask ask_for_range{ .name = ended_ask.name,
				.offset = range.offset,
				.length = range.length,
				.priority = ask.priority };
			uplink_.enqueue_pieces(ended_ask.asker, ask_for_range, bytes, times, env_.config.link);
		}
	}
	return unavailable_askers;
}

std::vector<Provider::EndedAsk> Provider::take_ended(
	LocalPlace local_place, const std::vector<ValueName> &held_changed, const NodeRecord &node_record, Time now)
{
	std::vector<EndedAsk> ended;
	for (KeptAskTable::EndedAsk &ended_ask :
		promised_asks_[local_place].take_ended(held_changed, node_record, now)) {
		// An asker that stopped repeating its ask has the value or asks another node.
		const bool is_still_repeated =
			now - ended_ask.kept_ask.last_asked_at <= env_.timing.ask_expires_after(env_.config.link);
		ended.push_back(
			{ .should_send = ended_ask.outcome == KeptAskTable::Outcome::available && is_still_repeated,
				.ended_ask = std::move(ended_ask) });
	}
	// An ask that the hook keeps is repeated only once per refresh interval, so ask_expires_after says nothing
	// about it.
	if (ProvideHook *hook = hook_for(local_place))
		for (KeptAskTable::EndedAsk &ended_ask : hook->take_ended(held_changed, node_record, now))
			ended.push_back({ .should_send = ended_ask.outcome == KeptAskTable::Outcome::available,
				.ended_ask = std::move(ended_ask) });
	return ended;
}

}  // namespace protocol
