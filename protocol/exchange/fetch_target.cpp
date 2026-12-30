#include "protocol/exchange/fetch_target.h"

namespace protocol {

FetchTarget target_at(int32_t node, TargetRole role) { return { .node = node, .role = role }; }

FetchTarget target_of(const FetchHook::ProducerChoice &choice)
{
	return { .node = choice.node,
		.role = choice.is_soon ? TargetRole::soon_producer : TargetRole::producer,
		.producer_choice = choice };
}

FetchTarget target_of(const Holders::NextCandidate &next)
{
	return { .node = next.node,
		.cursor = next.cursor,
		.round_done = next.round_done,
		.waits_for_slot = next.waits_for_slot,
		.is_past_stop = next.is_past_stop };
}

FetchTarget choose_provider(
	const Holders &holders, const MissingValue &missing_value, const FetchState &fetch, bool is_due_soon, Time now)
{
	if (missing_value.only_from_likely_holder) {
		if (fetch.is_skipped(missing_value.likely_holder))
			return { .round_done = true };
		return holders.can_be_asked(missing_value.likely_holder, now)
			? target_at(missing_value.likely_holder, TargetRole::holder)
			: FetchTarget();
	}
	const bool can_known_holder_provide = holders.can_known_holder_provide(missing_value, fetch, now);
	if (is_due_soon) {
		// What a record shows others to hold does not count yet: the producer has the value at about the same
		// moment. The node asked, once it says that it holds it, has begun to give it. Another that says so,
		// asked besides (Fetcher::ask_extra_nodes), gives what it was asked for behind what its own askers wait
		// for: the ask stays with the producer, from which the value comes first of all that node sends.
		const bool is_found = can_known_holder_provide && fetch.known_holder() == fetch.asked_node();
		if (is_found)
			return target_at(fetch.known_holder(), TargetRole::holder);
		const bool is_asked_from_holder =
			fetch.is_from_holder() && holders.can_provide(fetch.asked_node(), missing_value, fetch, now);
		return is_asked_from_holder ? target_at(fetch.asked_node(), TargetRole::holder) : FetchTarget();
	}
	if (can_known_holder_provide && fetch.known_holder() == fetch.asked_node())
		return target_at(fetch.known_holder(), TargetRole::holder);
	for (int32_t node : { fetch.asked_node(), fetch.counterpart() })
		if (holders.can_provide(node, missing_value, fetch, now))
			return target_at(node, TargetRole::holder);
	const int32_t holder = holders.choose_holder(missing_value, fetch, now);
	if (holder != no_node)
		return target_at(holder, TargetRole::holder);
	holders.verify_none_provides(missing_value, fetch, now);
	return can_known_holder_provide ? target_at(fetch.known_holder(), TargetRole::holder) : FetchTarget();
}

}  // namespace protocol
