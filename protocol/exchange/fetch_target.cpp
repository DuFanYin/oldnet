#include "protocol/exchange/fetch_target.h"

namespace protocol {

FetchTarget::FetchTarget(int32_t node, bool is_holder)
	: node(node),
	  is_holder(is_holder)
{
}

FetchTarget::FetchTarget(const FetchHook::ProducerChoice &choice)
	: node(choice.node),
	  producer_choice(choice)
{
}

FetchTarget::FetchTarget(const Holders::NextCandidate &next)
	: node(next.node),
	  cursor(next.cursor),
	  round_done(next.round_done),
	  waits_for_slot(next.waits_for_slot)
{
}

TargetRole FetchTarget::role() const
{
	if (is_holder)
		return TargetRole::holder;
	if (producer_choice.node == no_node)
		return TargetRole::candidate;
	return producer_choice.is_soon ? TargetRole::soon_producer : TargetRole::producer;
}

FetchTarget choose_provider(const Holders &holders, const MissingValue &missing_value, const FetchState &fetch,
	const ProviderSlots &slots, uint64_t now)
{
	if (missing_value.only_from_likely_holder) {
		const bool is_available = !fetch.is_skipped(missing_value.likely_holder) &&
			holders.can_be_asked(missing_value.likely_holder, now);
		return is_available ? FetchTarget(missing_value.likely_holder, true) : FetchTarget();
	}
	const bool can_known_holder_provide = holders.can_known_holder_provide(missing_value, fetch, slots, now);
	if (can_known_holder_provide && fetch.known_holder() == fetch.asked_node())
		return FetchTarget(fetch.known_holder(), true);
	for (int32_t node : { fetch.asked_node(), fetch.counterpart() })
		if (holders.can_provide(node, missing_value, fetch, slots, now))
			return FetchTarget(node, true);
	const int32_t holder = holders.choose_holder(missing_value, fetch, slots, now);
	if (holder != no_node)
		return FetchTarget(holder, true);
	holders.verify_none_provides(missing_value, fetch, slots, now);
	return can_known_holder_provide ? FetchTarget(fetch.known_holder(), true) : FetchTarget();
}

}  // namespace protocol
