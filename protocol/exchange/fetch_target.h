// Which node to ask now for a missing value, given what the others say of themselves (Holders) and which nodes this
// round has skipped. Nothing is stored here; the state of a fetch is in FetchState.
#pragma once
#include <cstdint>
#include <optional>

#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/hooks.h"
#include "protocol/exchange/provider_slots.h"
#include "protocol/membership/placement.h"

namespace protocol {

// The node to ask, and why: a holder (choose_provider), else a producer (FetchHook::choose_producer), else the next
// candidate of the round (Holders::next_candidate).
struct FetchTarget {
	int32_t node = no_node;  // no_node: nobody to ask now
	bool is_holder = false;  // it is known to hold the value
	// Its node is set if the ask is to be left with a producer.
	FetchHook::ProducerChoice producer_choice = {};
	// Set when the round was asked for the next candidate. cursor: how far the round came; the caller stores it
	// (FetchState::set_cursor). round_done: no candidate was left. waits_for_slot: nobody is asked, because no slot
	// is free.
	std::optional<Placement::CandidateCursor> cursor = {};
	bool round_done = false;
	bool waits_for_slot = false;

	FetchTarget() = default;
	explicit FetchTarget(int32_t node, bool is_holder = false)
		: node(node),
		  is_holder(is_holder)
	{
	}
	explicit FetchTarget(const FetchHook::ProducerChoice &choice)
		: node(choice.node),
		  producer_choice(choice)
	{
	}
	explicit FetchTarget(const Holders::NextCandidate &next)
		: node(next.node),
		  cursor(next.cursor),
		  round_done(next.round_done),
		  waits_for_slot(next.waits_for_slot)
	{
	}
	TargetRole role() const;
	bool operator==(const FetchTarget &) const = default;
};

// Chooses a node that holds the value and is not skipped in this round (no_node: none). In order of preference:
// - the node asked last, if it sent a piece of the value or said it holds it, so that a value keeps coming from one
//   node;
// - a node whose record says it holds the value: the one asked last, then the counterpart, then any other
//   (Holders::choose_holder);
// - another node that sent a piece or said it holds the value (FetchState::known_holder).
//
// If one node said it has the value, only that one is considered (MissingValue::only_from_likely_holder). A value that
// needs a slot is asked only from a node that has a slot or can get one.
FetchTarget choose_provider(const Holders &holders, const MissingValue &missing_value, const FetchState &fetch,
	const ProviderSlots &slots, uint64_t now);

}  // namespace protocol
