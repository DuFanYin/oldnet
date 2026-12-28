// The node to ask for a missing value, given what the other nodes say of themselves (Holders) and which nodes this
// round has skipped (FetchState). Nothing is stored here.
#pragma once
#include <cstdint>
#include <optional>

#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/hooks.h"
#include "protocol/exchange/provider_slots.h"
#include "protocol/membership/placement.h"

namespace protocol {

// The node to ask, and why: it is known to hold the value (choose_provider), it will produce it
// (FetchHook::choose_producer), or it may hold it (Fetcher::choose_target).
struct FetchTarget {
	int32_t node = no_node;  // no_node: nobody is asked
	bool is_holder = false;  // the node is known to hold the value
	// Its node is set if the ask is to be left with a producer.
	FetchHook::ProducerChoice producer_choice = {};
	// Set if the round was asked for its next candidate: as in Holders::NextCandidate.
	std::optional<Placement::CandidateCursor> cursor = {};
	bool round_done = false;
	bool waits_for_slot = false;

	FetchTarget() = default;
	explicit FetchTarget(int32_t node, bool is_holder = false);
	explicit FetchTarget(const FetchHook::ProducerChoice &choice);
	explicit FetchTarget(const Holders::NextCandidate &next);
	TargetRole role() const;
	bool operator==(const FetchTarget &) const = default;
};

// Chooses a node that is known to hold the value and is not skipped in this round (no_node: none). In order of
// preference:
// - the node asked, if it is the known holder (FetchState::known_holder), so that a value keeps coming from one node;
// - a node whose record says it holds the value: the node asked, then the counterpart, then any other
//   (Holders::choose_holder);
// - another known holder.
//
// If likely_holder said it has the value, only that node is considered (MissingValue::only_from_likely_holder). A value
// that needs a slot is asked only from a node that has one or can get one.
FetchTarget choose_provider(const Holders &holders, const MissingValue &missing_value, const FetchState &fetch,
	const ProviderSlots &slots, uint64_t now);

}  // namespace protocol
