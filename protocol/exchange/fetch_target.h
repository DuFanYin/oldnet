// The node to ask for a missing value, given what the other nodes say of themselves (Holders) and which nodes this
// round has skipped (FetchState). Nothing is stored here.
#pragma once
#include <cstdint>
#include <optional>

#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/hooks.h"
#include "protocol/membership/placement.h"

namespace protocol {

// The node to ask, and why: it is known to hold the value (choose_provider), it will produce it
// (FetchHook::choose_producer), or it may hold it (Fetcher::choose_target).
struct FetchTarget {
	int32_t node = no_node;  // no_node: nobody is asked
	TargetRole role = TargetRole::candidate;
	// Its node is set if the ask is to be left with a producer.
	FetchHook::ProducerChoice producer_choice = {};
	// Set if the round was asked for its next candidate: as in Holders::NextCandidate.
	std::optional<Placement::CandidateCursor> cursor = {};
	bool round_done = false;  // also set if the only node that may be asked is skipped
	bool waits_for_slot = false;
	bool is_past_stop = false;

	bool operator==(const FetchTarget &) const = default;
};
FetchTarget target_at(int32_t node, TargetRole role = TargetRole::candidate);
FetchTarget target_of(const FetchHook::ProducerChoice &choice);  // the producer that the hook chose
FetchTarget target_of(const Holders::NextCandidate &next);       // the round's next candidate

// Chooses a node that is known to hold the value and is not skipped in this round (no_node: none). In order of
// preference:
// - the node asked, if it is the known holder (FetchState::known_holder), so that a value keeps coming from one node;
// - a node whose record says it holds the value: the node asked, then the counterpart, then any other
//   (Holders::choose_holder);
// - another known holder.
//
// is_due_soon: the value comes without a holder being asked. Its counterpart will produce it soon
// (Holders::will_counterpart_produce_soon), or it is a sum that this node adds up and all its partial sums are expected
// (FetchTable::are_partial_sums_expected). Then no holder is chosen, unless the value is being asked from one already:
// asking another node that has it first would bring the value twice, and every node that knows a node ahead of the
// others would ask that one node, whose link up then serves them before the nodes it is the counterpart of.
//
// If likely_holder said it has the value, only that node is considered (MissingValue::only_from_likely_holder): it is
// the whole round, which is done once it is skipped. A value that needs a slot is asked only from a node that has one
// or can get one.
FetchTarget choose_provider(
	const Holders &holders, const MissingValue &missing_value, const FetchState &fetch, bool is_due_soon, Time now);

}  // namespace protocol
