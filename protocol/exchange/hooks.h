// The interface between the exchange and an optimization: what the core asks it, and what the core tells it. With
// nothing attached the core follows its own rules. No answer here says what a value is, who holds it, or whether it is
// held.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/kept_ask_table.h"
#include "protocol/exchange/local_values.h"
#include "protocol/membership/peer_records.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// The fetching side. It is asked only about a value that no node is said to hold and that needs no slot (needs_slot): a
// node that is said to hold the value is asked at once. With nothing attached, the next candidate of the round is asked
// after each retry interval.
class FetchHook {
public:
	virtual ~FetchHook() = default;

	// ---- questions from the core
	struct ProducerChoice {
		int32_t node = no_node;  // no_node: leave it with nobody; the next candidate of the round is asked
		bool is_soon = false;    // the node will have the value soon
		// The node already keeps the ask, so it is not repeated now unless it says something new.
		// suspended_until: the ask is not looked at again before then, unless what is known of the node changes
		// (0: it is looked at after a retry interval, as if it had been sent). The core allows at most one
		// refresh interval.
		bool is_ask_kept = false;
		uint64_t suspended_until = 0;
		bool operator==(const ProducerChoice &) const = default;
	};
	// The node to leave this ask with. The ask is due.
	virtual ProducerChoice choose_producer(
		LocalStore store, const MissingValue &missing_value, const FetchState &fetch, uint64_t now) = 0;
	// The ask is with a node that is not said to hold the value. Which others to ask for it now, only in case they
	// hold it already: Holders::likely_other_holders, and the next candidate of the round.
	struct ExtraSearch {
		bool likely_nodes = false, next_candidate = false;
	};
	virtual ExtraSearch choose_extra_search(
		LocalStore store, const MissingValue &missing_value, const FetchState &fetch, uint64_t now) = 0;
	// The ask was just sent to the node it is left with. says_something_new: it said something new. Returns the
	// other asks to repeat to that node with it.
	virtual std::vector<Ask> take_asks_to_repeat(LocalStore store, const MissingValue &missing_value,
		const FetchState &fetch, bool says_something_new, uint64_t now) = 0;
	// Called when everything that was due is asked. For each node: a refresh, sent in place of the asks for these
	// names.
	struct CombinedRefresh {
		KeptAskRefresh refresh;
		std::set<ValueName> names;
	};
	virtual std::map<int32_t, CombinedRefresh> take_refreshes() = 0;

	// ---- notifications from the core
	// Where an answer came from: the node, its incarnation, and the latest stamp of this node it had heard.
	struct AnswerSource {
		int32_t node = no_node;
		Incarnation incarnation;
		uint64_t echo = 0;
	};
	// Called before FetchTable::record_answer.
	virtual void on_answer(LocalStore store, const Answer &answer, const AnswerSource &source) = 0;
	virtual void on_answer(const KeptAskRefresh::Answer &answer, const AnswerSource &source) = 0;
	// A time by which to look at an ask.
	struct Deadline {
		ValueName name;
		uint64_t at = 0;
	};
	// A piece of the value came from node `sender`. Returns other asks and a time for each: what is still missing
	// of them at that time was lost on its way from that node.
	virtual std::vector<Deadline> on_piece(LocalStore store, const ValueName &name,
		const FetchTable::PieceResult &result, int32_t sender, uint64_t now) = 0;
	// The value was put in the run's memory. Returns the asks to look at no later than the time given.
	virtual std::vector<Deadline> on_value_stored(const ValueName &name, uint64_t now) = 0;
	// What these nodes say has changed (there may be none). Called whenever the run's missing values are brought up
	// to date.
	virtual void on_nodes_changed(const std::vector<int32_t> &nodes) = 0;
	// The name is no longer asked for.
	virtual void on_fetch_ended(LocalStore store, const ValueName &name) = 0;
	// The lane's run was replaced or ended.
	virtual void on_run_changed() = 0;
};

// The providing side. It is asked about values that the lane's run neither holds nor reads from storage. With nothing
// attached, no such ask is kept.
class ProvideHook {
public:
	virtual ~ProvideHook() = default;
	// Node `asker` asks for such a value. Returns whether the ask is kept; the answer says so. node_record: this
	// node's own.
	virtual bool try_keep(const Ask &ask, int32_t asker, const NodeRecord &node_record, uint64_t now) = 0;
	// The value can now be read from storage or produced on demand, and Provider keeps the ask itself: this one is
	// dropped.
	virtual void drop_ask(const ValueName &name, int32_t asker) = 0;
	// `asker` says in one message that all the asks it left here still stand. Returns the answer and, if it is
	// right, those asks: each counts as repeated.
	struct RefreshResult {
		KeptAskRefresh::Answer answer;
		std::vector<Ask> repeated_asks;
	};
	virtual RefreshResult check_refresh(const KeptAskRefresh &refresh, int32_t asker) const = 0;
	// Removes and returns the kept asks that are finished (KeptAskTable::take_finished). Provider sends the values
	// that are here, and tells the askers of those that will not come.
	virtual std::vector<KeptAskTable::FinishedAsk> take_finished(
		const std::vector<ValueName> &held_changed, const NodeRecord &node_record, uint64_t now) = 0;
	// `asker` no longer computes this request: its asks about the request's steps are dropped. Its asks for the
	// request itself and for tokens stay.
	virtual void drop_step_asks(int32_t asker, const RequestId &request) = 0;
	// The lane's run was replaced or ended.
	virtual void on_run_changed() = 0;
};

}  // namespace protocol
