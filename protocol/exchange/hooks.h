// The interface between the exchange and an optimization: what the exchange asks it, and what the exchange tells it. An
// optimization decides which node an ask is left with and which asks are kept, never which node holds a value. With
// nothing attached the exchange follows its own rules.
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

// The fetching side. Its questions about a value are asked only while no node to ask is known to hold the value, none
// that holds it is waited for to have a place (FetchState::has_full_holder), and only if the value needs no slot
// (needs_slot).
class FetchHook {
public:
	virtual ~FetchHook() = default;

	// ---- questions
	struct ProducerChoice {
		int32_t node = no_node;  // no_node: the ask is left with nobody
		bool is_soon = false;    // the node will have the value soon
		// The node keeps the ask already, so it is not repeated unless there is something new to tell the node.
		// suspended_until: the value is not due before then (no_time: as if it had been asked for). The
		// exchange allows at most one refresh interval, and the suspension may end sooner
		// (FetchTable::suspend_until).
		bool is_ask_kept = false;
		Time suspended_until = no_time;
		bool operator==(const ProducerChoice &) const = default;
	};
	// The node to leave the ask for a due value with. If it is nobody, the exchange chooses without it
	// (Fetcher::choose_target).
	virtual ProducerChoice choose_producer(
		LocalPlace local_place, const MissingValue &missing_value, const FetchState &fetch, Time now) = 0;
	// The node asked is not known to hold the value. Whether to ask one more node for it now, and which: one
	// whose record shows it to hold the value (holder), else the next of the round, in case that one holds it
	// (Holders::next_extra_candidate).
	struct ExtraSearch {
		bool is_due = false;
		int32_t holder = no_node;
	};
	virtual ExtraSearch find_extra_search(
		LocalPlace local_place, const MissingValue &missing_value, const FetchState &fetch, Time now) = 0;
	// The ask was just sent to the producer it is left with. says_something_new: it told the node something the
	// node had not been told. Returns the other asks to repeat to that node with it.
	virtual std::vector<Ask> take_asks_to_repeat(LocalPlace local_place, const MissingValue &missing_value,
		const FetchState &fetch, bool says_something_new, Time now) = 0;
	// Called once everything that was due is asked. For each node: a refresh, sent in place of the asks for these
	// names.
	struct CombinedRefresh {
		KeptAskRefresh refresh;
		std::set<ValueName> names;
	};
	virtual std::map<int32_t, CombinedRefresh> take_refreshes() = 0;

	// ---- notifications
	// Where an answer came from: the node, its incarnation, and the latest stamp of this node it had heard.
	struct AnswerSource {
		int32_t node = no_node;
		Incarnation incarnation;
		Time echo;
	};
	// Called before FetchTable::record_answer.
	virtual void on_answer(LocalPlace local_place, const Answer &answer, const AnswerSource &source) = 0;
	virtual void on_answer(const KeptAskRefresh::Answer &answer, const AnswerSource &source) = 0;
	// A time by which a value must be looked at.
	struct Deadline {
		ValueName name;
		Time at;
	};
	// A piece of the value was accepted from node `sender`. Returns loss deadlines of other values: what is missing
	// of them at that time was lost on its way from that node (FetchTable::set_loss_deadline).
	virtual std::vector<Deadline> on_piece(LocalPlace local_place, const ValueName &name,
		const FetchTable::PieceResult &result, int32_t sender, Time now) = 0;
	// The value was put in the run's memory. Returns the values to look at no later than the time given, even if
	// they are suspended.
	virtual std::vector<Deadline> on_value_put(const ValueName &name, Time now) = 0;
	// What these nodes say has changed (there may be none). Called whenever the run's missing values are brought up
	// to date. The first call of a run names every node heard so far.
	virtual void on_nodes_changed(const std::vector<int32_t> &nodes) = 0;
	// The value arrived or is not wanted any more. Told before the next asks of its local place.
	virtual void on_fetch_ended(LocalPlace local_place, const ValueName &name) = 0;
	// The lane's run was replaced or ended.
	virtual void on_run_changed() = 0;
};

// The providing side. It is asked about values that the lane's run neither holds, nor can read from storage or produce
// on demand. With nothing attached, no ask for one is kept.
class ProvideHook {
public:
	virtual ~ProvideHook() = default;
	// Node `asker` asks for such a value. Returns whether the ask is kept, which the answer says
	// (Answer::is_ask_kept). node_record: this node's own.
	virtual bool try_keep(const Ask &ask, int32_t asker, const NodeRecord &node_record, const AskTimes &times) = 0;
	// Provider keeps this ask itself from here on, because the value can be read from storage or produced on
	// demand. No effect if the hook does not keep it.
	virtual void drop_ask(const ValueName &name, int32_t asker) = 0;
	// `asker` says in one message that all the asks it left here still stand. Returns the answer and, if that is
	// right, those asks: each is then handled as if it had been repeated.
	struct RefreshResult {
		KeptAskRefresh::Answer answer;
		std::vector<Ask> repeated_asks;
	};
	virtual RefreshResult check_refresh(const KeptAskRefresh &refresh, int32_t asker) const = 0;
	// Removes and returns the kept asks that are finished (KeptAskTable::take_ended). Provider sends the values
	// that are here.
	virtual std::vector<KeptAskTable::EndedAsk> take_ended(
		const std::vector<ValueName> &held_changed, const NodeRecord &node_record, Time now) = 0;
	// `asker` does not compute this request any more: its asks about the request's steps are dropped. Its asks for
	// the request itself and for tokens stay.
	virtual void drop_step_asks(int32_t asker, const RequestId &request) = 0;
	// The lane's run was replaced or ended.
	virtual void on_run_changed() = 0;
};

}  // namespace protocol
