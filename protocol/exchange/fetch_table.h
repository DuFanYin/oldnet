// The values a node is fetching for one of its local places: the list of what is missing, the state of each fetch, and
// the pieces that have arrived. The caller decides which values are missing and which node is asked.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/find_in.h"
#include "protocol/base/graph.h"
#include "protocol/base/memory.h"
#include "protocol/base/names.h"
#include "protocol/exchange/provider_slots.h"
#include "protocol/membership/placement.h"
#include "protocol/serving/run_inputs.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/pieces.h"

namespace protocol {

// A value this node lacks, and how it may be asked for.
struct MissingValue {
	ValueName name;
	// A node that probably holds the value (no_node: none known).
	int32_t likely_holder = no_node;
	// The value is a sum that this node can add up from the partial sums in the same group. While all of those that
	// are missing are on their way, the sum is asked only from a node known to hold it.
	bool can_be_summed_here = false;
	BlockedSince blocked_since = BlockedSince::first_asked;
	// The value fills a gap in this node's log of that stage (no_stage: in none). While no holder is known, only
	// the nodes that may have it in such a log are asked.
	int32_t log_stage = no_stage;
	// What an ask for it is for, asked of the node that is to give it (FetchState::priority_for).
	Priority priority = Priority::step;
	bool only_from_likely_holder = false;  // likely_holder said it has the value: nobody else is asked
	bool is_for_log() const { return log_stage != no_stage; }
	bool operator==(const MissingValue &) const = default;
};

// Whether asking for the value takes a provider slot (ProviderSlots): a range, or a value that fills a log. There are
// more of these than the downlink takes at once, whatever waits for them. It is asked of one node at a time, which may
// hold it already; the ask is never left with a producer.
inline bool needs_slot(const MissingValue &missing_value)
{
	return missing_value.is_for_log() || is_range(missing_value.name);
}

// How the node asked was chosen. candidate: it may hold the value. holder: it is known to hold it. producer: it will
// produce the value, and the ask is left with it until then. soon_producer: the same, and it will do so soon
// (FetchHook::ProducerChoice::is_soon).
enum class TargetRole : uint8_t { candidate, holder, producer, soon_producer };

// Which node is to give a value that a step waits for to this node (Holders::pairing). any: nobody produces the value,
// so whoever is asked for it is to give it. counterpart: this node's counterpart, which it has for itself.
// nobody_asked: another node than it asks, or itself, by adding the value up.
enum class Pairing : uint8_t { any, counterpart, nobody_asked };

class FetchTable;
// The fetch of one missing value.
class FetchState {
public:
	// Pieces that count as lost on the way and are to be asked for again (take_lost_pieces).
	struct LostPieces {
		int32_t sender = no_node;         // who sent them (no_node: nothing was lost)
		bool covers_all_missing = false;  // all missing pieces; else only those in the kept parity's group
	};
	// How many nodes Round::skipped_nodes and SwitchCost::switched_from each remember: a list of all of them would
	// grow with the candidates. More than a shard of the target layout has nodes, so it is seldom full; the node
	// that a full list drops counts as one never skipped, and is asked once more at most.
	static constexpr size_t max_remembered_nodes = 16;

	int32_t asked_node() const { return asked_node_; }         // the node asked last (no_node: none yet)
	bool is_due_now() const { return !asked_at_.is_set(); }    // whether or not a retry interval has passed
	Time last_asked_at() const { return last_asked_at_; }      // when a node was last chosen to be asked
	Priority priority() const { return priority_; }            // the priority it was last asked with
	uint32_t window_offset() const { return window_offset_; }  // in bytes
	uint32_t window_length() const { return window_length_; }
	Time missing_since() const { return missing_since_; }  // no_time: not looked at yet
	// How the node asked was chosen (TargetRole).
	bool is_from_holder() const { return role_ == TargetRole::holder; }
	bool is_ask_left_with_producer() const
	{
		return role_ == TargetRole::producer || role_ == TargetRole::soon_producer;
	}
	bool is_expected_soon() const
	{
		return asked_node_ != no_node && (is_from_holder() || role_ == TargetRole::soon_producer);
	}

	// ---- which node may be asked next
	// Whether this round is done with the node: it said it holds the value but made no progress with it
	// (LastAnswer::is_stalled), or it holds the value and had no place for the ask, or it was asked as a holder and
	// said it does not hold it, or it was asked while the round stopped before another (set_is_asked_past_stop). Of
	// more than max_remembered_nodes such nodes the oldest is forgotten, and may be asked again in the round.
	bool is_skipped(int32_t node) const { return find_skipped(node) != nullptr; }
	// Whether the round is done with a node because that node, which holds the value, had no place for the ask
	// (Answer::Kind::no_place). Then what is waited for is a place, which comes free as that node gives. So for the
	// rest of the round the ask is left with no node that lacks the value: not with one that will produce it
	// (Fetcher::choose_target), and the other candidates are asked only for what they hold (prepare_asks), which
	// finds a holder that this node did not know of.
	bool has_full_holder() const { return std::ranges::any_of(round_.skipped_nodes, &SkippedNode::is_full); }
	// The same for a node whose record, with this stamp, shows it to hold the value. Its answer that it does not
	// hold it was of the moment it was given: a record of a later moment stands, and the node is asked again at
	// once, not when the round is over. If it then says the same, the round is done with it: by a record that
	// keeps showing what the node keeps denying it would be asked without end.
	bool is_still_skipped(int32_t node, const Stamp &record_stamp) const
	{
		const SkippedNode *skipped = find_skipped(node);
		return skipped && !(skipped->not_held_at.time.is_set() && record_stamp > skipped->not_held_at);
	}
	// How far the round through the candidates has come (Holders::next_candidate). A node it has passed is not
	// asked as a candidate again before the next round, but it may still be asked as a holder.
	const Placement::CandidateCursor &cursor() const { return round_.cursor; }
	// The latest node that showed that it holds the value, by a piece of it or an answer, whatever its record says
	// (no_node: none). While that is the node asked, another such node does not replace it. It counts only in this
	// incarnation: after a restart the node may hold nothing.
	int32_t known_holder() const { return known_holder_.node; }
	// A whole round has asked every candidate, and none has shown that it holds the value.
	bool is_found_nowhere() const { return is_found_nowhere_; }
	const Incarnation &known_holder_incarnation() const { return known_holder_.incarnation; }
	// The counterpart at the last attempt (Holders::counterpart). is_counterpart_unresponsive: in this round the
	// ask was left with it, and at the next attempt nothing fresh was known of it. The round passes over it from
	// then on (Holders::next_candidate).
	int32_t counterpart() const { return counterpart_; }
	// The priority of an ask for the value to `node`. A step's value is asked for at Priority::step only of the
	// node that is to give it.
	Priority priority_for(const MissingValue &missing_value, int32_t node) const
	{
		const bool is_to_give_it =
			pairing_ == Pairing::any || (pairing_ == Pairing::counterpart && node == counterpart_);
		const bool is_unpaired = missing_value.priority == Priority::step && !is_to_give_it;
		return is_unpaired ? Priority::unpaired_step : missing_value.priority;
	}
	bool is_counterpart_unresponsive() const { return round_.is_counterpart_unresponsive; }
	bool is_ask_left_with_counterpart() const { return is_ask_left_with_producer() && asked_node_ == counterpart_; }

	// ---- one attempt to ask (Fetcher::ask_value)
	// The pieces that count as lost, once their deadline has passed. Each loss is returned once.
	LostPieces take_lost_pieces(Time now);
	// Starts an attempt: the value counts as missing from now if it did not already, and a stalled node is skipped.
	// is_counterpart_silent: Holders::is_counterpart_silent.
	void start_attempt(int32_t counterpart, Pairing pairing, bool is_counterpart_silent, Time now);
	// Begins a new round: no node is skipped, the cursor starts over, and the counterpart does not count as
	// unresponsive.
	void start_new_round();
	void set_cursor(const Placement::CandidateCursor &cursor) { round_.cursor = cursor; }
	// Nobody is asked: the next node has no provider slot and none is free.
	void set_waits_for_slot(bool waits) { waits_for_slot_ = waits; }
	bool waits_for_slot() const { return waits_for_slot_; }
	// The node asked is after the one before which the round stopped (Holders::next_candidate). The round's cursor
	// does not pass it, so the next attempt skips it, unless it has shown that it holds the value.
	void set_is_asked_past_stop(bool is_past_stop) { is_asked_past_stop_ = is_past_stop; }
	// A node asked besides the one the ask is left with, because its record shows it to hold the value (no_node:
	// none; Fetcher::ask_extra_nodes). The round skips it if it answers that it does not, or has no place.
	void set_extra_asked_node(int32_t node) { round_.extra_asked_node = node; }

private:
	friend class FetchTable;
	// The last answer of the known holder, which its next one is compared with (update_stalled). Cleared when
	// another node is asked.
	struct LastAnswer {
		int32_t node = no_node;              // who answered (no_node: nobody yet)
		Stamp stamp;                         // when, by that node's clock
		Priority priority = Priority::step;  // the priority the value was asked with
		uint32_t bytes_ahead = 0;            // bytes of that priority queued ahead of the value
		bool has_sent = false;               // a piece of the value came from it since
		// Between its last two answers it sent nothing of the value, and the queue ahead of the value did not
		// shrink. The next attempt skips it, unless it sends a piece first.
		bool is_stalled = false;
	};
	// is_full: it holds the value and had no place for the ask. not_held_at: the stamp of its answer that it does
	// not hold the value (no_time: it is skipped for another reason).
	struct SkippedNode {
		int32_t node = no_node;
		bool is_full = false;
		Stamp not_held_at;
	};
	// One round through the candidates. A new one begins empty (start_new_round).
	struct Round {
		std::vector<SkippedNode> skipped_nodes;  // the oldest first
		Placement::CandidateCursor cursor;
		int32_t extra_asked_node = no_node;
		bool is_counterpart_unresponsive = false;
	};
	struct KnownHolder {
		int32_t node = no_node;
		Incarnation incarnation;  // the node's when it showed so
	};
	// A suspension (FetchTable::suspend_until). until: no_time, the fetch is not suspended, and the rest says
	// nothing. as: how the value was listed when the suspension began. The entries are the fetch's in
	// FetchTable::suspended_by_time_ and suspended_by_asked_node_.
	struct Suspension {
		Time until;
		MissingValue as;
		std::multimap<Time, FetchState *>::iterator by_time_entry;
		std::multimap<int32_t, FetchState *>::iterator by_asked_node_entry;
	};
	// When the pieces that are still missing count as lost (no_time: no deadline; FetchTable::set_loss_deadline),
	// and what take_lost_pieces returns then.
	struct PendingLoss {
		Time deadline;
		LostPieces pieces;
	};
	// What switching to another node may cost (FetchTable::DuplicateCounts). It is only counted: nothing is
	// decided by it.
	struct SwitchCost {
		// The node asked was asked for pieces of the window and has not said since that it neither holds the
		// value nor keeps the ask (Answer::Kind::ask_kept): it may still send them.
		bool may_still_send = false;
		// The nodes this fetch switched from while they might still send, by ascending id, at most
		// max_remembered_nodes. A node dropped from the list counts as one never switched from.
		std::vector<int32_t> switched_from;
		// How many of those switches came before the value's size was known, and the largest window asked then.
		// They are counted in DuplicateCounts::left_in_flight once a piece brings the size.
		uint32_t unsized_switches = 0, unsized_window = 0;
		// If the list is full, the lowest id other than this node's is dropped.
		void add_switched_from(int32_t node);
		void drop_switched_from(int32_t node);
	};
	const SkippedNode *find_skipped(int32_t node) const
	{
		const auto found = std::ranges::find(round_.skipped_nodes, node, &SkippedNode::node);
		return found != round_.skipped_nodes.end() ? &*found : nullptr;
	}
	// A place in FetchTable::groups_.
	struct ListPosition {
		uint32_t group = 0, index = 0;
		auto operator<=>(const ListPosition &) const = default;
	};

	const ListPosition &position() const { return positions_.front(); }
	bool is_suspended() const { return suspension_.until.is_set(); }
	void skip_node(int32_t node, const Stamp &not_held_at = {}, bool is_full = false);
	void unskip_node(int32_t node);
	void record_sender(int32_t node);  // a piece of the value came from the node
	// the node sent a piece or said it holds the value
	void record_holder(int32_t node, const Incarnation &incarnation);
	// The known holder said that it holds the value: compares this answer with its previous one and sets
	// LastAnswer::is_stalled. min_gap: answers closer together than this are not compared.
	void update_stalled(const Answer &answer, const Stamp &stamp, Duration min_gap);

	// ---- the node asked, and the ask
	int32_t asked_node_ = no_node;
	Time asked_at_;  // when the current retry interval started (no_time: due now)
	Time last_asked_at_, missing_since_;
	Suspension suspension_;
	Priority priority_ = Priority::step;
	bool is_asked_with_slot_ = false;  // needs_slot, as the value was listed when it was last asked for
	uint32_t window_offset_ = 0, window_length_ = 0;
	TargetRole role_ = TargetRole::candidate;
	bool waits_for_slot_ = false, is_asked_past_stop_ = false;
	int32_t counterpart_ = no_node;
	Pairing pairing_ = Pairing::any;

	// ---- who may hold the value
	Round round_;
	KnownHolder known_holder_;
	bool is_found_nowhere_ = false;
	LastAnswer last_answer_;

	SwitchCost switch_cost_;
	PendingLoss loss_;

	std::vector<ListPosition> positions_;            // everywhere the value is listed, in list order
	std::list<FetchState *>::iterator order_entry_;  // its entry in FetchTable::by_asked_at_ or suspended_
};

// The missing values and their fetches. The caller sets the list place by place, and only where it changed, so an
// update costs the work of the changed places, not of the whole list.
//
// A fetch is due when it is new, and at the latest one retry interval after it was last asked, even if pieces arrive
// meanwhile. A suspended fetch is not due until its suspension ends (suspend_until).
class FetchTable {
public:
	// What take_piece did with a piece.
	struct PieceResult {
		bool is_used = false;                    // it was stored, or it is a parity kept for later
		bool is_first = false;                   // the first piece of its value
		bool is_added = false;                   // a missing piece was stored
		Priority priority = Priority::step;      // the priority the value was asked with
		int32_t log_stage = no_stage;            // MissingValue::log_stage
		std::optional<std::vector<char>> whole;  // the value's bytes, once complete
	};
	// What switching from one node to another cost.
	// - switches: how often a fetch switched from a node that might still send pieces of its window.
	// - left_in_flight: the pieces of those windows, as far as they lie within the value, whether they have arrived
	//   or not.
	// - after_switch: duplicate pieces from nodes switched from that way.
	// - from_search: duplicate pieces from any other node except the one asked.
	//
	// Parities do not count, nor do pieces of a value that is not being fetched.
	struct DuplicateCounts {
		uint64_t switches = 0, left_in_flight = 0, after_switch = 0, from_search = 0;
		DuplicateCounts &operator+=(const DuplicateCounts &other);
	};

	// slots: where the values asked from each node at a priority no step waits for are counted (nullptr: nowhere).
	explicit FetchTable(ProviderSlots *slots = nullptr)
		: slots_(slots)
	{
	}
	~FetchTable();                            // takes its counts out of slots_
	FetchTable(const FetchTable &) = delete;  // by_asked_at_ points into states_
	FetchTable &operator=(const FetchTable &) = delete;

	// ---- the missing values, in the order they are asked for: by group, then by place in the group
	// Call commit() after the last change. It stops fetching each value that no place lists and drops its pieces. A
	// newly listed value is due at once. A value that arrived whole and is still listed is fetched again: its local
	// place did not take it, or has dropped it since. nullopt: nothing is missing at that place. replace_all: sets
	// the whole list as one group, and commits.
	void resize_groups(size_t count);
	void resize_group(size_t group, size_t count);
	void set_missing(size_t group, size_t index, const std::optional<MissingValue> &missing_value);
	void set_missing(size_t group, const std::vector<MissingValue> &missing_values);
	void commit();
	void replace_all(const std::vector<MissingValue> &missing_values);
	// Each value once, as the first place that lists it has it.
	std::vector<MissingValue> missing_values() const;
	const MissingValue &missing_value(const FetchState &fetch) const
	{
		return *groups_[fetch.position().group][fetch.position().index];
	}
	// nullptr: the value is not listed, or it arrived whole since the last commit().
	template <class Self> auto *find(this Self &self, const ValueName &name)
	{
		return common::find_in(self.states_, name);
	}
	size_t size() const { return states_.size(); }
	const std::map<ValueName, FetchState> &all() const { return states_; }
	// Each value whose fetch ended since the last call, whether it arrived or is not wanted any more.
	std::vector<ValueName> take_ended() { return std::exchange(ended_, {}); }
	const PieceAssembly *find_assembly(const ValueName &name) const;  // nullptr: no piece arrived yet
	// Whether every missing partial sum in the sum's group is on its way (true if none is missing).
	bool are_partial_sums_expected(const FetchState &sum) const;

	// ---- asking (Fetcher::ask_value)
	// The fetches due now, in list order. This also ends the suspension of each fetch whose asked node is among
	// changed_nodes: what that node said about the ask may not hold any more.
	std::vector<FetchState *> collect_due(
		const std::vector<int32_t> &changed_nodes, Time now, Duration retry_interval);
	// To verify: compares `due` and the number of suspended fetches with a walk over the whole list.
	bool verify_due(const std::vector<FetchState *> &due, Time now, Duration retry_interval) const;
	// Records that the value is asked of this node, at the priority it is listed with (no_node: of nobody, and the
	// node asked before stays recorded). A retry interval starts, and a suspension ends. If the node differs from
	// the one asked before, the last answer is dropped: only answers of one node are compared. `now` must not be
	// earlier than at any call before.
	void set_asked_node(FetchState &fetch, int32_t node, TargetRole role, Time now);
	// The asks to send to the node asked, for the pieces missing within `window` bytes from the first missing one.
	// If that node sent the lost pieces, they are asked for as lost (Ask::is_for_lost_bytes). If only the kept
	// parity's group was lost, that group alone is asked for, because the rest may still be in flight. A value that
	// needs a slot is asked with Ask::only_if_held: a node that kept the ask would send the value after its slot
	// has expired. So is a value of which a holder had no place for the ask (FetchState::has_full_holder). Records
	// in the fetch the window that is asked for.
	std::vector<Ask> prepare_asks(FetchState &fetch, uint32_t window, const FetchState::LostPieces &lost);
	// The node asked keeps the ask, and there is nothing to tell it: the fetch is not due before `until`. If it is
	// suspended already, the earlier time wins. The suspension ends sooner if the value is asked for again, a piece
	// of it is stored, it comes to be listed otherwise than now (missing_value), a node says it holds it, the node
	// asked says it does not keep the ask, that node is among the changed_nodes of collect_due, or the loss
	// deadline passes.
	void suspend_until(FetchState &fetch, Time until);
	// Ends a suspension by this time at the latest. No effect on a fetch that is not suspended.
	void limit_suspension(FetchState &fetch, Time deadline);

	// ---- answers and pieces
	// Records what a node answered about a value. stamp: the answer's. min_gaps: by priority, how far apart two
	// answers must be to be compared (Timing::min_answer_comparison_gap).
	//
	// The node does not hold the value: if it was asked as a holder, the round skips it, and the value is due at
	// once. Otherwise the ask stays with it, and a suspension ends unless it keeps the ask
	// (Answer::Kind::ask_kept).
	//
	// The node holds the value but has no place for the ask (Answer::Kind::no_place): it counts as a holder, the
	// round skips it (FetchState::has_full_holder), and the value is due at once, for the next node that holds it.
	//
	// The node holds the value: it becomes the known holder, unless the node asked is one already. The next attempt
	// skips a known holder that has made no progress since its previous answer: it sent no piece of the value, not
	// even a duplicate, and no fewer bytes are queued ahead of the value. Only answers from one incarnation and at
	// one priority are compared. An answer that says the node is reading is not compared, and the comparison starts
	// afresh after it: nothing leaves before the read ends.
	void record_answer(
		const Answer &answer, int32_t node, const Stamp &stamp, const ByPriority<Duration> &min_gaps);
	// Takes a piece that arrived from this node in this incarnation. max_jitter: that of the link from the node.
	//
	// If the piece is a parity that is kept (PieceAssembly::kept_parity), the pieces of its group that are still
	// missing after `max_jitter` count as lost. Once half of the window has arrived the fetch is due at once, so
	// that the next window follows without a gap. The last window of a value is excepted
	// (PieceAssembly::has_first_half_of_window).
	PieceResult take_piece(
		const Piece &piece, int32_t node, const Incarnation &incarnation, Time now, Duration max_jitter);
	// Whether some fetch may have reached its loss deadline.
	bool is_loss_due(Time now) const { return next_loss_deadline_ && *next_loss_deadline_ <= now; }
	// Everything of the value that is still missing at the deadline counts as lost on the way from the sender. No
	// effect if the value is not being fetched.
	void set_loss_deadline(const ValueName &name, Time deadline, int32_t sender);

	// ----
	const DuplicateCounts &duplicate_counts() const { return duplicate_counts_; }
	// The bytes of the values arriving in pieces, kept parities included.
	uint64_t memory_bytes() const;
	// Memory budget for each value fetched at once: its fetch and its assembly, without the bytes of the pieces;
	// two places that list it; its entries in the orders and indexes below; and the nodes it remembers. A value
	// that arrived whole or is not wanted has given these up before it is in the lists for the next commit().
	// max_value_bytes: of the longest value, for the bit per piece.
	static uint64_t bytes_per_name(uint64_t max_value_bytes)
	{
		constexpr uint64_t places = 2, byte_vectors = 2;  // the assembly's, the kept parity's
		return tree_entry_bytes<decltype(states_)::value_type> +
			tree_entry_bytes<decltype(assemblies_)::value_type> +
			places * sizeof(std::optional<MissingValue>) +
			allocated_bytes(places * sizeof(FetchState::ListPosition)) +
			allocated_bytes(2 * sizeof(void *) + sizeof(FetchState *)) +  // in by_asked_at_ or suspended_
			tree_entry_bytes<decltype(suspended_by_time_)::value_type> +
			tree_entry_bytes<decltype(suspended_by_asked_node_)::value_type> +
			allocated_bytes(FetchState::max_remembered_nodes * sizeof(FetchState::SkippedNode)) +
			allocated_bytes(FetchState::max_remembered_nodes * sizeof(int32_t)) +
			allocated_bytes(max_value_bytes / piece_bytes / 8 + sizeof(uint64_t)) + byte_vectors * 16;
	}
	static uint64_t max_memory_bytes(uint64_t names, uint64_t max_value_bytes)
	{
		return names * bytes_per_name(max_value_bytes);
	}
	// As text: what is asked from whom, which nodes this round skips, and how many pieces are missing of what is
	// arriving.
	std::string describe_waiting(Time now) const;

private:
	bool is_missing_at(const ValueName &name, const FetchState::ListPosition &position) const;
	// Whether this place decides how the value is asked for.
	bool is_first_position(const ValueName &name, const FetchState::ListPosition &position) const;
	void add_position(const ValueName &name, const FetchState::ListPosition &position);
	void remove_position(const ValueName &name, const FetchState::ListPosition &position);
	void erase(std::map<ValueName, FetchState>::iterator entry);  // ends the fetch
	void count_asked(const FetchState &fetch, int delta);         // in slots_; delta: 1 or -1
	void make_due(FetchState &fetch);                             // it is due now, and its suspension ends
	// The fetch is due again one retry interval after `now`, and its suspension ends. by_asked_at_ is sorted by
	// `now`.
	void restart_retry_interval(FetchState &fetch, Time now);
	// Whether the fetch is suspended and the value is listed otherwise than when the suspension began: the ask that
	// the node keeps may differ from the entry.
	bool is_suspension_outdated(const FetchState &fetch) const;
	// Ends the suspension, if there is one. Returns the list that still has the fetch; the caller must move it or
	// erase it.
	std::list<FetchState *> &end_suspension(FetchState &fetch);
	// A missing piece was stored, and others are still missing.
	void on_piece_added(FetchState &fetch, const PieceAssembly &assembly, Time now);
	// Takes the complete bytes and ends the fetch.
	std::vector<char> finish_value(std::map<ValueName, FetchState>::iterator entry);
	// The two cases of record_answer.
	void record_not_held(FetchState &fetch, int32_t node, const Stamp &stamp, bool is_ask_kept);
	void record_held(FetchState &fetch, const Answer &answer, int32_t node, const Stamp &stamp, Duration min_gap);

	// Counts what switching from the node asked for this one may cost (DuplicateCounts). Call it before asked_node_
	// changes.
	void record_switch(FetchState &fetch, int32_t node);
	// The same for the switches made before the value's size was known. total_bytes: that size.
	void count_unsized_switches(FetchState &fetch, uint32_t total_bytes);
	void count_duplicate(const FetchState &fetch, const Piece &piece, int32_t node);

	// The deadline is one max jitter after the arrival of something that lost_pieces.sender sent after those
	// pieces: a datagram arrives at most that much before one sent ahead of it, so what is still missing by then
	// will not come.
	//
	// A deadline for all pieces is never replaced. Until there is one the latest call counts, because only the
	// latest parity is kept.
	void set_loss_deadline(FetchState &fetch, Time deadline, const FetchState::LostPieces &lost_pieces);
	void lower_next_loss_deadline(Time deadline);
	void make_lost_due(Time now);  // those past their loss deadline

	ProviderSlots *const slots_;
	std::map<ValueName, PieceAssembly> assemblies_;  // values with at least one piece so far
	// A value that arrived whole has no entry until the next commit().
	std::map<ValueName, FetchState> states_;
	std::vector<std::vector<std::optional<MissingValue>>> groups_;  // the missing values, by place
	// Values that lost their last place since the last commit().
	std::vector<ValueName> unwanted_names_;
	std::vector<ValueName> ended_;  // for take_ended()
	// Values that arrived whole since the last commit(), with the places that listed them.
	std::vector<std::pair<ValueName, std::vector<FetchState::ListPosition>>> completed_;
	// Fetches that are not suspended: first those due now, then the others by asked_at_, the earliest first.
	std::list<FetchState *> by_asked_at_;
	// Suspended fetches, indexed by the end of the suspension and by the node asked.
	std::list<FetchState *> suspended_;
	std::multimap<Time, FetchState *> suspended_by_time_;
	std::multimap<int32_t, FetchState *> suspended_by_asked_node_;
	std::optional<Time> next_loss_deadline_;  // no loss deadline is earlier (nullopt: none is set)
	DuplicateCounts duplicate_counts_;
};

}  // namespace protocol
