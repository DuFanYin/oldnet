// The values an endpoint is fetching: which ones are missing and in what order, the state of each fetch (which node was
// asked, for which window, when), and the pieces that have arrived so far. The caller decides why a value is missing
// and which node to ask.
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

#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/exchange/provider_slots.h"
#include "protocol/membership/placement.h"
#include "protocol/serving/run_inputs.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/pieces.h"

namespace protocol {

// A value this endpoint lacks, and how it may be asked for.
struct MissingValue {
	ValueName name;
	// A node that probably holds the value (no_node: none known).
	int32_t likely_holder = no_node;
	// Set for a sum that this node can add up from the partial sums in the same group. While all of those are on
	// their way, the sum is asked only from a node that holds it.
	bool can_be_summed_here = false;
	BlockedSince blocked_since = BlockedSince::first_asked;
	// The value fills a gap in the log of this node's stage (RunInput::Kind::log). A holder in this stage is asked
	// first, then one in the other stage that logs the value. If no holder is known, only nodes that may have this
	// stage's log are asked. Different steps start at different nodes.
	bool is_for_log = false;
	Priority priority = Priority::step;    // sent with the ask
	bool only_from_likely_holder = false;  // likely_holder said it has the value: nobody else is asked
	bool operator==(const MissingValue &) const = default;
};

// Whether asking for this value takes a provider slot (ProviderSlots): true for ranges of weights or tables and for
// values that fill a log. Several of these are fetched at once, and no step waits for them. Such a value is asked only
// from a node that may already hold it; the ask is never left with a producer. The request and the tokens missing from
// the headers take no slot.
inline bool needs_slot(const MissingValue &missing_value)
{
	return missing_value.priority != Priority::step &&
		(missing_value.is_for_log || is_stored_object(missing_value.name));
}

// Why a node was chosen. candidate: next in the round, it may hold the value. holder: it is known to hold the value.
// producer: it will produce the value, and the ask is left with it until then. soon_producer: the same, and it will do
// so soon (FetchHook::ProducerChoice::is_soon).
enum class TargetRole : uint8_t { candidate, holder, producer, soon_producer };

class FetchTable;
// The fetch of one missing value.
class FetchState {
public:
	// Pieces that count as lost on the way and are to be asked for again (take_lost_pieces).
	struct LostPieces {
		int32_t sender = no_node;         // who sent them (no_node: nothing was lost)
		bool covers_all_missing = false;  // all missing pieces; else only those in the kept parity's group
	};
	// How many nodes skipped_nodes_ and switched_from_ each remember.
	static constexpr size_t max_remembered_nodes = 16;

	int32_t asked_node() const { return asked_node_; }  // the node asked last (no_node: none yet)
	uint64_t asked_at() const { return asked_at_; }     // 0: due now
	bool is_due_now() const { return asked_at_ == 0; }
	uint64_t last_asked_at() const { return last_asked_at_; }
	Priority priority() const { return priority_; }            // the priority it was last asked with
	uint32_t window_offset() const { return window_offset_; }  // in bytes
	uint32_t window_length() const { return window_length_; }
	uint64_t missing_since() const { return missing_since_; }  // 0: not looked at yet
	// How the node asked was chosen: as a holder, or as a producer the ask is left with.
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
	// Whether this round is done with the node: it said it holds the value but sent nothing of it (is_stalled_), or
	// it was asked as a holder and said it does not hold it. Only the last max_remembered_nodes are remembered. An
	// older one counts as not skipped and may be asked once more in the round. The newest is always remembered, so
	// no node is asked again right after it was skipped.
	bool is_skipped(int32_t node) const
	{
		return std::find(skipped_nodes_.begin(), skipped_nodes_.end(), node) != skipped_nodes_.end();
	}
	// How far the round through the candidates has come (Holders::next_candidate). A node asked in the round is not
	// asked that way again until the next round, but it may still be asked as a holder.
	const Placement::CandidateCursor &cursor() const { return cursor_; }
	// A node that holds the value judging by what it sent, whatever its record says: a piece of the value, or an
	// answer that it holds it. This is the node asked if that is such a node, else the latest such node (no_node:
	// none). It counts only in this incarnation: after a restart the node may hold nothing.
	int32_t known_holder() const { return known_holder_; }
	const Incarnation &known_holder_incarnation() const { return known_holder_incarnation_; }
	// The counterpart at the last attempt (Holders::counterpart). is_counterpart_unresponsive: the ask was left
	// with it while nothing fresh was heard from it, and it did not answer. The rest of the round passes over it,
	// unless it says it holds the value.
	int32_t counterpart() const { return counterpart_; }
	bool is_counterpart_unresponsive() const { return is_counterpart_unresponsive_; }
	bool is_ask_left_with_counterpart() const { return is_ask_left_with_producer() && asked_node_ == counterpart_; }

	// ---- one attempt to ask (Fetcher::ask_value)
	// The pieces that count as lost, once their deadline has passed. Each loss is returned once.
	LostPieces take_lost_pieces(uint64_t now);
	// Starts an attempt. The value counts as missing from now if it did not already, a stalled node is skipped, and
	// the counterpart is stored. is_counterpart_silent: the ask was left with the counterpart, and nothing fresh
	// was heard from it since (Holders::is_counterpart_silent).
	void start_attempt(int32_t counterpart, bool is_counterpart_silent, uint64_t now);
	// Begins a new round: no node is skipped, the cursor starts over, and the counterpart is treated like any other
	// node.
	void start_new_round();
	void set_cursor(const Placement::CandidateCursor &cursor) { cursor_ = cursor; }
	// Nobody is asked: the next node has no provider slot and none is free.
	void set_waits_for_slot(bool waits) { waits_for_slot_ = waits; }

private:
	friend class FetchTable;
	// The last answer of known_holder_. Its next answer is compared with this one (update_stalled). Cleared when
	// another node is asked.
	struct LastAnswer {
		int32_t node = no_node;              // who answered (no_node: nobody yet)
		Stamp stamp;                         // when, by that node's clock
		Priority priority = Priority::step;  // the priority the value was asked with
		uint32_t bytes_ahead = 0;            // bytes of that priority queued ahead of the value
		bool has_sent = false;               // a piece of the value came from it since
	};
	// A place in FetchTable::groups_.
	struct ListPosition {
		uint32_t group = 0, index = 0;
		auto operator<=>(const ListPosition &) const = default;
	};

	const ListPosition &position() const { return positions_.front(); }
	// skip_node: the node is not asked again in this round. unskip_node: it sends again, so it may be.
	void skip_node(int32_t node);
	void unskip_node(int32_t node);
	void record_sender(int32_t node);  // a piece of the value came from the node
	// the node sent a piece or said it holds the value
	void record_holder(int32_t node, const Incarnation &incarnation);
	// known_holder_ says that it holds the value. Compares this answer with its previous one and sets is_stalled_.
	// stamp: the answer's. min_gap: answers closer together than this are not compared.
	void update_stalled(const Answer &answer, const Stamp &stamp, uint64_t min_gap);
	// If the list is too long, the lowest id other than this node's is dropped.
	void add_switched_from(int32_t node);
	void drop_switched_from(int32_t node);

	int32_t asked_node_ = no_node;
	uint64_t asked_at_ = 0, last_asked_at_ = 0, missing_since_ = 0;
	uint64_t suspended_until_ = 0;  // not looked at before then (0: not suspended)
	Priority priority_ = Priority::step;
	uint32_t window_offset_ = 0, window_length_ = 0;
	TargetRole role_ = TargetRole::candidate;

	std::vector<int32_t> skipped_nodes_;  // the oldest first
	Placement::CandidateCursor cursor_;
	int32_t known_holder_ = no_node;
	Incarnation known_holder_incarnation_;
	LastAnswer last_answer_;
	// Between its last two answers known_holder_ sent nothing of the value, and the queue ahead of the value did
	// not shrink. The next attempt skips it.
	bool is_stalled_ = false;
	bool waits_for_slot_ = false;  // nobody is asked, because no provider slot is free
	int32_t counterpart_ = no_node;
	bool is_counterpart_unresponsive_ = false;

	// ---- what switching to another node may cost (FetchTable::DuplicateCounts)
	// asked_node_ may still send pieces of the window: it was asked for them, and it has not said since that it
	// neither holds the value nor keeps the ask (Answer::is_ask_kept).
	bool may_still_send_ = false;
	// The nodes this fetch switched away from while they might still send, by ascending id. At most
	// max_remembered_nodes: a node dropped from the list counts as one never switched from.
	std::vector<int32_t> switched_from_;
	// How many of those switches came before the value's size was known, and the largest window asked then. Their
	// cost is counted once a piece brings the size.
	uint32_t unsized_switches_ = 0, unsized_window_ = 0;

	// When the missing pieces count as lost, if they are still missing then (0: no deadline;
	// FetchTable::set_loss_deadline). loss_covers_all_missing_: all missing pieces; else only those in the kept
	// parity's group.
	uint64_t loss_deadline_ = 0;
	bool loss_covers_all_missing_ = false;
	int32_t lost_sender_ = no_node;  // who sent the lost pieces

	std::vector<ListPosition> positions_;            // everywhere the value is listed, in list order
	std::list<FetchState *>::iterator order_entry_;  // its entry in FetchTable::by_asked_at_ or suspended_
	// Valid only while suspended: its entries in FetchTable::suspended_by_time_ and suspended_by_asked_node_.
	std::multimap<uint64_t, FetchState *>::iterator by_time_entry_;
	std::multimap<int32_t, FetchState *>::iterator by_asked_node_entry_;
};

// The missing values and their fetches. The list of missing values is set place by place, and only where it changed, so
// an update costs the work of the changed places, not of the whole list.
//
// A fetch is due when it is new, and again one retry interval after it was last asked, whether pieces arrive meanwhile
// or not. A suspended fetch is due only when its suspension ends (suspend_until).
class FetchTable {
public:
	// What take_piece did with a piece.
	struct PieceResult {
		bool is_accepted = false;                // the value is being fetched, and the piece is no duplicate
		bool is_first = false;                   // the first piece of its value
		bool is_stored = false;                  // it filled a gap; else it is a parity kept for later
		Priority priority = Priority::step;      // the priority the value was asked with
		std::optional<std::vector<char>> whole;  // the value's bytes, once complete
	};
	// What switching from one node to another cost.
	// - switches: how often a fetch left a node that might still send pieces of its window.
	// - left_in_flight: the pieces of those windows, as far as they lie within the value. That many may arrive on
	//   top of what the next node sends.
	// - after_switch: duplicate pieces from nodes left that way. At most `left_in_flight`, plus what the network
	//   duplicated.
	// - from_search: duplicate pieces from any other node except the one asked, such as one asked in an extra
	//   search.
	//
	// Parities do not count, nor do pieces of a value that is no longer fetched.
	struct DuplicateCounts {
		uint64_t switches = 0, left_in_flight = 0, after_switch = 0, from_search = 0;
		DuplicateCounts &operator+=(const DuplicateCounts &other);
	};

	// slots: where the values asked from each node at a priority no step waits for are counted. arriving_changed:
	// gets a value's name when its pieces start or stop arriving. Either may be nullptr.
	explicit FetchTable(ProviderSlots *slots = nullptr, std::vector<ValueName> *arriving_changed = nullptr)
		: slots_(slots),
		  arriving_changed_(arriving_changed)
	{
	}
	~FetchTable();                            // takes its counts out of slots_
	FetchTable(const FetchTable &) = delete;  // by_asked_at_ points into states_
	FetchTable &operator=(const FetchTable &) = delete;

	// ---- the missing values, in the order they are asked for: by group, then by place in the group
	// Call commit() after the last change. It stops fetching each value that is no longer listed anywhere and drops
	// its pieces. A value that arrived whole and is still listed is fetched again: its store did not take it, or
	// has dropped it since. A newly listed value is due at once. nullopt: nothing is missing at that place.
	// replace_all: sets the whole list as one group, and commits.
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
	const FetchState *find(const ValueName &name) const;
	FetchState *find(const ValueName &name) { return const_cast<FetchState *>(std::as_const(*this).find(name)); }
	size_t size() const { return states_.size(); }
	const std::map<ValueName, FetchState> &all() const { return states_; }
	// The values whose fetch ended since the last call.
	std::vector<ValueName> take_ended() { return std::exchange(ended_, {}); }
	const PieceAssembly *find_assembly(const ValueName &name) const;  // nullptr: no piece arrived yet
	// Whether every missing partial sum in the sum's group is on its way.
	bool are_partial_sums_expected(const FetchState &sum) const;
	// Whether a value is being asked for at this priority. A value that waits only for a provider slot counts too,
	// at the priority it is listed with.
	bool is_fetching(Priority priority) const;

	// ---- asking (Fetcher::ask_value)
	// The fetches due now, in list order: those marked due, those whose suspension or loss deadline is over, and
	// those last asked `retry_interval` or longer ago. A fetch suspended at one of changed_nodes is due too:
	// something heard from that node changed (its record, its incarnation, or whether it answers).
	std::vector<FetchState *> collect_due(
		const std::vector<int32_t> &changed_nodes, uint64_t now, uint64_t retry_interval);
	// For verification: checks `due` and the number of suspended fetches by walking the whole list.
	bool verify_due(const std::vector<FetchState *> &due, uint64_t now, uint64_t retry_interval) const;
	// The value was asked for, or looked at, now. The fetch is due again one retry interval later, and its
	// suspension ends. `now` must not be earlier than at any call before: by_asked_at_ is sorted by it.
	void restart_retry_interval(FetchState &fetch, uint64_t now);
	// Records that the value is asked of this node, at the priority the value is listed with. The last answer is
	// dropped if the node differs: only answers of one node are compared. no_node: nobody is asked, the node asked
	// before stays recorded, and the fetch is due again one retry interval later.
	void set_asked_node(FetchState &fetch, int32_t node, TargetRole role, uint64_t now);
	// Returns the asks to send to the node asked, for the pieces missing within `window` bytes from the first
	// missing one. If that node sent the lost pieces, they are asked for as lost (Ask::is_for_lost_bytes). If only
	// the kept parity's group was lost, that group alone is asked for, because the rest may still be in flight. A
	// value that needs a slot is asked with Ask::only_if_held: a node that kept the ask would send the value when
	// its slot has long expired.
	std::vector<Ask> make_asks(FetchState &fetch, uint32_t window, const FetchState::LostPieces &lost);
	// Suspends the fetch until this time, which must be later than now: the node asked keeps the ask, and there is
	// nothing new to tell it. The suspension ends early if the value is asked for again, a piece of it arrives, its
	// entry in the list changes, a node says it holds it, the node asked no longer keeps the ask, anything heard
	// from that node changes, or the loss deadline passes. If the fetch is already suspended, the earlier time
	// wins.
	void suspend_until(FetchState &fetch, uint64_t until);
	// Ends a suspension by this time at the latest. No effect on a fetch that is not suspended.
	void limit_suspension(FetchState &fetch, uint64_t deadline);

	// ---- answers and pieces
	// What this node answered about a value. stamp: the answer's. min_gaps: by priority, how far apart two answers
	// must be to be compared (Timing::min_answer_comparison_gap).
	//
	// It does not hold the value: if it was asked as a holder, it is skipped and the next node is asked at once.
	// Otherwise the ask stays with it, and a suspension ends unless it keeps the ask (Answer::is_ask_kept).
	//
	// It holds the value: it becomes the known holder, unless the node asked is one already. The fetch stays with
	// the known holder while that node makes progress. Progress means that since its previous answer it sent a
	// piece of the value, even a duplicate, or fewer bytes are queued ahead of the value. Without progress the next
	// attempt skips it, unless a piece comes from it first (is_stalled_).
	//
	// Only answers of one node are compared, by that node's own clock, in one incarnation and at one priority.
	// min_gaps gives the node time to send something in between. An answer that says it is reading is not compared,
	// and the next answer starts the comparison afresh: nothing leaves before the read ends.
	void record_answer(const Answer &answer, int32_t node, const Stamp &stamp,
		const std::array<uint64_t, priority_count> &min_gaps);
	// Takes a piece that arrived from this node in this incarnation.
	//
	// A parity (Piece::parity_count) restores the missing piece of its group if exactly one is missing. If none is
	// missing it is dropped. If several are missing it is kept (PieceAssembly::kept_parity), and those still
	// missing after `jitter_span` count as lost. jitter_span: that of the link from the node.
	//
	// Once half of the window has arrived the fetch is due at once, so that the next window follows without a gap.
	// The last window of a value is excepted (PieceAssembly::has_first_half_of_window).
	PieceResult take_piece(
		const Piece &piece, int32_t node, const Incarnation &incarnation, uint64_t now, uint64_t jitter_span);
	// Whether some fetch may have reached its loss deadline.
	bool is_loss_due(uint64_t now) const { return next_loss_deadline_ != 0 && next_loss_deadline_ <= now; }
	// Everything of the value that is still missing at the deadline counts as lost on the way from the sender. No
	// effect if the value is not being fetched.
	void set_loss_deadline(const ValueName &name, uint64_t deadline, int32_t sender);

	// ----
	const DuplicateCounts &duplicate_counts() const { return duplicate_counts_; }
	// The bytes of the values arriving in pieces, kept parities included.
	uint64_t memory_bytes() const;
	// Memory budget for each value fetched at once, in bytes: its state in the map (344), two places in the list
	// with their entries (104), its entry in by_asked_at_ (32), its entries while suspended (128), the skipped
	// nodes and those switched from (168), and its assembly without the bytes of the pieces (316). Rounded up.
	static constexpr uint64_t bytes_per_name = 1096;
	static uint64_t max_memory_bytes(uint64_t names) { return names * bytes_per_name; }
	// For logs: what is asked from whom, and how many pieces are missing of what is arriving.
	std::string describe_waiting(uint64_t now) const;

private:
	bool is_missing_at(const ValueName &name, const FetchState::ListPosition &position) const;
	// Whether this place decides how the value is asked for.
	bool is_first_position(const ValueName &name, const FetchState::ListPosition &position) const;
	void add_position(const ValueName &name, const FetchState::ListPosition &position);
	void remove_position(const ValueName &name, const FetchState::ListPosition &position);
	void erase(std::map<ValueName, FetchState>::iterator entry);  // ends the fetch
	void count_asked(const FetchState &fetch, int delta);         // in slots_; delta: 1 or -1
	void make_due(FetchState &fetch);                             // it is due now, and its suspension ends
	// Ends the suspension, if there is one. Returns the list that still has the fetch; the caller must move it or
	// erase it.
	std::list<FetchState *> &end_suspension(FetchState &fetch);
	PieceAssembly &start_assembly(const ValueName &name);  // created if no piece came yet
	// The piece filled a gap, and others are still missing.
	void on_piece_stored(FetchState &fetch, const PieceAssembly &assembly, uint64_t now);
	// Takes the complete bytes and ends the fetch.
	std::vector<char> finish_value(std::map<ValueName, FetchState>::iterator entry);
	// The two cases of record_answer.
	void record_not_held(FetchState &fetch, int32_t node, bool is_ask_kept);
	void record_held(FetchState &fetch, const Answer &answer, int32_t node, const Stamp &stamp, uint64_t min_gap);

	// Counts what leaving the node asked for this one may cost. Call it before asked_node_ changes.
	void record_switch(FetchState &fetch, int32_t node);
	// The same for the switches made before the value's size was known. total_bytes: that size.
	void count_unsized_switches(FetchState &fetch, uint32_t total_bytes);
	void count_duplicate(const FetchState &fetch, const Piece &piece, int32_t node);

	// Sets the deadline after which missing pieces count as lost. covers_all_missing: every missing piece; else
	// only those in the kept parity's group. The evidence is something the node sent after them: a parity of their
	// group, or a value it produced later (FetchHook::on_piece). A datagram arrives at most one jitter span before
	// one sent ahead of it, so what is still missing one span later will not come.
	//
	// Once a deadline for all pieces is set, later calls change nothing. Until then the latest call counts, because
	// only the latest parity is kept.
	void set_loss_deadline(FetchState &fetch, uint64_t deadline, bool covers_all_missing, int32_t sender);
	void lower_next_loss_deadline(uint64_t deadline);
	void make_lost_due(uint64_t now);  // those past their loss deadline

	ProviderSlots *const slots_;
	std::vector<ValueName> *const arriving_changed_;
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
	// Suspended fetches, with an index by the end of the suspension and one by the node asked.
	std::list<FetchState *> suspended_;
	std::multimap<uint64_t, FetchState *> suspended_by_time_;
	std::multimap<int32_t, FetchState *> suspended_by_asked_node_;
	uint64_t next_loss_deadline_ = 0;  // no loss deadline is earlier (0: none is set)
	DuplicateCounts duplicate_counts_;
};

}  // namespace protocol
