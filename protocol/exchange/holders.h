// Which nodes hold a value or may hold it, as far as this node knows: by what the other nodes say of themselves and by
// the placement. Fetcher::choose_target chooses among them. The only state kept here is about the lane's request: how
// far each node's log is, and which node has the request itself.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/peer_log_progress.h"
#include "protocol/exchange/provider_slots.h"
#include "protocol/membership/liveness.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/serving/hosted_shard.h"

namespace protocol {

class Holders {
public:
	// The most nodes looked at for one value (candidates_from_own_offset), and the most candidates passed over in
	// one call (next_candidate). They bound the work of one ask, which must not grow with the nodes of a shard or
	// with those that store one. Too few cost time: a holder past them is reached only by going round, a round
	// later at most. Too many cost only that work.
	static constexpr int max_candidates_looked_at = 32;
	static constexpr int max_skipped = 8;

	struct NextCandidate {
		int32_t node = no_node;             // no_node: ask nobody
		Placement::CandidateCursor cursor;  // how far the round came (for FetchState::set_cursor)
		bool round_done = false;            // no candidate was left in this round
		bool waits_for_slot = false;        // the next candidate has no slot, and none is free
		bool is_past_stop = false;          // `node` is after one that has none (next_candidate)
	};

	// hosted_shard, slots: this node's own.
	Holders(const Env &env, const Verifier &verify, const PeerRecords &peer_records, const Placement &placement,
		const Liveness &liveness, const HostedShard &hosted_shard, const ProviderSlots &slots);

	// ---- the lane's request
	// The lane computes this request (nullptr: none). What was kept about the one before is dropped.
	void switch_request(const RequestId *request);
	// Reads the records of these nodes again; the first call after switch_request reads every node heard so far
	// instead. Returns the nodes it read.
	std::vector<int32_t> update_nodes(const std::vector<int32_t> &changed_nodes, Time now);
	// What is known of the node, fresh or not, if its lane record is about the lane's request (nullptr otherwise).
	const PeerRecord *find_record_of_request(int32_t node) const;
	// The farthest step to which any node says it has the log of this node's own stage, whether or not it is there
	// (no_step: no node reports one, or this node is on no shard).
	int32_t max_stage_log_step() const { return log_progress_.max_step(own_stage()); }
	// Whether the request waits for this node to catch up: its stage's logs are past the step after its KV cache,
	// and every other node on its shard has said, since those logs last grew, that it is no farther. What a node
	// said before that tells nothing: the logs have a step only once some node on each shard of the stage computed
	// the step before it, so then one of them was farther. If the request does wait, the logs grow no more, and
	// each needs to say it once. Called at every reconcile while there is a run. last_token_step:
	// RequestHeaders::last_token_step.
	void update_is_holding_up(int32_t kv_cache_step, int32_t last_token_step, Time now);
	bool is_holding_up() const { return is_holding_up_; }
	// Whether every other node on its shard has said so of this KV cache step.
	bool is_none_past(int32_t kv_cache_step) const
	{
		return others_on_shard_.have_all_said && others_on_shard_.farthest_kv_cache_step <= kv_cache_step;
	}
	// The nodes that have not said how far they are, and are to be asked now. Empty while this node is not behind.
	std::vector<int32_t> nodes_to_ask_how_far(Time now) const;
	// The nodes to ask now whether they have the log of this node's stage though they are not on it: they left it,
	// or keep its log with the snapshots of this node's shard. They say so to a node of that stage alone
	// (NamedLaneRecord::receiver_stage_log), so they must first hear from this one. They are asked while this
	// node's log lacks the step before the last token's and fewer nodes than there are provider slots say that they
	// have it: in turn, from this node's own place on, those that the roster lists for the stage, then, if the last
	// snapshot is past this node's log, those that store the shard. One is asked again if it did not answer, or if
	// it had a part and what it said is no longer fresh. At most max_candidates_looked_at are looked at in one
	// call.
	std::vector<int32_t> nodes_to_ask_for_log(int32_t own_log_step, int32_t last_token_step, Time now);
	// The node last heard to say it has the request (no_node: none).
	int32_t request_holder() const { return request_holder_; }

	// ---- one node and one value
	// What a node's record says counts only while it is fresh. A node with no fresh record may be tried all the
	// same, but an unresponsive one only when an ask to it is due (PeerRecords::is_ask_due).

	// Whether an ask can be sent to the endpoint: it is another node, or a requester that was heard from, whose
	// address came with its datagrams.
	bool has_address(int32_t endpoint) const
	{
		return endpoint != no_node && endpoint != env_.id &&
			(env_.layout.is_node(endpoint) || peer_records_.has_heard_from(endpoint));
	}
	// It was heard from, and it is not unresponsive.
	bool can_be_asked(int32_t endpoint, Time now) const { return peer_records_.can_be_asked(endpoint, now); }
	// Nothing fresh is known of the node or it is unresponsive, and an ask to it is due.
	bool should_probe(int32_t node, Time now) const;
	// The ask is left with the counterpart, and nothing fresh is known of it, but it does not count as unresponsive
	// yet.
	bool is_counterpart_silent(const FetchState &fetch, Time now) const;
	// It is responsive and says it holds the value: a node by its record (Graph::holds), a requester its request
	// and the tokens it has received.
	bool holds(int32_t endpoint, const ValueName &name, Time now) const;
	// It holds the value, this round does not skip it (FetchState::is_still_skipped), and it may be asked for it as
	// far as slots go (has_slot_for).
	bool can_provide(int32_t endpoint, const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// The same for FetchState::known_holder, whatever its record says, until it restarts.
	bool can_known_holder_provide(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// For the log backfill: a node that holds the value and is not skipped is asked for as many values as it keeps
	// asks for (max_backfill_asks). The value waits until one of them is here: nodes that are not known to hold it
	// would only say so, and one more ask would find no place at the holder.
	bool is_holder_full(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// The counterpart of the fetch computes the value's request and will produce the value soon
	// (Graph::will_produce_soon), and this round has not passed over it. Waiting tells the counterpart nothing, so
	// one that does not compute the request yet does not count. Nor does one that holds the value, which its log
	// may have before the step that produced it is done: it is asked as a holder.
	bool will_counterpart_produce_soon(const MissingValue &missing_value, const FetchState &fetch, Time now) const;

	// ---- the value's candidates; for a log, the nodes that may store that log
	// How far past its own place this node starts for the value: for the log backfill and for ranges of weights
	// or tables the step or the range, so that consecutive ones are asked of different nodes; 0 for another value.
	uint32_t places_after(const MissingValue &missing_value) const;
	// Where this node starts among equal candidates that are in no order of their own, so that different askers
	// ask different nodes: its position among its stage's nodes, and places_after.
	uint32_t rotation_offset(const MissingValue &missing_value) const;
	// The home node of a stage that is `places` after where this node starts there: Placement::home_node_at for
	// this node's place and places_after. Going on from 0, it goes round the stage's home nodes.
	int32_t home_node_after_own_place(const MissingValue &missing_value, int32_t stage, uint32_t places) const;
	// The producer that this node asks first for the value (Placement::counterpart). no_node: there is none, or
	// none comes first, as for the log backfill.
	int32_t counterpart(const MissingValue &missing_value) const;
	// Which node is to give this node the value. Its counterpart, if the pairing gives it that one for itself
	// (Placement::is_paired_first). Any, for what no step produces (requests, table rows), what fills a log, and
	// what is asked only of the node that said it has it.
	Pairing pairing(const MissingValue &missing_value) const;
	// Whether the counterpart stands in for another: with failed nodes counted in, the counterpart would be another
	// node, and one of those left out failed less than a failure timeout ago. Later every asker has taken it as
	// failed and pairs alike, so the counterpart counts as the layout's own does.
	bool is_stand_in(const MissingValue &missing_value, int32_t counterpart, Time now) const;
	// The candidates that choose_holder looks at: at most max_candidates_looked_at from this node's starting point
	// on (Placement::start_key_for), in the candidates' own order, which is the same for every asker; of a snapshot
	// and the partial sums pulled with it, the nodes on the shard. The requester and the likely holder are added.
	// A candidate that is left out is still reached by next_candidate.
	std::vector<int32_t> candidates_from_own_offset(const MissingValue &missing_value) const;
	// How many nearby nodes (candidates_from_own_offset) say they store the object this node is pulling
	// (HostedShard::pull_progress; 0: it is pulling none).
	int count_nodes_to_pull_from(Time now) const;
	// A node that can provide the value, by its record (no_node: none was found).
	int32_t choose_holder(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// To verify, after choose_holder found none: no candidate at all can provide the value. Checked only for a
	// value that every node of a stage logs. For any other value choose_holder looks at the nearby candidates
	// alone, so a farther one may hold it.
	void verify_none_provides(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// Visits nodes of the producing stage until is_suitable(node) returns true: first max_candidates_looked_at
	// home nodes, going round from this node's own place, so that askers at different places stop at different
	// nodes; then the nodes whose logs do not have the value yet, the farthest log first. Returns false, without
	// a visit, if the value is not one that every node of a stage logs. Returns true otherwise, whether or not a
	// node was suitable.
	template <class Suitable> bool visit_producers(const MissingValue &missing_value, Suitable &&is_suitable) const
	{
		const ValueName &name = missing_value.name;
		if (!env_.graph.shared_log_stages(name))
			return false;
		const int32_t stage = env_.graph.producer_location(name).stage;
		for (uint32_t places = 0; places < static_cast<uint32_t>(max_candidates_looked_at); places++)
			if (is_suitable(home_node_after_own_place(missing_value, stage, places)))
				return true;
		log_progress_.find_closest_behind(stage, name.step, is_suitable);
		return true;
	}
	// The next candidate of the round, going on from FetchState::cursor. Before the round starts, the likely holder
	// is asked or, if that one cannot be asked, the requester for the request itself; the round passes over both.
	// It also passes over failed nodes, skipped ones, unresponsive ones to which no ask is due, and an unresponsive
	// counterpart (FetchState::is_counterpart_unresponsive). After max_skipped of them nobody is asked, and the
	// round goes on at the next attempt.
	//
	// If the next candidate has no slot and none is free, the round stops before it. Meanwhile those after it that
	// have a slot are asked, each once in a round (FetchState::set_is_asked_past_stop): one of them may hold the
	// value. Asked again and again they would renew their slots, and none would ever be free.
	NextCandidate next_candidate(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// The same while the value is already asked of a node (FetchState::asked_node), which it also passes over.
	NextCandidate next_extra_candidate(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// Every candidate, as a list. Only to verify and for tests.
	std::vector<int32_t> all_candidates(const MissingValue &missing_value) const;

private:
	int32_t own_stage() const;                     // no_stage: this node is on no shard
	Placement::AskerPlace place_in_stage() const;  // where this node is among its stage's nodes
	bool is_other_node(int32_t endpoint) const { return env_.layout.is_node(endpoint) && endpoint != env_.id; }
	void update_progress_of(PeerLogProgress &log_progress, int32_t node, Time now) const;
	bool holds(int32_t endpoint, const PeerRecord &peer, const ValueName &name, Time now) const;
	// The peer's lane record, if it is fresh and about this request (nullptr otherwise).
	const LaneRecord *find_lane_record(const PeerRecord &peer, const RequestId &request, Time now) const;
	// The value needs no slot, or the endpoint has one, or one is free; and for the log backfill, it is not asked
	// for more than max_backfill_asks values with this one.
	bool has_slot_for(int32_t endpoint, const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// How many values of the log backfill to ask one node for at once: as many as it has places for at that
	// priority. They keep its uplink busy, and one beyond them would get no place there.
	int max_backfill_asks(Priority priority) const;
	bool can_be_tried(int32_t endpoint, Time now) const;
	// What it says of the log of a stage it is not on (nullptr: nothing).
	const OtherStageLog *find_other_log(const PeerRecord &peer) const;
	bool is_to_ask_for_log(int32_t node, Time now) const;
	Candidates candidates_of(const MissingValue &missing_value) const;
	void hear_others_on_shard(Time now);
	void add_if_new(std::vector<int32_t> &nodes, int32_t endpoint) const;  // if an ask can be sent to it
	// first: nobody is asked for the value yet. extra: a node already is (next_extra_candidate).
	enum class Search { first, extra };
	bool may_be_next(int32_t endpoint, const FetchState &fetch, Search search, Time now) const;
	NextCandidate next_in_round(
		const MissingValue &missing_value, const FetchState &fetch, Search search, Time now) const;
	int32_t choose_unlogged_holder(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	int32_t choose_logged_holder(const MissingValue &missing_value, const Graph::SharedLogStages &stages,
		const FetchState &fetch, Time now) const;

	const Env &env_;
	const Verifier &verify_;
	const PeerRecords &peer_records_;
	const Placement &placement_;
	const Liveness &liveness_;
	const HostedShard &hosted_shard_;
	const ProviderSlots &slots_;

	RequestId request_id_;
	PeerLogProgress log_progress_;
	int32_t request_holder_ = no_node;
	bool has_read_all_ = false;  // every node heard so far was read once
	bool is_holding_up_ = false;
	// What the other nodes on this node's shard said of their KV caches since the stage's logs last grew. At most
	// max_candidates_looked_at are looked at: on a shard with more, not all have said it.
	struct OthersOnShard {
		int32_t shard = no_shard;
		int32_t log_step = no_step;                // the farthest step of the stage's logs
		Time since_stamp;                          // this node's last stamp when it first heard of that step
		int32_t farthest_kv_cache_step = no_step;  // of those that have said it
		std::vector<int32_t> silent;               // those that have not
		bool have_all_said = false;
	};
	OthersOnShard others_on_shard_;
	// Where nodes_to_ask_for_log is among the nodes.
	struct LogSearch {
		int32_t shard = no_shard;
		Time since_stamp;               // this node's last stamp when it came to the shard, or to the request
		bool is_among_storing = false;  // among those that store the shard, else those listed for the stage
		Placement::CandidateCursor cursor = {};
	};
	LogSearch log_search_;
};

}  // namespace protocol
