// Who holds a value and who will produce it, as far as this node knows: by the records of the other nodes and by the
// placement. A node that lacks a value chooses from this whom to ask (Fetcher::choose_target). The only state kept here
// is about the lane's request: how far each node's log is, and which node has the request itself.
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
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/serving/hosted_shard.h"

namespace protocol {

class Holders {
public:
	static constexpr int max_candidates_looked_at =
		32;                            // the most nodes looked at for one value (candidates_from_own_offset)
	static constexpr int max_skipped = 8;  // the most candidates passed over in one call (next_candidate)

	// What next_candidate found.
	struct NextCandidate {
		int32_t node = no_node;             // no_node: ask nobody now
		Placement::CandidateCursor cursor;  // how far the round came (see FetchState::cursor)
		bool round_done = false;            // no candidate was left in this round
		bool waits_for_slot = false;        // the next candidate has no slot, and none is free
	};

	// hosted_shard: this node's own.
	Holders(const Env &env, const Verifier &verify, const PeerRecords &peer_records, const Placement &placement,
		const HostedShard &hosted_shard);

	// ---- the lane's request
	// The lane computes this request from now on (nullptr: none). What was kept about the one before is dropped.
	void switch_request(const RequestId *request);
	// Reads the records of these nodes again. The first call after switch_request reads every node heard so far,
	// whatever it is given. Returns the nodes it read.
	std::vector<int32_t> update_nodes(const std::vector<int32_t> &changed_nodes, uint64_t now);
	// What is known of the node, if its lane record is about the lane's request (nullptr otherwise).
	const PeerRecord *find_record_of_request(int32_t node) const;
	const PeerLogProgress &log_progress() const { return log_progress_; }
	// The farthest log step in this node's own stage (no_step: no node reports one, or this node is on no shard).
	// This node backfills its own log up to there.
	int32_t max_stage_log_step() const { return log_progress_.max_step(own_stage()); }
	// The node last heard to say it has the request (no_node: none). The request itself is asked of that node.
	int32_t request_holder() const { return request_holder_; }

	// ---- one node and one value
	// What a node's record says counts only while the node is fresh. A node that is not may be tried all the same,
	// until it is unresponsive (PeerRecords has the three states).

	// The endpoint can be sent an ask: it is another node, or a requester that was heard from (its address comes
	// with its datagrams).
	bool has_address(int32_t endpoint) const
	{
		return endpoint != no_node && endpoint != env_.id &&
			(env_.layout.is_node(endpoint) || peer_records_.has_heard_from(endpoint));
	}
	// It was heard from, and it is not unresponsive.
	bool can_be_asked(int32_t endpoint, uint64_t now) const { return peer_records_.can_be_asked(endpoint, now); }
	// Nothing fresh is known of the node, or it is unresponsive, and it is time to ask it whether it is alive.
	bool should_probe(int32_t node, uint64_t now) const;
	// The ask is left with the counterpart, nothing fresh is known of it, and it has not been silent long enough to
	// count as unresponsive (PeerRecords::is_unresponsive).
	bool is_counterpart_silent(const FetchState &fetch, uint64_t now) const;
	// It is responsive and says it holds the value. A node says so by its record (Graph::holds). A requester holds
	// its request and the tokens it has received.
	bool holds(int32_t endpoint, const ValueName &name, uint64_t now) const;
	// It holds the value, this round does not skip it (FetchState::is_skipped), and it has a slot or the value
	// needs none.
	bool can_provide(int32_t endpoint, const MissingValue &missing_value, const FetchState &fetch,
		const ProviderSlots &slots, uint64_t now) const;
	// The same for FetchState::known_holder, whatever its record says: a piece of the value or an answer showed
	// that it holds the value. This counts only until it restarts.
	bool can_known_holder_provide(const MissingValue &missing_value, const FetchState &fetch,
		const ProviderSlots &slots, uint64_t now) const;

	// ---- the value's candidates; for the log backfill, the nodes that may store this stage's log
	// Where this node starts among equal candidates, so that different askers ask different nodes: its position
	// among its stage's nodes. For the log backfill and for ranges of weights or tables, the step or range is
	// added, so that consecutive ones are asked of different nodes.
	uint32_t rotation_offset(const MissingValue &missing_value) const;
	// Where this node starts among the nodes of a stage whose logs are equally far (PeerLogProgress::find_holder):
	// at the node that has the same position there as this node in its own stage.
	int32_t own_start_node(const MissingValue &missing_value, int stage) const;
	// This node's counterpart for the value: the producer that it asks first, and that few other askers have
	// (Placement::counterpart). It is one of the nodes that have not failed. no_node: there is none, or any node of
	// the stage will do. It only decides who is asked first. is_stand_in: it is the counterpart only because the
	// layout's own one has failed.
	int32_t counterpart(const MissingValue &missing_value) const;
	bool is_stand_in(const MissingValue &missing_value, int32_t counterpart) const
	{
		return placement_.counterpart(missing_value.name, hosted_shard_.current_shard(), env_.id, true) !=
			counterpart;
	}
	// At most max_candidates_looked_at candidates from this node's starting point on (Placement::start_key_for), in
	// the candidates' own order, with the requester and the likely holder added. Holders and producers are looked
	// for among these when PeerLogProgress does not cover the value. A node outside them is still reached by
	// next_candidate.
	std::vector<int32_t> candidates_from_own_offset(const MissingValue &missing_value) const;
	// How many nearby nodes are responsive and store the object this node is pulling (HostedShard::pull_progress):
	// it is pulled from that many at once. 0: this node is pulling nothing.
	int count_nodes_to_pull_from(uint64_t now) const;
	// A node that can provide the value, by its record (no_node: none).
	int32_t choose_holder(const MissingValue &missing_value, const FetchState &fetch, const ProviderSlots &slots,
		uint64_t now) const;
	// To verify, after choose_holder found none: no candidate at all can provide the value. This is checked only
	// for a value that every node of a stage logs. For any other value choose_holder looks at the nearby candidates
	// alone, so a farther one may hold it.
	void verify_none_provides(const MissingValue &missing_value, const FetchState &fetch,
		const ProviderSlots &slots, uint64_t now) const;
	// Visits the nodes of the producing stage whose logs do not have the value yet, the farthest log first, until
	// is_suitable(node) returns true. Returns false if PeerLogProgress does not cover the value.
	template <class Suitable> bool visit_lagging_producers(const ValueName &name, Suitable &&is_suitable) const
	{
		if (!env_.graph.shared_log_stages(name))
			return false;
		log_progress_.find_closest_behind(env_.graph.producer_location(name).stage, name.step, is_suitable);
		return true;
	}
	// The next candidate of the round, going on from FetchState::cursor. The first is the likely holder, or, if
	// that one cannot be asked, the requester (for the request itself). Then come the candidates from this node's
	// starting point on, without these two: the one of them that was not asked waits for a later round. Failed
	// nodes are passed over, and so are unresponsive ones until they are due to be asked again. A counterpart that
	// did not answer (FetchState::is_counterpart_unresponsive) is passed over for the whole round.
	//
	// If the next candidate has no slot and none is free, the round stops before it. If it went on, it would come
	// back to the nodes that hold the slots and renew them by asking again, so none would ever be free.
	NextCandidate next_candidate(const MissingValue &missing_value, const FetchState &fetch,
		const ProviderSlots &slots, uint64_t now) const;
	// The same while the ask is already with a node (FetchState::asked_node). It also passes over that node, and
	// over the nodes of this node's own shard, which likely_other_holders returns.
	NextCandidate next_extra_candidate(const MissingValue &missing_value, const FetchState &fetch,
		const ProviderSlots &slots, uint64_t now) const;
	// The candidates most likely to hold the value besides the node asked: the counterpart, then the nodes of this
	// node's own shard, which take the same inputs. Only those that can be asked now.
	std::vector<int32_t> likely_other_holders(
		const MissingValue &missing_value, const FetchState &fetch, uint64_t now) const;
	// Every candidate, as a list. Only for verifying and for tests.
	std::vector<int32_t> all_candidates(const MissingValue &missing_value) const;

private:
	int own_stage() const;               // no_stage: this node is on no shard
	uint32_t position_in_stage() const;  // this node's index among its stage's nodes
	bool is_other_node(int32_t endpoint) const { return env_.layout.is_node(endpoint) && endpoint != env_.id; }
	void update_progress_of(PeerLogProgress &log_progress, int32_t node, uint64_t now) const;
	bool holds(int32_t endpoint, const PeerRecord &peer, const ValueName &name, uint64_t now) const;
	// The peer's lane record, if it is fresh and about this request (nullptr otherwise).
	const LaneRecord *find_lane_record(const PeerRecord &peer, const RequestId &request, uint64_t now) const;
	// The value needs no slot, or the endpoint has one, or one is free.
	bool has_slot_for(
		int32_t endpoint, const MissingValue &missing_value, const ProviderSlots &slots, uint64_t now) const;
	bool can_be_tried(int32_t endpoint, uint64_t now) const;
	Candidates candidates_of(const MissingValue &missing_value) const;
	void add_if_new(std::vector<int32_t> &nodes, int32_t endpoint) const;  // unless it cannot be sent an ask
	// first: nobody is asked for the value yet. extra: a node already is (next_extra_candidate).
	enum class Search { first, extra };
	bool may_be_next(int32_t endpoint, const FetchState &fetch, Search search, uint64_t now) const;
	NextCandidate next_in_round(const MissingValue &missing_value, const FetchState &fetch,
		const ProviderSlots &slots, Search search, uint64_t now) const;
	int32_t choose_unlogged_holder(const MissingValue &missing_value, const FetchState &fetch,
		const ProviderSlots &slots, uint64_t now) const;
	int32_t choose_logged_holder(const MissingValue &missing_value, const Graph::SharedLogStages &stages,
		const FetchState &fetch, const ProviderSlots &slots, uint64_t now) const;

	const Env &env_;
	const Verifier &verify_;
	const PeerRecords &peer_records_;
	const Placement &placement_;
	const HostedShard &hosted_shard_;

	RequestId request_id_;
	PeerLogProgress log_progress_;
	int32_t request_holder_ = no_node;
	bool has_read_all_ = false;  // every node heard so far was read once
};

}  // namespace protocol
