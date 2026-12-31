// What a node learns from the others while it is behind with its lane's request: whether the request waits for it to
// catch up, and which nodes off its stage have the stage's log. It keeps what they have said since it began to ask, and
// says whom to ask now. It asks for no value: a node says how far it is in its record, with any datagram.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/exchange/holders.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/serving/hosted_shard.h"

namespace protocol {

class CatchUp {
public:
	// hosted_shard, holders: this node's own.
	CatchUp(const Env &env, const PeerRecords &peer_records, const Placement &placement,
		const HostedShard &hosted_shard, const Holders &holders);

	// The lane computes this request (nullptr: none). What was kept about the one before is dropped.
	void switch_request(const RequestId *request);
	// Looks at what the others have said, and returns the nodes to ask now: those that have not said how far they
	// are, then those that may have the log of this node's stage. Called at every reconcile while there is a run,
	// after Holders::update_nodes, whose index of the logs this reads. kv_cache_step, own_log_step: this node's
	// (LaneRecord). last_token_step: RequestHeaders::last_token_step.
	std::vector<int32_t> update(int32_t kv_cache_step, int32_t own_log_step, int32_t last_token_step, Time now);
	// Whether the request waits for this node to catch up: its stage's logs are past the step after its KV cache,
	// and every other node on its shard has said, since those logs last grew, that it is no farther. What a node
	// said before that tells nothing: the logs have a step only once some node on each shard of the stage computed
	// the step before it, so then one of them was farther. If the request does wait, the logs grow no more, and
	// each needs to say it once.
	bool is_holding_up() const { return is_holding_up_; }
	// Whether every other node on its shard has said so of this KV cache step.
	bool is_none_past(int32_t kv_cache_step) const
	{
		return others_on_shard_.have_all_said && others_on_shard_.farthest_kv_cache_step <= kv_cache_step;
	}

private:
	void update_is_holding_up(int32_t kv_cache_step, int32_t last_token_step, Time now);
	void hear_others_on_shard(Time now);
	// The nodes that have not said how far they are, and are to be asked now. Empty while this node is not behind.
	std::vector<int32_t> nodes_to_ask_how_far(Time now) const;
	// The nodes to ask now whether they have the log of this node's stage though they are not on it: they left it,
	// or keep its log with the snapshots of this node's shard. They say so to a node of that stage alone
	// (NamedLaneRecord::receiver_stage_log), so they must first hear from this one. They are asked while this
	// node's log lacks the step before the last token's and fewer nodes than there are provider slots say that they
	// have it (Holders::has_enough_log_holders): in turn, from this node's own place on, those that the roster
	// lists for the stage, then, if the last snapshot is past this node's log, those that store the shard. One is
	// asked again if it did not answer, or if it had a part and what it said is no longer fresh. At most
	// Holders::max_candidates_looked_at are looked at in one call.
	std::vector<int32_t> nodes_to_ask_for_log(int32_t own_log_step, int32_t last_token_step, Time now);
	bool is_to_ask_for_log(int32_t node, Time now) const;

	const Env &env_;
	const PeerRecords &peer_records_;
	const Placement &placement_;
	const HostedShard &hosted_shard_;
	const Holders &holders_;

	RequestId request_id_;
	bool is_holding_up_ = false;
	// What the other nodes on this node's shard said of their KV caches since the stage's logs last grew. At most
	// Holders::max_candidates_looked_at are looked at: on a shard with more, not all have said it.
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
