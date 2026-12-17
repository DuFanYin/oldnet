// The others' records of a request, as this node has them (PeerRecords): each node's latest record of it (PeerStatus),
// the step the last stage has done, as the records, the values that came and the client's polls tell it, and what the
// client's polls tell on of the records (the stages' fronts, the shards that must start over, the tokens collected). Evidence
// (docs/protocol.md): what the rules conclude of the others reads it. What came straight from the others, by which a
// node judges what is lost and who is catching up, is getting there's (PeerArrivals, peer_arrivals.h).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/layout.h"
#include "protocol/node/directory.h"
#include "protocol/node/value_roles.h"

struct ProtocolTest;

namespace protocol {

// What another node said of a request (its record). Kept while the directory has that record's version
// (the core's learn, node_records.cpp): another version means the node has since moved, restarted or loaded its shard, and holds no state
// of that time; so the node's shard in the directory is the one it said this on.
struct PeerStatus {
	int32_t done = NO_STATE;	// the step of the state it holds (NO_STATE: none)
	int32_t start_state = NO_STATE;	// the start state of the earliest step its shard must make (RequestStatus)
	bool must_start_over = false;	// its shard must start over (RequestStatus)
	uint64_t at = 0;		// when it was taken
	int32_t mine = NO_STATE;	// this node's own state's step then (NO_STATE: none)
	bool catching = false;		// it said it is catching up (RequestStatus::catching)
	bool last_stage = false;	// it said this on a shard of the last stage (the directory's shard of it, which
					// is the one of the record's version as long as the record is kept)
};

class PeerRecords {
public:
	// the records, by node, of any attempt
	const std::map<int, PeerStatus> &all() const { return peers; }
	const PeerStatus *of(int x) const
	{
		auto p = peers.find(x);
		return p != peers.end() ? &p->second : nullptr;
	}
	// the step the last stage has done, as told (by the values that came, the client's polls)
	int32_t top_told() const { return top_; }
	// ... and by the records too: the farthest a node of the last stage said it has done. It never goes down: a record
	// forgotten since (another version of its node) does not undo the step
	int32_t top() const { return std::max(top_, last_stage_done); }
	// Node x has value n by what this node knows of it: x makes such values on a shard of the stage that makes it,
	// and its record says it has done that step (it keeps what it made: Keep)
	bool has(int x, const ValueName &n, const Directory &directory, const ValueRoles &r, const Layout &lay) const;
	// What the client's polls tell on (none: no poll was heard since this node came to its shard): of each stage, the
	// least step its shards use the values after and its farthest front; the shards that must start over; the steps
	// whose tokens the client has are those before collected()
	const std::vector<StageFronts> &stages() const { return stages_; }
	const std::vector<int32_t> &shards_must_start_over() const { return shards_must_start_over_; }
	int32_t collected() const { return collected_; }
	bool poll_heard() const { return poll_heard_; }

	// an attempt begins, from its start: the last stage is there; what the records said goes
	void attempt_begins(uint64_t attempt);
	// the last stage has done step `step`, as told
	void heard_top(int32_t step) { top_ = std::max(top_, step); }
	// node x's record came, or the directory has another version of x's: it holds no state of the records before
	void record_in(int x, const PeerStatus &s);
	void forget(int x);
	// a client's poll was heard, which told these on; this node leaves its shard: what the polls told is of the shard
	// it was on
	void poll_heard(std::vector<StageFronts> &&stages, std::vector<int32_t> &&shards_must_start_over, int32_t collected);
	void shard_left();
private:
	friend struct ::ProtocolTest;
	std::map<int, PeerStatus> peers;	// their records, at the versions the directory has
	// the farthest step done that a record of a node of the last stage said: what top reads; raised by record_in,
	// never lowered
	int32_t last_stage_done = -1;
	int32_t top_ = -1;
	std::vector<StageFronts> stages_;
	std::vector<int32_t> shards_must_start_over_;
	int32_t collected_ = 0;
	bool poll_heard_ = false;
};

}	// namespace protocol
