// The others' records of a request, as this node has them (PeerRecords): each node's latest record of it (PeerStatus),
// the step the last stage has done, as the records, the values that came and the client's polls tell it, and the least
// of the shards' fronts, as the client's polls tell it (the window: Keep). Evidence
// (docs/protocol.md): what the rules conclude of the others reads it. What came straight from the others, by which a
// node judges what is lost and who is catching up, is getting there's (PeerArrivals, peer_arrivals.h).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "layout/layout.h"
#include "protocol/node/membership/directory.h"
#include "protocol/value_roles.h"

struct ProtocolTest;

namespace protocol {

// What another node said of a request (its record). Kept while the directory has that record's version
// (the core's learn, node_records.cpp): another version means the node has since moved, restarted or loaded its shard, and holds no state
// of that time; so the node's shard in the directory is the one it said this on.
struct PeerStatus {
	uint64_t attempt = 0;
	int32_t done = NO_STATE;
	bool usable = false;
	bool has_input = false;		// it holds its next step's input (RequestStatus::has_input)
	uint64_t at = 0;		// when it was taken
	int32_t mine = NO_STATE;	// this node's own step done then (NO_STATE: its state not usable)
	bool catching = false;		// it said it is catching up (RequestStatus::catching)
	bool last_stage = false;	// it said this on a shard of the last stage (the directory's shard of it, which
					// is the one of the record's version as long as the record is kept)
	std::vector<int32_t> kept_stages = {};	// the stages it made values on that it keeps (RequestStatus::kept_stages)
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
	// the step the last stage has done in this attempt, as told (by the values that came, the client's polls)
	int32_t top_told() const { return top_; }
	// ... and by the records too: the farthest a node of the last stage said it has done in the attempt. It never goes
	// down in an attempt: a record forgotten since (another version of its node) does not undo the step
	int32_t top(uint64_t attempt) const;
	// the least of the shards' fronts in this attempt, as the client's polls tell it: every shard has done the steps up
	// to it (a shard without a node counts at the attempt's start). Never below the attempt's start, never lower in it
	int32_t least_front() const { return least_front_; }
	// Node x has value n by what this node knows of it: x makes such values on a shard of the stage that makes it,
	// and its record says it has done that step in this attempt (it keeps what it made: Keep)
	bool has(int x, const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r, const Layout &lay) const;
	// an attempt begins, from its start: the last stage is there; what the records said of earlier attempts goes
	void attempt_begins(uint64_t attempt);
	// the last stage has done step `step` in this attempt, as told
	void heard_top(int32_t step) { top_ = std::max(top_, step); }
	// every shard has done step `step` in this attempt, as a poll of it tells
	void heard_least_front(int32_t step) { least_front_ = std::max(least_front_, step); }
	// node x's record came, or the directory has another version of x's: it holds no state of the records before
	void record_in(int x, const PeerStatus &s);
	void forget(int x);
private:
	friend struct ::ProtocolTest;
	std::map<int, PeerStatus> peers;	// their records, at the versions the directory has
	// by attempt, the farthest step done that a record of a node of the last stage said (those with one): what top
	// reads; raised by record_in, never lowered
	std::map<uint64_t, int32_t> last_stage_done;
	int32_t top_ = -1;
	int32_t least_front_ = -1;
};

}	// namespace protocol
