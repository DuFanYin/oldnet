// The others' records of a request, as this node has them (PeerRecords): each node's latest record of it (PeerStatus),
// the step the last stage has done, as the records, the values that came and the coordinator's polls tell it, and the least
// of the shards' progress, as the coordinator's polls tell it (retention: Retain). Evidence
// (docs/protocol.md): what the rules conclude of the others reads it. What came straight from the others, by which a
// node judges what is missing and who is catching up, is delivery's (PeerArrivals, request_delivery.h).
// A request's things, as all of them are (request_delivery.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/layout.h"
#include "protocol/node/membership/directory.h"
#include "protocol/value_roles.h"

namespace protocol {

// What another node said of a request (its record). Kept while the directory has that record's version
// (the core's learn, node_records.cpp): another version means the node has since moved, restarted or loaded its shard, and holds no KV cache
// of that time; so the node's shard in the directory is the one it said this on.
struct PeerStatus {
	uint64_t attempt = 0;
	int32_t done = no_step;
	bool can_progress = false;
	bool has_input = false;		// it holds its next step's input (RequestStatus::has_input)
	uint64_t at = 0;		// when it was taken
	bool catching = false;		// it is catching up (RequestStatus::catching)
	bool last_stage = false;	// it said this on a shard of the last stage (the directory's shard of it, which
					// is the one of the record's version as long as the record is kept)
	std::vector<int32_t> retained_stages = {};	// the stages it made values on that it keeps (RequestStatus::retained_stages)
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
	// the step the last stage has done in this attempt, as told (by the values that came, the coordinator's polls) and by
	// the records: the farthest a node of the last stage said it has done in the attempt. It never goes down in an
	// attempt: a record forgotten since (another version of its node) does not undo the step
	int32_t last_stage_progress(uint64_t attempt) const;
	// Value n is made, as the records show: the last stage has done its step in attempt `attempt`, or the record of a
	// node of the stage that makes it, or of a later stage, says that node has (a token: the last stage makes it)
	bool done_by(const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r, const Layout &layout) const;
	// the low watermark of this attempt: the greatest lowest progress the coordinator's polls told in it (every shard has
	// done the steps up to it; a shard without a node counts at the attempt's start). Never below the attempt's start,
	// never lower in it
	int32_t low_watermark() const { return low_watermark_; }
	// Node x has value n by what this node knows of it: x makes such values on a shard of the stage that makes it,
	// and its record says it has done that step in this attempt (it keeps what it made: Retain)
	bool has(int x, const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r, const Layout &layout) const;
	// an attempt begins, from its start: the last stage is there; what the records said of earlier attempts goes
	void attempt_begins(uint64_t attempt);
	// the last stage has done step `step` in this attempt, as told
	void raise_last_stage_watermark(int32_t step) { last_stage_watermark = std::max(last_stage_watermark, step); }
	// every shard has done step `step` in this attempt, as a poll of it tells
	void raise_low_watermark(int32_t step) { low_watermark_ = std::max(low_watermark_, step); }
	// node x's record came, or the directory has another version of x's: it holds no KV cache of the records before
	void record_in(int x, const PeerStatus &s);
	void forget(int x);
	uint64_t changes() const { return changes_; }	// how often a record came or went
	uint64_t retained_changes() const { return retained_changes_; }	// ... said other stages kept (retained_stages)
	// ... said another attempt, or another whether its node can progress or is catching up
	uint64_t standing_changes() const { return standing_changes_; }
private:
	std::map<int, PeerStatus> peers;	// their records, at the versions the directory has
	uint64_t changes_ = 0, retained_changes_ = 0, standing_changes_ = 0;
	// done_by's question of the records, worked out once while the records, the directory and the attempt are as
	// they were: by stage g, the farthest step a record of this attempt says its node, on stage g or a later one,
	// has done (no_step: none)
	struct Farthest {
		uint64_t changes = 0, directory = 0, attempt = 0;
		bool valid = false;
		std::vector<int32_t> from;
	};
	mutable Farthest farthest;
	const std::vector<int32_t> &farthest_from(uint64_t attempt, const Directory &directory, const Layout &layout) const;
	// by attempt, the farthest step done that a record of a node of the last stage said (those with one): what top
	// reads; raised by record_in, never lowered
	std::map<uint64_t, int32_t> last_stage_done;
	int32_t last_stage_watermark = -1;
	int32_t low_watermark_ = -1;
};

}	// namespace protocol
