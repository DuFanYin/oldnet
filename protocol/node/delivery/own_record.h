// This node's record (Tell; own_record.cpp), written by this node alone: where it is (Assignment: its shard, whether it is
// ready there, the version, the shards its storage holds), how many times it was told, and for each request its attempt,
// the last step done, whether its KV cache can progress, the tokens it holds and the rest a request's part says
// (RequestStatus). Every definition of the model is a function of records; there is nothing else to agree on. Told to
// its neighbours every poll period, to the nodes that become ready or ask, and in answer to a coordinator's poll (with the
// locations of the request's checkpoints, and what this node has of the nodes the poll asked of): the telling is the
// records exchanged (RecordExchange, record_exchange.h); a "no" to a pull says it too (the rules). What this node has
// of the others' records is its directory (directory.h).
//
// Node-level, above a request's things (it reads every request) and below the rules, which say "no" with it. It sends
// nothing.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/node/membership/contacts.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/assignment/assignment.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

namespace protocol {

class OwnRecord {
public:
	OwnRecord(const Layout &layout, const Settings &set, int id, const NodeClock &clock, NodeLog &log, const Assignment &assignment,
		  const Directory &directory, const Contacts &contacts, const StoredCheckpoints &checkpoints,
		  const std::map<uint32_t, NodeRequest> &requests)
		: layout(layout), set(set), id(id), clock(clock), log(log), assignment(assignment), directory(directory), contacts(contacts),
		  checkpoints(checkpoints), requests(requests)
	{
	}

	uint32_t counter() const { return counter_; }	// of the records it told

	// Its record. with_stores (a coordinator's poll answered): the shards its storage holds, and its checkpoints of the
	// poll's request (Locations); about: the nodes the poll asked of, what this node has of each
	// (NeighbourReport; at most about_most). Told now: one more of its records (next_record), in which a request's
	// RequestStatus::can_progress not as last told is traced (CanProgress).
	NodeRecord record(bool with_stores, uint32_t request_id = 0, const std::vector<int> &about = {}) const;
	NodeRecord next_record(bool with_stores, uint32_t request_id = 0, const std::vector<int> &about = {});
	// It can progress (RequestStatus::can_progress; the integrated model's NodeCanProgress): its KV cache's next step is not at a dead
	// end; or, with no KV cache, loading its shard, what the first step from the attempt's start needs is not
	// (first_step_missing), and ready, the start's checkpoint it pulls is not (every location there has
	// said it has not: The attempt's start)
	bool node_can_progress(const NodeRequest &c) const;
	// The stages it made values of c on that it keeps (RequestStatus::retained_stages), but the head's (its input, its
	// partial sums and sums: a lost value does not wait for them). What it took of another node's making, that node keeps
	std::vector<int32_t> retained_stages(const NodeRequest &c) const;

	// Tell: whom it tells its record every poll period, and on news of itself: its shard's neighbours (Directory::
	// neighbours); and, of the values it keeps of a stage its shard is not of (made on a shard it left), the nodes of
	// that stage and of the next, which may pull them: they hear of it, and ask it
	std::vector<int> neighbours() const;
	// Tell, every poll period: the period is over, and it tells its record now
	bool tells_now();

	// Its own record as another node has it (version v, on shard s, ready rd, counter: its counter in answer to an
	// older record, else -1: counter_here): of an earlier life of this node when newer than its own, or of its version
	// but not the same (another shard or readiness, or told more times than this life has told it). Learnt:
	// Assignment::learnt_self.
	bool earlier_life(uint64_t v, int32_t s, bool rd, int64_t counter) const;

private:
	const Layout &layout;
	const Settings &set;
	const int id;
	const NodeClock &clock;
	NodeLog &log;
	const Assignment &assignment;		// where it is
	const Directory &directory;		// what it has of the nodes a poll asks of
	const Contacts &contacts;		// ... and when it heard from them
	const StoredCheckpoints &checkpoints;	// told in its record
	const std::map<uint32_t, NodeRequest> &requests;	// each said in its record
	uint32_t counter_ = 0;
	uint64_t last_said = 0;		// when it last told its record every poll period
	std::map<uint32_t, bool> told_can_progress_;	// for the trace: each request's can_progress as last told
};

}	// namespace protocol
