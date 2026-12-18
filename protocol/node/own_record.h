// This node's record (Tell; own_record.cpp), written by this node alone: where it is (Membership: its shard, whether it is
// ready there, the version, the shards its storage holds), how many times it was told, and for each request its attempt,
// the last step done, whether its state is usable, the tokens it holds and the rest a request's part says
// (RequestStatus). Every definition of the model is a function of records; there is nothing else to agree on. Told to
// its neighbours every poll period, to the nodes that become ready or ask, and in answer to a client's poll (with the
// holders of the request's checkpoints, and what this node has of the nodes the poll asked of); a "no" to a pull says it
// too (the rules). What this node has of the others' records is its directory (directory.h).
//
// Node-level, above a request's things (it reads every request) and below the rules, which say "no" with it.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/node/contacts.h"
#include "protocol/node/directory.h"
#include "protocol/node/membership.h"
#include "protocol/node/node_clock.h"
#include "protocol/node/node_request.h"
#include "protocol/node/stored_checkpoints.h"
#include "protocol/node/transport.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

namespace protocol {

class OwnRecord {
public:
	OwnRecord(const Layout &lay, const Settings &set, int id, const NodeClock &clock, const Membership &membership,
		  const Directory &directory, const Contacts &contacts, const StoredCheckpoints &checkpoints, Transport &transport,
		  const std::map<uint32_t, NodeRequest> &requests)
		: lay(lay), set(set), id(id), clock(clock), membership(membership), directory(directory), contacts(contacts),
		  checkpoints(checkpoints), transport(transport), requests(requests)
	{
	}

	uint32_t counter() const { return counter_; }	// of the records it told

	// Its record. with_stores (a client's poll answered): the shards its storage holds, and its checkpoints of the
	// poll's request (Tell the holders); about: the nodes the poll asked of, what this node has of each
	// (NeighbourReport; at most ABOUT_MOST). Told now: one more of its records (next_record).
	NodeRecord record(bool with_stores, uint32_t req_id = 0, const std::vector<int> &about = {}) const;
	NodeRecord next_record(bool with_stores, uint32_t req_id = 0) { counter_++; return record(with_stores, req_id); }
	// It can go on (RequestStatus::usable; the integrated model's NodeCanGoOn): its state's next step is not at a dead
	// end; or, with no state, loading its shard, what the first step from the attempt's start needs is not
	// (NodeRequest::first_step_missing), and ready, the start's checkpoint it pulls is not (every holder there has
	// said it has not: Get)
	bool said_usable(const NodeRequest &c) const;
	// The stages it made values of c on that it keeps (RequestStatus::kept_stages), but the head's (its input, its
	// partial sums and sums: a dead end does not wait for them). What it took of another node's making, that node keeps
	std::vector<int32_t> kept_stages(const NodeRequest &c) const;

	// Tell: whom it tells its record every poll period, and on news of itself: its shard's neighbours (Directory::
	// neighbours); and, of the values it keeps of a stage its shard is not of (made on a shard it left), the nodes of
	// that stage and of the next, which may pull them: they hear of it, and ask it
	std::vector<int> neighbours() const;
	// Tell: its record, to whom (why: REC_*); a client's poll answered, the way it came; every poll period (tells_now:
	// the period is over, and it tells it now)
	void tell(uint16_t why, const std::vector<int> &whom, uint32_t echo = 0, uint32_t req_id = 0,
		  const std::vector<int> &about = {});
	void answer_poll(const ReturnPath &from, uint32_t echo, uint32_t req_id, const std::vector<int> &about);
	bool tells_now();

	// Its own record as another node has it (version v, on shard s, ready rd, counter: its counter in answer to an
	// older record, else -1: counter_here): of an earlier life of this node when newer than its own, or of its version
	// but not the same (another shard or readiness, or told more times than this life has told it). Learnt:
	// Membership::learnt_self.
	bool earlier_life(uint64_t v, int32_t s, bool rd, int64_t counter) const;

private:
	Msg told_record(uint16_t why, uint32_t echo, uint32_t req_id, const std::vector<int> &about);

	const Layout &lay;
	const Settings &set;
	const int id;
	const NodeClock &clock;
	const Membership &membership;		// where it is
	const Directory &directory;		// what it has of the nodes a poll asks of
	const Contacts &contacts;		// ... and when it heard from them
	const StoredCheckpoints &checkpoints;	// told in its record
	Transport &transport;			// its record, told
	const std::map<uint32_t, NodeRequest> &requests;	// each said in its record
	uint32_t counter_ = 0;
	uint64_t last_said = 0;		// when it last told its record every poll period
};

}	// namespace protocol
