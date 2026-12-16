// How far the other nodes are in a request, as this node has heard (PeerProgress): their records (PeerStatus), the
// step the last stage has done as told, what came from them straight (how far each has made: made_by; of this stage,
// the all-reduces told), and who asked this node for a state. What is concluded of them alone is here: the last
// stage's step, whether a node has made or has a value. Who pushes what a shard makes reads this node's own state of
// the request too, and is the request's (NodeRequest::pushes_by_record and the rest).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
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
	uint64_t attempt = 0;
	int32_t done = NO_STATE;
	bool usable = false;
	bool has_input = false;		// it holds its next step's input (RequestStatus::has_input)
	bool getting = false;		// it pulls a checkpoint to take (RequestStatus::getting)
	uint64_t at = 0;		// when it was taken
	int32_t mine = NO_STATE;	// this node's own step done then (NO_STATE: its state not usable)
	bool catching = false;		// it said it is catching up (RequestStatus::catching)
	bool last_stage = false;	// it said this on a shard of the last stage (the directory's shard of it, which
					// is the one of the record's version as long as the record is kept)
	int32_t top = -1;		// the last stage's step in its attempt as it knew it (RequestStatus::top)
};

class PeerProgress {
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
	// the latest step a partial sum or a sum of this stage's told of, and how many of its all-reduces have their sum at
	// the node that sent it
	int32_t told_step() const { return told_step_; }
	int told_allreduces() const { return told_allreduces_; }
	// by node: what came from it straight that it made showed it has made every value before this point of the making
	// order (ValueRoles::order) in this attempt
	const std::map<int, int64_t> &made() const { return made_by_; }
	// node x makes value n and has made it: something it made after n came from it (made_by)
	bool passed(int x, const ValueName &n, const Directory &directory, const ValueRoles &r) const;
	// Node x has value n by what this node knows of it: x makes such values on a shard of the stage that makes it,
	// and its record says it has done that step in this attempt (it keeps what it made: Keep)
	bool has(int x, const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r, const Layout &lay) const;
	// when node x asked this node for a state, as long as no record of it taken since has come (none: it has not)
	std::optional<uint64_t> state_asked_at(int x) const
	{
		auto s = state_asked.find(x);
		return s == state_asked.end() ? std::nullopt : std::optional<uint64_t>(s->second);
	}

	// an attempt begins, from its start: the last stage is there; what the records said of earlier attempts goes
	void attempt_begins(uint64_t attempt);
	// the last stage has done step `step` in this attempt, as told
	void heard_top(int32_t step) { top_ = std::max(top_, step); }
	// node x's record came, or the directory has another version of x's: it holds no state of the records before
	void record_in(int x, const PeerStatus &s);
	void forget(int x);
	// a value of this stage's all-reduces of step `step` came from a node that has `done` of that step's all-reduces
	// with their sum
	void allreduces_told(int32_t step, int done);
	// what came straight from node x shows it has made every value before point o of the making order: the point
	// it had shown before (-1: none), if o is beyond it; else nothing
	std::optional<int64_t> made_by(int x, int64_t o);
	// node x asked this node for a state, now: it is catching up (NodeRequest::catching_up) until a record of it taken
	// later says otherwise
	void state_asked_by(int x, uint64_t now) { state_asked[x] = now; }
	// the state goes: what it heard of how far the others are in this state's steps
	void state_dropped();

private:
	friend struct ::ProtocolTest;
	std::map<int, PeerStatus> peers;	// their records, at the versions the directory has
	// by attempt, the farthest step done that a record of a node of the last stage said (those with one): what top
	// reads; raised by record_in, never lowered
	std::map<uint64_t, int32_t> last_stage_done;
	int32_t top_ = -1;
	int32_t told_step_ = -1;
	int told_allreduces_ = 0;
	std::map<int, uint64_t> state_asked;
	std::map<int, int64_t> made_by_;
};

}	// namespace protocol
