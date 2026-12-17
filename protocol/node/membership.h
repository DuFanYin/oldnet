// Where a node is (Stay on one shard, the client's role, Tell; membership.cpp): its record, written by this node alone:
// the shard it is on (none while its device holds a request's client), whether it is ready there, a version that
// grows with every change of either (and with a restart), how many times it was told, and for each request its
// attempt, the last step done, whether its state is usable and the tokens it holds. Every
// definition of the model is a function of records; there is nothing else to agree on. Its record is told to its
// neighbours every poll period and to whoever asks; what this node has of the others' records is its directory
// (directory.h).
//
// Node-level, above a request's things (its record reads each request) and below the rules: it holds its shard's
// load (the compute side's load epoch) and the shards its storage holds, loads a shard and keeps its incarnation in
// the storage, and tells its own record. The records, assignments and polls that come are the core's
// (node_records.cpp), which hands it what is its own: an assignment's guard (refuses) and its own move (move_to), a
// load done, an earlier life of it learnt.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/node/directory.h"
#include "protocol/node/node_clock.h"
#include "protocol/node/node_facts.h"
#include "protocol/node/node_log.h"
#include "protocol/node/node_request.h"
#include "protocol/node/stored_checkpoints.h"
#include "protocol/node/transport.h"
#include "protocol/node/value_roles.h"
#include "protocol/settings.h"

namespace protocol {

class Membership {
public:
	Membership(const Layout &lay, const Settings &set, int id, const NodeClock &clock, NodeLog &log, NodeCounts &counts,
		   const Directory &directory, const Contacts &contacts, Transport &transport,
		   const StoredCheckpoints &checkpoints, ComputeSide &cmp, NodeStorage &store,
		   const std::map<uint32_t, NodeRequest> &requests)
		: lay(lay), set(set), id(id), clock(clock), log(log), counts(counts), directory(directory),
		  contacts(contacts), transport(transport), checkpoints(checkpoints), cmp(cmp), store(store), requests(requests)
	{
	}

	// where it is: its shard (none while its device holds a client), whether ready on it, the compute side's load of
	// it (a load starts a new epoch). The shard by reference: Transport says it in what it sends, StoredCheckpoints
	// whose checkpoints it keeps. The shard whose weights the compute side holds or loads: its shard but while its device
	// holds a client, when it keeps them, to be back on it ready at once
	const int &shard() const { return shard_; }
	bool ready() const { return ready_; }
	int weights() const { return weights_; }
	uint32_t load_epoch() const { return load_epoch_; }
	uint32_t incarnation() const { return incarnation_; }	// a restart: + 1
	uint64_t version() const { return record_version; }	// of its record: incarnation << 32 | changes of shard or readiness
	uint32_t counter() const { return counter_; }		// of the records it told
	bool stores(int q) const { return shards_stored.count(q) != 0; }	// its storage holds shard q
	// what a value's name says, seen from its shard (value_roles.h)
	ValueRoles roles() const { return ValueRoles(lay, shard_); }
	// this node as a request's things read it: its number, shard and readiness, and the rest (node_facts.h)
	const NodeFacts &facts() const { return facts_; }
	bool usable(const NodeRequest &c) const { return c.usable(facts_); }

	// Its record. with_stores (a client's poll answered): the shards its storage holds, and its checkpoints of the
	// poll's request (Tell the holders); about: the nodes the poll asked of, what this node has of each
	// (NeighbourReport; at most 64). Told now: one more of its records (next_record).
	NodeRecord record(bool with_stores, uint32_t req_id = 0, const std::vector<int> &about = {}) const;
	NodeRecord next_record(bool with_stores, uint32_t req_id = 0) { counter_++; return record(with_stores, req_id); }
	// Get: a node that pulls a checkpoint to start from says its state is usable until it has it or finds every one it
	// could take at a dead end (else the client would recompute again at once), unless its state cannot go on (the
	// client counts what it was told of: Recompute); so does one that has its own checkpoint to start from, while its
	// storage reads it, as it will once started from it
	bool said_usable(const NodeRequest &c) const;
	// Get: where this node takes the request's state from now (NodeRequest::best_source), of the checkpoints its
	// storage holds; whether it pulls one to take (fetching: its record says it is getting one)
	StateRecovery::Source best_source(const NodeRequest &c) const;
	bool fetching(const NodeRequest &c) const;

	// Tell: its record, to whom (why: REC_*); a client's poll answered, the way it came; every poll period (tells_now:
	// the period is over, and it tells it now)
	void tell(uint16_t why, const std::vector<int> &whom, uint32_t echo = 0, uint32_t req_id = 0,
		  const std::vector<int> &about = {});
	void answer_poll(const ReturnPath &from, uint32_t echo, uint32_t req_id, const std::vector<int> &about);
	bool tells_now();

	// Its own record as another node has it (version v, on shard s, ready rd, told: its counter + 1 in answer to an
	// older record, else 0): of an earlier life of this node when newer than its own, or of its version but not the
	// same (another shard or readiness, or told more times than this life has told it). Learnt: it takes the
	// incarnation after that one.
	bool earlier_life(uint64_t v, int32_t s, bool rd, uint64_t told) const;
	void learnt_self(uint64_t seen);

	// Stay on one shard: with its memory empty, on its home shard, not ready, loading it; its home shard, which could
	// not be loaded, loaded again once its time has come; a load that failed (true: it goes back to its home shard);
	// a load done; a shard its storage now holds
	void start_home(uint32_t incarnation, const std::set<int> &stored);
	void load_home_again();
	bool load_failed();
	void loaded();
	void stored(int q) { shards_stored.insert(q); }

	// Assign, the node's side: whether an assignment is refused (Settings::assign_guard); its own move to shard q,
	// loaded from node `from` (-1: its storage or the model's)
	bool refuses(const Assignment &asked, const std::vector<StayingNode> &keep) const;
	void move_to(int q, int from);

	// The client's role (protocol/succession.h): the requests whose client this node's device holds, while it is on no
	// shard. Whether it can be spared from its shard; it takes request r's client role over (it leaves its shard, its
	// weights kept); it holds it no more (true: it held it; with none left it is back on the shard of its weights, ready if
	// they are loaded)
	bool holds_client(uint32_t r) const { return clients_held.count(r) != 0; }
	bool holds_clients() const { return !clients_held.empty(); }
	bool spare() const;
	void client_role_begins(uint32_t r);
	bool client_role_ends(uint32_t r);

private:
	Msg told_record(uint16_t why, uint32_t echo, uint32_t req_id, const std::vector<int> &about);
	void placed();

	const Layout &lay;
	const Settings &set;
	const int id;
	const NodeClock &clock;
	NodeLog &log;
	NodeCounts &counts;
	const Directory &directory;
	const Contacts &contacts;
	Transport &transport;		// its record, told
	const StoredCheckpoints &checkpoints;	// told in its record
	ComputeSide &cmp;		// a shard loaded
	NodeStorage &store;		// its incarnation kept
	const std::map<uint32_t, NodeRequest> &requests;	// each said in its record
	int shard_ = -1;		// what its record says: placed()
	bool ready_ = false;
	int weights_ = -1;		// the shard the compute side holds or loads
	bool loaded_ = false;		// ... and has loaded
	uint32_t load_epoch_ = 0;
	uint32_t incarnation_ = 1;
	uint64_t record_version = 0;
	uint32_t counter_ = 0;
	std::set<int> shards_stored;
	std::set<uint32_t> clients_held;	// the requests whose client its device holds
	std::optional<uint64_t> load_again;	// when its home shard, which could not be loaded, is loaded again
	uint64_t last_said = 0;		// when it last told its record every poll period
	const NodeFacts facts_{ lay, set, id, shard_, ready_, clock, directory, contacts };
};

}	// namespace protocol
