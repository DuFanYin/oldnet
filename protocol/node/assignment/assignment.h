// Where a node is (Stay on one shard, the coordinator's role; assignment.cpp): the shard it is on (none while its device
// holds a request's coordinator), whether it is ready there, and a version that grows with every change of either (and with
// a restart); the weights the compute side holds or loads and how far that load is; the requests whose coordinator its
// device holds; the shards its storage holds (StoredShards). Its record says all this (OwnRecord, own_record.h), with what
// it has of each request.
//
// Node-level, below a request's things (it reads none) and the node's record: it holds its shard's load (the compute
// side's load epoch), loads a shard its storage holds (one it does not is pulled into it first: ShardPulling) and keeps
// its incarnation in the storage. The records, assignments and polls that
// come are the core's (node_records.cpp), which hands it what is its own: an assignment's guard (refuses, with this
// node's KV caches that can progress) and its own move (move_to), whether it can be spared (spare), a load done, an earlier life of it
// learnt; and tells its record after.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/layout.h"
#include "protocol/io.h"
#include "protocol/leave_guard.h"
#include "protocol/node/assignment/stored_shards.h"
#include "protocol/msg.h"
#include "protocol/node/membership/contacts.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/base/node_log.h"
#include "protocol/settings.h"
#include "protocol/value_roles.h"

namespace protocol {

class Assignment {
public:
	Assignment(const Layout &layout, const Settings &set, int id, const NodeClock &clock, NodeLog &log, NodeCounts &counts,
		   const Directory &directory, const Contacts &contacts, ComputeSide &cmp, NodeStorage &store, const StoredShards &shards)
		: layout(layout), set(set), id(id), clock(clock), log(log), counts(counts), directory(directory), contacts(contacts),
		  cmp(cmp), store(store), shards(shards)
	{
	}

	// where it is: its shard (none while its device holds a coordinator), whether ready on it, the compute side's load of
	// it (a load starts a new epoch). The shard by reference: Transport says it in what it sends, StoredCheckpoints
	// whose checkpoints it keeps. The shard whose weights the compute side holds or loads: its shard but while its device
	// holds a coordinator, when it keeps them, to be back on it ready at once
	const int &shard() const { return shard_; }
	bool ready() const { return ready_; }
	int weights() const { return weights_; }
	// The phase of its weights (Stay on one shard): being loaded; loaded; or, its home shard having failed to load,
	// waiting to load it again (at retry_at). It changes only in weights_to; with the coordinators held it decides what the
	// record says of where the node is (placed)
	enum class Weights : uint8_t { loading, loaded, retry };
	Weights weights_phase() const { return phase; }
	uint32_t load_epoch() const { return load_epoch_; }
	uint64_t version() const { return record_version; }	// of its record: incarnation << 32 | changes of shard or readiness
	bool stores(int q) const { return shards.has(q); }	// its storage holds shard q
	const std::set<int> &stores() const { return shards.shards(); }
	// what a value's name says, seen from its shard (value_roles.h)
	ValueRoles roles() const { return ValueRoles(layout, shard_); }
	// this node as a request's things read it: its number, shard and readiness, and the rest (node_context.h)
	const NodeContext &context() const { return context_; }

	// A record of an earlier life of this node, of version `seen`, is newer than its own (OwnRecord::earlier_life): it
	// takes the incarnation after that one
	void learnt_self(uint64_t seen);

	// Stay on one shard: with its memory empty, on its home shard, not ready, loading it; its home shard, which could
	// not be loaded, loaded again once its time has come; a load that failed, or a pull of its shard that could not be
	// done (true: it goes back to its home shard); its shard, pulled into its storage, loaded now; a load done
	void start_home(uint32_t incarnation);
	void load_home_again();
	bool load_failed();
	void load_pulled();
	void loaded();

	// Assign, the node's side: whether an assignment is refused, mine: this node's KV caches that can progress,
	// one by request; its own move to shard q, loaded now if its storage holds it (false), else once pulled into it
	// (true: the caller pulls it, then load_pulled)
	bool refuses(const AssignMsg &asked, const std::vector<NodeProgress> &mine) const;
	bool move_to(int q);

	// The coordinator's role (protocol/succession.h): the requests whose coordinator this node's device holds, while it is on no
	// shard. Whether it can be spared from its shard (can_progress: the KV caches that can progress of each request this node knows, its own
	// and its peers' in the request's attempt); it takes request r's coordinator role over (it leaves its shard, its weights
	// kept); it holds it no more (true: it held it; with none left it is back on the shard of its weights, ready if they
	// are loaded)
	bool holds_coordinator(uint32_t r) const { return coordinators_held.count(r) != 0; }
	bool holds_coordinators() const { return !coordinators_held.empty(); }
	const std::set<uint32_t> &coordinators() const { return coordinators_held; }
	bool spare(const std::vector<NodeProgress> &can_progress) const;
	void coordinator_role_begins(uint32_t r);
	bool coordinator_role_ends(uint32_t r);

private:
	void weights_to(Weights w);
	void update_shard(const char *why);

	const Layout &layout;
	const Settings &set;
	const int id;
	const NodeClock &clock;
	NodeLog &log;
	NodeCounts &counts;
	const Directory &directory;
	const Contacts &contacts;
	ComputeSide &cmp;		// a shard loaded
	NodeStorage &store;		// its incarnation kept
	const StoredShards &shards;	// the shards its storage holds
	int shard_ = -1;		// what its record says: placed()
	bool ready_ = false;
	int weights_ = -1;		// the shard the compute side holds or loads
	Weights phase = Weights::loading;	// ... and how far its load is
	uint64_t retry_at = 0;		// RETRY: when
	uint32_t load_epoch_ = 0;
	uint32_t incarnation = 1;
	uint64_t record_version = 0;
	std::set<uint32_t> coordinators_held;	// the requests whose coordinator its device holds
	const NodeContext context_{ layout, set, id, shard_, ready_, clock, directory, contacts };
};

}	// namespace protocol
