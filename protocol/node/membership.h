// Where a node is (Stay on one shard, the client's role; membership.cpp): the shard it is on (none while its device
// holds a request's client), whether it is ready there, and a version that grows with every change of either (and with
// a restart); the weights the compute side holds or loads and how far that load is; the requests whose client its
// device holds; the shards its storage holds. Its record says all this (OwnRecord, own_record.h), with what it has of
// each request.
//
// Node-level, below a request's things (it reads none) and the node's record: it holds its shard's load (the compute
// side's load epoch), loads a shard and keeps its incarnation in the storage. The records, assignments and polls that
// come are the core's (node_records.cpp), which hands it what is its own: an assignment's guard (refuses, with this
// node's usable states) and its own move (move_to), whether it can be spared (spare), a load done, an earlier life of it
// learnt; and tells its record after.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/node/contacts.h"
#include "protocol/node/directory.h"
#include "protocol/node/node_clock.h"
#include "protocol/node/node_facts.h"
#include "protocol/node/node_log.h"
#include "protocol/node/value_roles.h"
#include "protocol/settings.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

class Membership {
public:
	Membership(const Layout &lay, const Settings &set, int id, const NodeClock &clock, NodeLog &log, NodeCounts &counts,
		   const Directory &directory, const Contacts &contacts, ComputeSide &cmp, NodeStorage &store)
		: lay(lay), set(set), id(id), clock(clock), log(log), counts(counts), directory(directory), contacts(contacts),
		  cmp(cmp), store(store)
	{
	}

	// where it is: its shard (none while its device holds a client), whether ready on it, the compute side's load of
	// it (a load starts a new epoch). The shard by reference: Transport says it in what it sends, StoredCheckpoints
	// whose checkpoints it keeps. The shard whose weights the compute side holds or loads: its shard but while its device
	// holds a client, when it keeps them, to be back on it ready at once
	const int &shard() const { return shard_; }
	bool ready() const { return ready_; }
	int weights() const { return weights_; }
	// The phase of its weights (Stay on one shard): being loaded; loaded; or, its home shard having failed to load,
	// waiting to load it again (at retry_at). It changes only in weights_to; with the clients held it decides what the
	// record says of where the node is (placed)
	enum class Weights : uint8_t { LOADING, LOADED, RETRY };
	Weights weights_phase() const { return phase_; }
	uint64_t retry_at() const { return retry_at_; }
	uint32_t load_epoch() const { return load_epoch_; }
	uint32_t incarnation() const { return incarnation_; }	// a restart: + 1
	uint64_t version() const { return record_version; }	// of its record: incarnation << 32 | changes of shard or readiness
	bool stores(int q) const { return shards_stored.count(q) != 0; }	// its storage holds shard q
	const std::set<int> &stores() const { return shards_stored; }
	// what a value's name says, seen from its shard (value_roles.h)
	ValueRoles roles() const { return ValueRoles(lay, shard_); }
	// this node as a request's things read it: its number, shard and readiness, and the rest (node_facts.h)
	const NodeFacts &facts() const { return facts_; }

	// A record of an earlier life of this node, of version `seen`, is newer than its own (OwnRecord::earlier_life): it
	// takes the incarnation after that one
	void learnt_self(uint64_t seen);

	// Stay on one shard: with its memory empty, on its home shard, not ready, loading it; its home shard, which could
	// not be loaded, loaded again once its time has come; a load that failed (true: it goes back to its home shard);
	// a load done; a shard its storage now holds
	void start_home(uint32_t incarnation, const std::set<int> &stored);
	void load_home_again();
	bool load_failed();
	void loaded();
	void stored(int q) { shards_stored.insert(q); }

	// Assign, the node's side: whether an assignment is refused (Settings::assign_guard), mine: this node's usable states,
	// one by request; its own move to shard q, loaded from node `from` (-1: its storage or the model's)
	bool refuses(const Assignment &asked, const std::vector<StayingNode> &keep, const std::vector<StayingNode> &mine) const;
	void move_to(int q, int from);

	// The client's role (protocol/succession.h): the requests whose client this node's device holds, while it is on no
	// shard. Whether it can be spared from its shard (usable: the usable states of each request this node knows, its own
	// and its peers' in the request's attempt); it takes request r's client role over (it leaves its shard, its weights
	// kept); it holds it no more (true: it held it; with none left it is back on the shard of its weights, ready if they
	// are loaded)
	bool holds_client(uint32_t r) const { return clients_held.count(r) != 0; }
	bool holds_clients() const { return !clients_held.empty(); }
	const std::set<uint32_t> &clients() const { return clients_held; }
	bool spare(const std::vector<StayingNode> &usable) const;
	void client_role_begins(uint32_t r);
	bool client_role_ends(uint32_t r);

private:
	friend struct ::ProtocolTest;
	void weights_to(Weights w);
	void placed(const char *why);

	const Layout &lay;
	const Settings &set;
	const int id;
	const NodeClock &clock;
	NodeLog &log;
	NodeCounts &counts;
	const Directory &directory;
	const Contacts &contacts;
	ComputeSide &cmp;		// a shard loaded
	NodeStorage &store;		// its incarnation kept
	int shard_ = -1;		// what its record says: placed()
	bool ready_ = false;
	int weights_ = -1;		// the shard the compute side holds or loads
	Weights phase_ = Weights::LOADING;	// ... and how far its load is
	uint64_t retry_at_ = 0;		// RETRY: when
	uint32_t load_epoch_ = 0;
	uint32_t incarnation_ = 1;
	uint64_t record_version = 0;
	std::set<int> shards_stored;
	std::set<uint32_t> clients_held;	// the requests whose client its device holds
	const NodeFacts facts_{ lay, set, id, shard_, ready_, clock, directory, contacts };
};

}	// namespace protocol
