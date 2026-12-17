// A node's directory (Tell): what it has of the other nodes' records, as far as nodes use them (the shard each is on,
// whether it is ready, the record's version); what it heard from each is its contacts (Contacts, contacts.h). Used
// only to decide whom to ask and whom to tell; nothing in it is agreed on.
//
// The nodes ready on a shard are asked for on every tick, for every request: they are kept in a list by
// shard, changed only when an entry's shard or readiness changes. The other questions of where nodes are
// are answered from those lists, the nodes on each shard and the layout's, in the same order as a scan
// of every node (by number), each node once.
//
// Its anti-entropy: every poll period a node tells one node picked at random a digest of the versions of the
// records it has, a number by group of DIGEST_GROUP nodes (REC_DIGEST). For the groups whose digests differ, the
// other answers with its versions of them (REC_VERSIONS); then the two send each other the records the other lacks
// (REC_OF). Every answer is at most a datagram: what does not fit goes at a later exchange (the digests still
// differ). What it is to be told and how often is here (whom, which groups, when a node was last told or taken
// from); the core sends (node_records.cpp). This node's own record is not in the directory: its version is given.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"

namespace protocol {

// an entry of the directory: another node's record, as far as nodes use it
struct DirectoryEntry {
	int32_t shard = -1;
	bool ready = false;
	uint64_t version = 0;
	uint32_t counter = 0;
};

struct Directory {
	Directory(const Layout &lay, int self);
	const DirectoryEntry &operator[](int n) const { return entries[n]; }

	// node n's record, taken when its version is newer than the one the directory has (then true)
	bool learn(int n, int32_t shard, bool ready, uint64_t version);
	// a telling of node n's record at `version`, with n's counter of its tellings: true when that is the
	// version the directory has and the telling is later than any before (which it then is)
	bool told(int n, uint64_t version, uint32_t counter);

	// The nodes other than this one, by number. q is a shard of the layout, g a stage.
	const std::vector<int> &holders(int q) const;	// ready on shard q
	const std::vector<int> &nodes_on(int q) const;	// on shard q, ready or not
	std::vector<int> stage_holders(int g) const;	// ready on a shard of stage g
	// The neighbours of shard q: the nodes on the shards it exchanges values with (Layout::neighbour_shards), those
	// the directory has there and those whose home is there (how an empty directory starts). A node is on a
	// shard from its start (Stay on one shard: its home, until it is assigned another), so it asks this of its own
	// shard; a q that is no shard has none.
	std::vector<int> neighbours(int q) const;
	std::vector<int> checkpoint_holders(int q) const;	// that can give shard q's checkpoints (Layout::gives_checkpoint)
	std::vector<int> storers_off(int q) const;	// whose storage holds shard q (the layout's) and not on it

	// Anti-entropy. own: the version of this node's own record
	void restart(uint32_t incarnation);	// this node's life begins: none told or taken from yet
	int groups() const { return (lay.N + DIGEST_GROUP - 1) / DIGEST_GROUP; }
	uint64_t version_of(int x, uint64_t own) const { return x == self ? own : entries[x].version; }	// of node x's record, as here
	uint64_t digest(int g, uint64_t own) const;			// of the versions it has of group g's nodes
	std::vector<GroupVersions> versions(const std::vector<int> &gs, uint64_t own) const;	// of groups gs' nodes (REC_VERSIONS)
	int digest_to();		// the node told its digest this poll period (at least two nodes)
	// of the groups whose digests differ, those one datagram's REC_VERSIONS holds, from the k-th on (so that, when
	// more differ than fit, the next answer starts elsewhere); answered: from where the last answer to a digest ended
	static std::vector<int> fitting(const std::vector<int> &gs, size_t k, int datagram_max);
	std::vector<int> answered(const std::vector<int> &differ, int datagram_max) { return fitting(differ, digest_turn++, datagram_max); }
	// node x, whose record here is newer than the one it told, or of its version but not the same, is told the one
	// here once every `every` at most: now (then true, and it is told now)
	bool tells_older(int x, uint64_t now, uint64_t every);
	// a telling of node x's record was taken here within `within` of now; one is taken now
	bool taken_lately(int x, uint64_t now, uint64_t within) const { return taken_from[x] && now - taken_from[x] < within; }
	void taken(int x, uint64_t now) { taken_from[x] = now; }

private:
	const Layout &lay;
	const int self;
	std::vector<DirectoryEntry> entries;	// by node
	std::vector<std::vector<int>> ready_on;	// by shard: the nodes the directory has ready on it
	std::vector<std::vector<int>> on;	// by shard: the nodes the directory has on it, ready or not
	std::vector<std::vector<int>> homes;	// by shard: the nodes whose home it is
	std::vector<std::vector<int>> stored;	// by shard: the nodes whose storage holds it (the layout's)
	std::vector<uint64_t> told_older;	// by node, when this node last told it its record here was newer
	std::vector<uint64_t> taken_from;	// by node, when a record of it was last taken here
	uint64_t rng = 0;
	uint32_t digest_turn = 0;	// the digests it answered: where the next answer's groups begin
	void place(int n, bool in);		// node n into (or out of) the lists of its entry's shard
	std::vector<int> by_number(std::vector<int> &&v) const;	// by number, each once, this one left out
};

}	// namespace protocol
