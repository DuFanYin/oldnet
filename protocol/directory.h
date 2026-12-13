// A node's directory (R5): what it has of the other nodes' records, as far as nodes use them (the shard each
// is on, whether it is ready, the record's version), and when it last heard from each. Used only to decide
// whom to ask and whom to tell; nothing in it is agreed on.
//
// The nodes ready on a shard are asked for on every tick, for every request: they are kept in a list by
// shard, changed only when an entry's shard or readiness changes. The other questions of where nodes are
// are answered from those lists, the nodes on each shard and the layout's, in the same order as a scan
// of every node (by number), each node once.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/layout.h"
#include "protocol/relay.h"

// an entry of the directory: another node's record, as far as nodes use it, and what this node heard from it
struct DirectoryEntry {
	int32_t shard = -1;
	bool ready = false;
	uint64_t version = 0;
	uint32_t counter = 0;
	Contact contact;
};

struct Directory {
	Directory(const Layout &lay, const Settings &set, int self);
	const DirectoryEntry &operator[](int n) const { return entries[n]; }

	// node n's record, taken when its version is newer than the one the directory has (then true)
	bool learn(int n, int32_t shard, bool ready, uint64_t version);
	// a telling of node n's record at `version`, with n's counter of its tellings: true when that is the
	// version the directory has and the telling is later than any before (which it then is)
	bool told(int n, uint64_t version, uint32_t counter);
	// what this node heard from node n, and sent it (relay.h)
	Contact &contact(int n) { return entries[n].contact; }
	bool there(int n, uint64_t now) const { return entries[n].contact.there(set, now); }

	// The nodes other than this one, by number. q is a shard of the layout, g a stage.
	const std::vector<int> &holders(int q) const;	// ready on shard q
	std::vector<int> stage_holders(int g) const;	// ready on a shard of stage g
	// The neighbours of shard q: the nodes on the shards it exchanges values with (Layout::neighbour_shards), those
	// the directory has there and those whose home is there (how an empty directory starts). A node is on a
	// shard from its start (R1: its home, until it is assigned another), so it asks this of its own shard; a q
	// that is no shard has none.
	std::vector<int> neighbours(int q) const;
	std::vector<int> checkpoint_holders(int q) const;	// that can give shard q's checkpoints (Layout::gives_checkpoint)
	std::vector<int> storers_off(int q) const;	// whose storage holds shard q (the layout's) and not on it

private:
	const Layout &lay;
	const Settings &set;
	const int self;
	std::vector<DirectoryEntry> entries;	// by node
	std::vector<std::vector<int>> ready_on;	// by shard: the nodes the directory has ready on it
	std::vector<std::vector<int>> on;	// by shard: the nodes the directory has on it, ready or not
	std::vector<std::vector<int>> homes;	// by shard: the nodes whose home it is
	std::vector<std::vector<int>> stored;	// by shard: the nodes whose storage holds it (the layout's)
	void place(int n, bool in);		// node n into (or out of) the lists of its entry's shard
	std::vector<int> by_number(std::vector<int> &&v) const;	// by number, each once, this one left out
};
