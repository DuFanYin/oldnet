// A node's directory (R5): what it has of the other nodes' records, as far as nodes use them (the shard each
// is on, whether it is ready, the record's version), and when it last heard from each. Used only to decide
// whom to ask and whom to tell; nothing in it is agreed on.
//
// The nodes ready on a shard are asked for on every tick, for every request: they are kept in a list by
// shard, changed only when an entry's shard or readiness changes. The other questions of where nodes are
// are answered from those lists, the nodes on each shard and the layout's, in the same order as a scan
// of every node (by number), each node once; only who is there now is a scan.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/layout.h"

// an entry of the directory: another node's record, as far as nodes use it
struct DirectoryEntry {
	int32_t shard = -1;
	bool ready = false;
	uint64_t version = 0;
	uint32_t counter = 0;
	uint64_t heard = 0;		// the last message of any kind from it (0: none)
	uint64_t direct = 0;		// ... that came directly, not passed on by a third node (M47)
	uint64_t unheard = 0;		// P8: when this node first sent it a message directly since it last said
					// it heard this node directly (0: none since)
	uint64_t relayed = 0;		// when a question to it was last also sent through others (M47)
};

struct Directory {
	Directory(const Layout &lay, int self);
	const DirectoryEntry &operator[](int n) const { return entries[n]; }

	// node n's record, taken when its version is newer than the one the directory has (then true)
	bool learn(int n, int32_t shard, bool ready, uint64_t version);
	// a telling of node n's record at `version`, with n's counter of its tellings: true when that is the
	// version the directory has and the telling is later than any before (which it then is)
	bool told(int n, uint64_t version, uint32_t counter);
	// a message from node n: directly, or passed on by a third node; heard_you: n said it heard this node (P8)
	void heard_from(int n, uint64_t now, bool direct, bool heard_you);
	// a message to node n, directly (P8)
	void sent_to(int n, uint64_t now) { if (!entries[n].unheard) entries[n].unheard = now; }
	uint64_t &relayed(int n) { return entries[n].relayed; }
	// heard from within the time to find a node gone
	bool there(int n, uint64_t now) const { return entries[n].heard && now - entries[n].heard <= lay.ns(lay.set.gone_ms); }

	// The nodes other than this one, by number. q is a shard of the layout, g a stage.
	const std::vector<int> &holders(int q) const;	// ready on shard q
	std::vector<int> stage_holders(int g) const;	// ready on a shard of stage g
	// The neighbours of shard q: the nodes on the shards it exchanges values with, its stage's and the
	// same rank's of the stages before and after (the last stage and stage 0 are adjacent). Those the
	// directory has there, and those whose home is there (how an empty directory starts).
	std::vector<int> neighbours(int q) const;
	std::vector<int> checkpoint_holders(int q) const;	// that can give shard q's checkpoints (Layout::gives_checkpoint)
	std::vector<int> storers_off(int q) const;	// whose storage holds shard q (the layout's) and not on it
	std::vector<int> there_but(int n, uint64_t now) const;	// there, other than node n

private:
	const Layout &lay;
	const int self;
	std::vector<DirectoryEntry> entries;	// by node
	std::vector<std::vector<int>> ready_on;	// by shard: the nodes the directory has ready on it
	std::vector<std::vector<int>> on;	// by shard: the nodes the directory has on it, ready or not
	std::vector<std::vector<int>> homes;	// by shard: the nodes whose home it is
	std::vector<std::vector<int>> stored;	// by shard: the nodes whose storage holds it (the layout's)
	void place(int n, bool in);		// node n into (or out of) the lists of its entry's shard
	std::vector<int> by_number(std::vector<int> &&v) const;	// by number, each once, this one left out
};
