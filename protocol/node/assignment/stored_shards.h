// The shards this node's storage holds (StoredShards; docs/protocol.md, "Shards"): those it held when the process started
// and those pulled into it since; of the one being pulled, which ranges (v_shard) are written; and the ranges being read
// from it, off the loop, for the nodes that pulled them meanwhile. A range's place in its shard is defined here only. It
// holds the storage, and sends nothing: what is pulled is ShardPulling's, what is given BulkGiving's.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/relay.h"

namespace protocol {

class StoredShards {
public:
	StoredShards(NodeStorage &store, const ComputeSide &cmp, const Link &link) : store(store), cmp(cmp), link(link) {}

	bool has(int q) const { return held.count(q) != 0; }
	const std::set<int> &shards() const { return held; }
	void from_storage(const std::set<int> &s) { held = s; }	// those it holds as the process starts

	// shard q's bytes and ranges, and where range r of it is: (offset, bytes)
	uint64_t bytes(int q) const { return cmp.shard_bytes(q); }
	int ranges(int q) const { return link.shard_ranges(bytes(q)); }
	std::pair<uint64_t, size_t> span(int q, int r) const;

	// ---- the shard being pulled into the storage (one at a time: a node loads one shard). What came of another
	// before is let go; one not pulled further leaves what was written unsaid
	int pulling() const { return pull.q; }
	void pull_begins(int q);
	void pull_ends() { pull = Pull{}; }
	// range r of it is put together, or not yet: true while it is wanted (neither being written nor written)
	bool wanted(int r) const { return pull.q >= 0 && r >= 0 && r < (int)pull.state.size() && pull.state[(size_t)r] == missing; }
	// range r put together: into the storage; how many are being written
	void write(int r, std::vector<char> &&data);
	int writing() const { return pull.writing; }
	// range r of shard q written: true once every range of it is, the storage told it holds q (it does from now on)
	bool written(int q, int r);

	// ---- ranges read for the nodes that pull them: each with the node its pull came through and the pieces it wants
	// (PullMode::all: all), given once read, the way each pull came
	struct Reading {
		std::map<ReturnPath, std::vector<PullItem>> to;
	};
	int reading() const { return (int)reading_.size(); }
	bool being_read(int q, int r) const { return reading_.count({ q, r }) != 0; }
	void read_for(int q, int r, const ReturnPath &from, PullItem &&w);
	std::optional<Reading> read_done(int q, int r);

private:
	enum : uint8_t { missing, in_write, in_store };
	struct Pull {
		int q = -1;
		std::vector<uint8_t> state;	// by range
		int writing = 0, written = 0;
	};
	NodeStorage &store;
	const ComputeSide &cmp;
	const Link &link;
	std::set<int> held;
	Pull pull;
	std::map<std::pair<int, int>, Reading> reading_;
};

}	// namespace protocol
