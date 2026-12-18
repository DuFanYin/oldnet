// What came straight from the other nodes in a request, as this node has it (PeerArrivals): how far each node has made,
// shown by what it made that came from it straight (made_by); of this stage, the latest step and all-reduces told by a
// value that came; and who asked this node for a KV cache. Getting there (docs/protocol.md): by it a node judges that a
// value it waits for is missing or late (Pulling) and that a node is catching up (pushing_nodes.h). The others' records are
// evidence, apart (PeerRecords, peer_records.h).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <optional>

#include "protocol/msg.h"
#include "protocol/node/membership/directory.h"
#include "protocol/value_roles.h"

namespace protocol {

class PeerArrivals {
public:
	// the latest step a partial sum or a sum of this stage's told of, and how many of its all-reduces have their sum at
	// the node that sent it
	int32_t told_step() const { return told_step_; }
	int told_allreduces() const { return told_allreduces_; }
	// by node: what came from it straight that it made showed it has made every value before this point of the making
	// order (ValueRoles::order) in this attempt
	const std::map<int, int64_t> &made() const { return made_by_; }
	// node x makes value n and has made it: something it made after n came from it (made_by)
	bool passed(int x, const ValueName &n, const Directory &directory, const ValueRoles &r) const;
	// when node x asked this node for a KV cache, as long as no record of it taken since has come (none: it has not)
	std::optional<uint64_t> kv_cache_asked_at(int x) const
	{
		auto s = kv_cache_asked.find(x);
		return s == kv_cache_asked.end() ? std::nullopt : std::optional<uint64_t>(s->second);
	}

	// a value of this stage's all-reduces of step `step` came from a node that has `done` of that step's all-reduces
	// with their sum
	void allreduces_told(int32_t step, int done);
	// what came straight from node x shows it has made every value before point o of the making order: the point
	// it had shown before (-1: none), if o is beyond it; else nothing
	std::optional<int64_t> made_by(int x, int64_t o);
	// node x asked this node for a KV cache, now: it is catching up (catching_up, pushing_nodes.h) until a record of it taken
	// later says otherwise
	void kv_cache_asked_by(int x, uint64_t now) { kv_cache_asked[x] = now; }
	// the KV cache goes: what came of how far the others are in this KV cache's steps
	void kv_cache_dropped();

private:
	int32_t told_step_ = -1;
	int told_allreduces_ = 0;
	std::map<int, uint64_t> kv_cache_asked;
	std::map<int, int64_t> made_by_;
};

}	// namespace protocol
