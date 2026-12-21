// The checkpoints this node's storage holds (StoredCheckpoints; docs/protocol.md, "Checkpoints": Where, Locations,
// Dropping), of every request and shard, with when each was put and whether the storage has written it (it outlives
// the process then); and those being read from the storage, off the loop, for the nodes that pulled them meanwhile, for a
// node's copies, or to start from. It holds the storage, and sends nothing: a checkpoint given, which is in flight
// while it is read or its pieces wait for this node's link up (In flight), is serving pulls' (PullServing).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/completed_checkpoint.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/node/base/node_log.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

namespace protocol {

class StoredCheckpoints {
public:
	StoredCheckpoints(NodeStorage &store_, NodeLog &log_, const NodeClock &clock_, const Settings &set_, const Layout &layout_,
			  int id_, const int &shard_)
		: store(store_), log(log_), clock(clock_), set(set_), layout(layout_), id(id_), shard(shard_)
	{
	}

	// a checkpoint held: when it was put, and whether the storage has written it
	struct Entry {
		uint64_t t = 0;
		bool written = false;
	};
	// a request's, (shard, step) -> the checkpoint
	using OfRequest = std::map<std::pair<int32_t, int32_t>, Entry>;
	// one being read: the nodes that pulled it meanwhile, each with the node its pull came through (-1: directly) and the
	// pieces it wants (PullMode::all: all), sent them once it is read the way each pull came; this node's copy to these, once
	// read (CheckpointCopies::send_one); whether this node would start from it (The attempt's start)
	struct Reading {
		std::map<ReturnPath, std::vector<PullItem>> to;
		std::set<int> push;
		bool start = false;
	};

	// request req's checkpoints held (nullptr: none)
	const OfRequest *of(uint32_t req) const
	{
		auto it = by_request.find(req);
		return it == by_request.end() ? nullptr : &it->second;
	}
	bool has(uint32_t req, int32_t q, int32_t step) const
	{
		const OfRequest *h = of(req);
		return h && h->count({ q, step });
	}
	// those being read, by (request, shard, step)
	const std::map<std::tuple<uint32_t, int32_t, int32_t>, Reading> &reading() const { return reading_; }
	// X(q, step) of request req is being read for this node's copy to x
	bool read_for_copy_to(uint32_t req, int32_t q, int32_t step, int x) const
	{
		auto rd = reading_.find({ req, q, step });
		return rd != reading_.end() && rd->second.push.count(x);
	}
	// Locations: those it holds of request req, said in answer to its coordinator's poll (one its storage has not
	// written yet too, said as such)
	std::vector<CheckpointEntry> poll_entries(uint32_t req) const;
	// the checkpoints the storage holds when the process starts (they outlive it), with when they were put
	void from_storage(const std::vector<StoredCheckpoint> &stored);
	// one put is written: said so from now on (Locations; it outlives the process)
	void written(uint32_t req, int32_t q, int32_t step);
	// X(q, step) of request req into the storage, which may refuse it (checkpoints_unwritten_max): then it is not kept,
	// nor said
	bool save(uint32_t req, int32_t q, int32_t step, std::vector<char> data);
	// X(q, step) of request req is read from the storage off the loop, once for whoever asks while it is read: for the
	// node that pulled it (from: the pieces w wants), for this node's copy to storage location x, to start from
	void read_for(uint32_t req, int32_t q, int32_t step, const ReturnPath &from, PullItem &&w) { read(req, q, step, false).to[from].push_back(std::move(w)); }
	void read_for_copy(uint32_t req, int32_t q, int32_t step, int x) { read(req, q, step, false).push.insert(x); }
	void read_to_start(uint32_t req, int32_t q, int32_t step) { read(req, q, step, true); }
	// ... read (ok: whole, its bytes `data`): what it was read for. One that could not be read, or that is not whole,
	// is forgotten: kept, it would be started from and pulled again and again (nothing: nor one not being read)
	std::optional<Reading> read_done(uint32_t req, int32_t q, int32_t step, bool ok, const std::vector<char> &data);

	// Drop: one checkpoint, here and in the storage
	void forget(uint32_t req, int32_t q, int32_t step);
	// request req's checkpoints of the steps it no longer keeps (kept), of every shard
	void drop(uint32_t req, const CheckpointRetention &kept);
	// Those of a request that has gone, or that this node does not know (known: it restarted), go after
	// Settings::expire_s from when they were put.
	void expire(const std::function<bool(uint32_t)> &known);

private:
	NodeStorage &store;
	NodeLog &log;
	const NodeClock &clock;
	const Settings &set;
	const Layout &layout;
	const int id;
	const int &shard;
	std::map<uint32_t, OfRequest> by_request;
	std::map<std::tuple<uint32_t, int32_t, int32_t>, Reading> reading_;
	Reading &read(uint32_t req, int32_t q, int32_t step, bool start);
};

}	// namespace protocol
