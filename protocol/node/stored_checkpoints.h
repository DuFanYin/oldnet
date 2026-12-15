// The checkpoints this node's storage holds (StoredCheckpoints; docs/protocol.md, "Checkpoints": Take and keep, Tell the
// holders, Drop), of every request and shard, with when each was put and whether the storage has written it (it outlives
// the process then); and those being read from the storage, off the loop, for the nodes that pulled them meanwhile, for a
// pusher's copies, or to start from. A checkpoint given is on its way while it is read or its pieces wait for this node's
// link up (On its way). It holds the storage, and the transport it gives through.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/node_clock.h"
#include "protocol/node/node_log.h"
#include "protocol/node/transport.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

class StoredCheckpoints {
public:
	StoredCheckpoints(NodeStorage &store_, Transport &transport_, NodeCounts &counts_, NodeLog &log_, const NodeClock &clock_,
			  const Settings &set_, const Layout &lay_, int id_, const int &shard_)
		: store(store_), transport(transport_), counts(counts_), log(log_), clock(clock_), set(set_), lay(lay_), id(id_),
		  shard(shard_)
	{
	}

	// a checkpoint held: when it was put, and whether the storage has written it
	struct HeldCheckpoint {
		uint64_t t = 0;
		bool written = false;
	};
	// a request's, (shard, step) -> the checkpoint
	using Held = std::map<std::pair<int32_t, int32_t>, HeldCheckpoint>;
	// one being read: the nodes that pulled it meanwhile, each with the node its pull came through (-1: directly) and the
	// pieces it wants (WANT_ALL: all), sent them once it is read the way each pull came; a pusher's copy to these, once
	// read (push_copy); whether this node would start from it (Get)
	struct Reading {
		std::map<ReturnPath, std::vector<PullItem>> to;
		std::set<int> push;
		bool start = false;
	};

	// request req's checkpoints held (nullptr: none)
	const Held *of(uint32_t req) const
	{
		auto it = held.find(req);
		return it == held.end() ? nullptr : &it->second;
	}
	bool holds(uint32_t req, int32_t q, int32_t step) const
	{
		const Held *h = of(req);
		return h && h->count({ q, step });
	}
	// those being read, by (request, shard, step)
	const std::map<std::tuple<uint32_t, int32_t, int32_t>, Reading> &reading() const { return reading_; }
	// X(q, step) of request req is being read for a pusher's copy to x
	bool read_for_copy_to(uint32_t req, int32_t q, int32_t step, int x) const
	{
		auto rd = reading_.find({ req, q, step });
		return rd != reading_.end() && rd->second.push.count(x);
	}
	// Whether this node keeps a checkpoint of shard q sent to it: any (any_holder), else while it is a giver of q (on q,
	// or storing q by the layout; a shard it fetched since does not count)
	bool keeps_checkpoints_of(int32_t q) const { return set.any_holder || lay.gives_checkpoint(id, shard, q); }
	// Whether it would keep checkpoint X(q, step) of request req, were it sent it: it keeps shard q's checkpoints, the
	// checkpoint is not older than the drop line (`line`), and it has it not
	bool keeps(uint32_t req, int32_t q, int32_t step, int32_t line) const
	{
		return step >= line && keeps_checkpoints_of(q) && !holds(req, q, step);
	}
	// Tell the holders: those it holds of request req, said in answer to its client's poll (one its storage has not
	// written yet too, said as such)
	std::vector<CheckpointEntry> said(uint32_t req) const;
	// A checkpoint or a whole state on its way to node x (g): being read for it, its datagrams waiting for this node's
	// link up, or not yet off it
	bool given_coming(const BulkId &g) const;
	// When it will have left this node's link up, as it reckons now (being read: as if it were read now, behind all that
	// waits)
	uint64_t given_until(const BulkId &g) const;

	// On its way: a pull of a checkpoint this node holds (w.name, of the request of h: a K_CHECKPOINT of it from this
	// node, unnamed) goes later, in pieces as a value goes (pieces.h): those the pull wants by piece (WANT_THESE: a
	// window the taker asks, or those it lost), else its first ones, the rest at the taker's pace (a checkpoint is asked
	// of one giver at a time, Get: the question is answered with it), behind what else this node sends; the way the pull
	// came. Its bytes are read off the loop, once for every node that pulls it meanwhile; given lately, they are still
	// here, for the pieces asked. One on its way to the node that pulls the whole (being read, its pieces waiting for
	// this node's link up or not yet off it) is neither read nor sent again: the answer says it is coming (NAME_COMING),
	// as of a value; so are pieces asked that wait here still for that node (waiting: they are not queued again). False:
	// it is not here.
	bool give(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting = nullptr);
	// What node asker.src wants of checkpoint X(q, step) of the request of h, its bytes `data`, the way its pull came
	// (asker.via)
	void answer(const MsgHeader &h, int32_t q, int32_t step, const ReturnPath &asker, const std::vector<char> &data,
		    const PullItem &w, bool *waiting = nullptr);

	// the checkpoints the storage holds when the process starts (they outlive it), with when they were put
	void from_storage(const std::vector<StoredCheckpoint> &stored);
	// one put is written: said so from now on (Tell the holders; it outlives the process)
	void written(uint32_t req, int32_t q, int32_t step);
	// X(q, step) of request req into the storage, which may refuse it (checkpoints_unwritten_max): then it is not kept,
	// nor said
	void keep(uint32_t req, int32_t q, int32_t step, std::vector<char> data);
	// X(q, step) of request req is read from the storage off the loop, once for whoever asks while it is read: for the
	// node that pulled it (from: the pieces w wants), for a pusher's copy to storer x, to start from
	void read_for(uint32_t req, int32_t q, int32_t step, const ReturnPath &from, PullItem &&w) { read(req, q, step).to[from].push_back(std::move(w)); }
	void read_for_copy(uint32_t req, int32_t q, int32_t step, int x) { read(req, q, step).push.insert(x); }
	void read_to_start(uint32_t req, int32_t q, int32_t step) { read(req, q, step).start = true; }
	// ... read (ok: whole, its bytes `data`): what it was read for. One that could not be read, or that is not whole,
	// is forgotten: kept, it would be started from and pulled again and again (nothing: nor one not being read)
	std::optional<Reading> read_done(uint32_t req, int32_t q, int32_t step, bool ok, const std::vector<char> &data);

	// Drop: one checkpoint, here and in the storage
	void forget(uint32_t req, int32_t q, int32_t step);
	// request req's checkpoints of steps before `below`, of every shard (INT32_MAX: all of them), and what of them waits
	// to be sent (On its way)
	void drop_below(uint32_t req, int32_t below);
	// the checkpoints of shard q, of every request, once this node is no longer a giver of q (it left q and does not store
	// it by the layout). One being read still goes, when read, to the nodes that pulled it meanwhile.
	void drop_shard(int32_t q);
	// Those of a request that has gone, or that this node does not know (known: it restarted), go after
	// Settings::expire_s from when they were put. Those given are no longer on their way once they have left the link up;
	// their bytes stay ask_after_ms more, for the pieces pulled again.
	void expire(const std::function<bool(uint32_t)> &known);

private:
	friend struct ::ProtocolTest;
	NodeStorage &store;
	Transport &transport;
	NodeCounts &counts;
	NodeLog &log;
	const NodeClock &clock;
	const Settings &set;
	const Layout &lay;
	const int id;
	const int &shard;
	std::map<uint32_t, Held> held;
	std::map<std::tuple<uint32_t, int32_t, int32_t>, Reading> reading_;
	Reading &read(uint32_t req, int32_t q, int32_t step);
};

}	// namespace protocol
