// Who owns values that are taken and given by name: a request's run in a lane, the process's shards' weights, the
// request a coordinator takes in. An owner says what it needs, whether it holds a name, and whether it makes one when
// asked; of whom a value is asked, and what the others' records say of it, is not its to know. With it is kept what
// the exchange keeps of its values: what it asks for (in) and what others ask of it (out). And how the others' records
// say of an owner's values (Reading): by a lane's section of what each node says, or, of what is of no lane, by what a
// node says of itself alone.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/peers.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/give.h"

namespace protocol {

// From when a value lacked holds the node up: from when it is asked for; from when its KV cache's computation
// stopped for it (KvCache::stopped_at: the all-reduce its step waits at, what its next step begins with while none
// runs); or not yet, asked ahead of the step that takes it, so that it is on its way when the step comes to it
enum class HoldsUp : uint8_t { asked, stopped, not_yet };
// What a lane's run needs, by its own place and the process's alone (needs), in the order it is asked for: the request
// itself; else what its jobs for others are made of, the checkpoints of other shards it keeps, the KV cache it is to
// take, each all-reduce of the step it computes, and of each of its next steps what the step begins with, the stage
// before's handoff and its rows; last, what its stage's log lacks of the steps a node of the stage says its own holds
// (log: Lane::fill). A need says nothing of where what it lacks comes from, but that last: of its stage's nodes
struct Need {
	enum class Of : uint8_t { request, jobs, copies, kv_cache, round, value, log } of = Of::value;
	int32_t step = NONE;	// round: the step
	Round round;		// round: the all-reduce
	Name name;		// value, log: the one name (what a step begins with, its rows; a value its log lacks)
	HoldsUp holds_up = HoldsUp::asked;
};

// A name wanted: what a need is asked by
struct Want {
	Name name;
	int32_t hint = -1;	// wanted to make what another asked for: who asked, a node that holds it, likely
	// a sum wanted beside its parts, which nodes that are there are to make soon: asked only of a node that holds
	// it, and only once one has held it for a poll period (Asking::ask)
	bool lazy = false;
	HoldsUp holds_up = HoldsUp::asked;	// (its need's)
	// wanted to fill its stage's log (Need::Of::log): asked of the nodes of its stage alone, whose logs hold it as its
	// own is to, and of them each step's of another in turn (Sources::candidates, Asking::ask)
	bool peer = false;
	bool operator==(const Want &) const = default;
};

// The node's own place, as it is when it is read: what an owner and the exchange are given of the process
struct Here {
	uint64_t now = 0;
	int32_t shard = -1;	// the shard it is on (-1: none)
	bool role = false;	// it holds the coordinator's role: it serves no shard, whatever shard it is on
	bool on_shard() const { return !role && shard >= 0; }
};

inline const Told no_told;	// what is told of no lane

// How the others' records say of an owner's values: by the lane's section of what each node says, of the admission
// the lane is told; of what is of no lane, by what a node says of itself alone, as one at a request's start
struct Reading {
	int lane = -1;			// (-1: of no lane)
	const Told *told = &no_told;	// what the lane is told
	int retention = 0;		// the steps whose values a node keeps
	// node x's record that says whether it holds a value (none: it said nothing fresh of the lane, or of another
	// admission)
	const LaneRecord *held_by(const Evidence &ev, int32_t x, const Entry &e, uint64_t now) const
	{
		if (lane < 0)
			return &at_start;
		const Heard *h = ev.fresh_said(x, e, lane, now);
		return h && h->told.admission == told->admission ? &h->rec : nullptr;
	}
	// ... whether it is to make one (none: it said nothing fresh of the lane; one not told of the lane's admission yet
	// works from the attempt's start: the ask tells it)
	const LaneRecord *made_by(const Evidence &ev, int32_t x, uint64_t now) const
	{
		return lane < 0 ? &at_start : ev.fresh_record(x, lane, told->admission, now);
	}
};

struct Sources;

// ws is what f was last asked for: of a list short enough to be told from the one before by looking
inline bool listed(const Fetch &f, const std::vector<Want> &ws)
{
	return std::equal(ws.begin(), ws.end(), f.listed.begin(), f.listed.end(), [](const Want &w, const Name &n) { return w.name == n; });
}

struct Owner {
	explicit Owner(bool notes = false) : in(notes) {}
	Fetch in;	// what it lacks and asks for
	Give out;	// what others ask of it
	// counts the changes of what the candidates kept with its asks are kept by, of its own and the process's (of what
	// is of no lane: none is kept)
	uint64_t asked_serial = 0;
	// ---- what it asks for
	virtual bool asks() const { return true; }	// it lacks something still
	// What it wants, in the order it asks for it (src: where a value comes from, as things are; heard: the nodes of
	// which what is heard changed since it was last asked this; spoke: the endpoints heard since, Peers::spoke). same:
	// it is what it last asked for (Fetch::listed)
	virtual const std::vector<Want> &wants(const Sources &src, const std::vector<Peers::Changed> &heard, const std::vector<int32_t> &spoke, bool &same) = 0;
	// since when no step of its runs, a value lacked holding it up from then (HoldsUp::stopped; 0: none does)
	virtual uint64_t stopped_at() const { return 0; }
	virtual bool takes(const Name &n) const = 0;	// a piece of n is its to take
	virtual void piece_came(const Piece &) {}	// ... one came, of a value it asked for
	virtual void put(const Name &n, std::vector<char> &&bytes) = 0;	// ... and the value is whole
	virtual Reading reading() const = 0;
	// the bytes of the values it holds whole and of what comes of them in pieces
	virtual uint64_t held_bytes() const { return in.held_bytes(); }
	virtual std::string waits(uint64_t now) const { return in.waits(now); }	// what it waits for, on a line
	virtual bool holds(const Name &n) const = 0;	// whole, in its memory, or where it reads it of itself: not asked of another
	virtual bool in_log(const Name &) const { return false; }	// a log in its storage holds it, written or being written
	// ---- what it needs, of a request's run (any other owner asks outright for what it lacks)
	virtual std::vector<Need> needs(const Here &) const { return {}; }
	// the name of a need that is its own to name, as things are: the KV cache it is to take, the checkpoint of another
	// shard it is to have next (none: none now)
	virtual std::optional<Name> named(const Need &, const Here &) const { return std::nullopt; }
	// what a job of its, a value it is to make for who asked, is made of
	virtual std::vector<Name> made_of(const Name &) const { return {}; }
	virtual bool sliced(int, uint8_t, int32_t) const { return false; }	// an all-reduce of a stage, of a step: it goes in slices
	// ---- what it gives
	virtual Values::Bytes to_give(const Name &) const { return nullptr; }	// a value's bytes, shared (none: it does not hold it)
	// what it holds was asked for, at this time: kept while it is; spare: by those for whom it is only one more copy
	// (Giving::spare)
	virtual void asked(const Name &, uint64_t, bool /*spare*/) {}
	virtual bool makes_on_demand(const Name &) const { return false; }	// asked of it and not held, it makes or reads it for who asks
	// ... it reads it of its storage, where it is as held: what a node says it holds is so, there or in memory (an ask
	// of a value held, Ask::ready, is one of it)
	virtual bool stores(const Name &) const { return false; }
	virtual bool will_have(const Name &) const { return false; }	// it is to have a value it lacks
	virtual Give::WillHave will_have_by() const { return {}; }	// ... what says so, all of it

protected:
	~Owner() = default;
};

}	// namespace protocol
