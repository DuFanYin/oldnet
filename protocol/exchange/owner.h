// Who owns values that are taken and given by name: a request's run in a lane, the process's shards' weights, the
// request a coordinator takes in. An owner says what it needs, whether it holds a name, and whether it makes one when
// asked; of whom a value is asked, and what the others' records say of it, is not its to know. With it is kept what
// the exchange keeps of its values: what it asks for (in) and what others ask of it (out). And how the others' records
// say of an owner's values (Reading): by what each node says of its lane, or, of what is of no lane, by what a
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
#include "protocol/exchange/far.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/give.h"

namespace protocol {

// What a lane's run needs, by its own place and the process's alone (needs), in the order it is asked for: the request
// itself; else what its jobs for others are made of, each all-reduce of the step it computes, and of each of its next steps what the step begins with, the stage
// before's handoff and its rows; last, what its stage's log lacks of the steps a node of the stage says its own holds
// (log: Lane::fill). A need says nothing of where what it lacks comes from, but that last: of its stage's nodes
struct Need {
	enum class Of : uint8_t { request, jobs, round, value, log } of = Of::value;
	int32_t step = NONE;	// round: the step
	Round round;		// round: the all-reduce
	Name name;		// value, log: the one name (what a step begins with, its rows; a value its log lacks)
	HoldsUp holds_up = HoldsUp::asked;
};

// The node's own place, as it is when it is read: what an owner and the exchange are given of the process
struct Here {
	uint64_t now = 0;
	int32_t shard = -1;	// the shard it is on (-1: none)
	bool role = false;	// it holds the coordinator's role: it serves no shard, whatever shard it is on
	bool on_shard() const { return !role && shard >= 0; }
};

// How the others' records say of an owner's values: of a run's, by what each node says of its lane, of the request this
// one's is told of; of what is of no lane, by what a node says of itself alone, as one at a request's start
struct Reading {
	const Told *told = nullptr;	// what the lane is told (none: of no lane)
	// a node's record that says whether it holds a value (e: what is heard of it; none: it said nothing fresh, or of another request)
	const LaneRecord *held_by(const Evidence &ev, const Entry &e, uint64_t now) const
	{
		if (!told)
			return &at_start;
		return ev.fresh(e, now) && e.said.told.request() == told->request() ? &e.said.rec : nullptr;
	}
	// ... node x's, whether it is to make one (none: it said nothing fresh; one not told of the lane's request yet
	// works from the request's start: the ask tells it)
	const LaneRecord *made_by(const Evidence &ev, int32_t x, uint64_t now) const { return !told ? &at_start : ev.fresh_record(x, told->request(), now); }
};

struct Sources;

struct Owner {
	explicit Owner(const Give::Most &asks_kept = {}, bool notes = false) : in(notes), out(asks_kept) {}
	Fetch in;	// what it lacks and asks for
	Give out;	// what others ask of it
	// ---- what it asks for
	virtual bool asks() const { return true; }	// it lacks something still
	// What it wants, as things are, said to `in` (Fetch::want; src: where a value comes from; heard: the nodes of which
	// what is heard changed since it last said this)
	virtual void say_wants(const Sources &src, const std::vector<int32_t> &heard) = 0;
	// since when no step of its runs, a value lacked holding it up from then (HoldsUp::stopped; 0: none does)
	virtual uint64_t stopped_at() const { return 0; }
	// the farthest step of its request that a node of this stage has made, as far as is known here (EMPTY: none is)
	virtual int32_t made_to(int /*stage*/) const { return EMPTY; }
	virtual bool takes(const Name &n) const = 0;	// a piece of n is its to take
	virtual void piece_came(const Piece &) {}	// ... one came, of a value it asked for
	virtual void put(const Name &n, std::vector<char> &&bytes) = 0;	// ... and the value is whole
	virtual Reading reading() const = 0;
	virtual const Far *far() const { return nullptr; }	// of its request: how far each node's log is (none: of no request)
	virtual int32_t request_said() const { return -1; }	// a node heard to say it has the owner's request (-1: none)
	// the bytes of the values it holds whole and of what comes of them in pieces
	virtual uint64_t held_bytes() const { return in.held_bytes(); }
	virtual std::string waits(uint64_t now) const { return in.waits(now); }	// what it waits for, on a line
	virtual bool holds(const Name &n) const = 0;	// whole, in its memory, or where it reads it of itself: not asked of another
	virtual bool in_log(const Name &) const { return false; }	// a log in its storage holds it, written or being written
	// ---- what it needs, of a request's run (any other owner asks outright for what it lacks)
	virtual std::vector<Need> needs(const Here &) const { return {}; }
	// what a job of its, a value it is to make for who asked, is made of
	virtual std::vector<Name> made_of(const Name &) const { return {}; }
	virtual bool sliced(int, uint8_t, int32_t) const { return false; }	// an all-reduce of a stage, of a step: it goes in slices
	// ---- what it gives
	// a value's bytes, shared, for an ask of this class (none: it does not hold it, or not for that class yet: Reads)
	virtual Values::Bytes to_give(const Name &, Class) const { return nullptr; }
	virtual void gave(const Name &, Class, uint64_t /*now*/) {}	// a window of what it holds is given
	virtual bool makes_on_demand(const Name &) const { return false; }	// asked of it and not held, it makes it for who asks
	// Not in its memory, it is in its storage, where it is as held (what a node says it holds is so, there or in memory;
	// an ask of a value held, Ask::ready, is one of it): it can be read for who asks with nothing taken of others
	virtual bool stores(const Name &) const { return false; }
	// ... and read in its turn among what the owner reads for others (Reads): noted, asked for as of this class (false:
	// it reads it as a job of its)
	virtual bool read_for(const Name &, Class, uint64_t /*now*/) { return false; }
	virtual bool will_have(const Name &) const { return false; }	// it is to have a value it lacks
	virtual Give::WillHave will_have_by() const { return {}; }	// ... what says so, all of it

protected:
	~Owner() = default;
};

}	// namespace protocol
