// What a node has heard of the others (the spec's world w, as one node sees it). A node is heard only through its
// echo of this node's stamp: what it said is as old as the echo at most, a bound the node knows. It is believed (fresh)
// while that bound is within the timeout; absent once asked and not heard for longer, the one timeout. Neither, it
// says nothing either way: a value it may hold is not counted on, nor counted lost. What a node says before it echoes
// anything (the first this node hears of it) is kept as it said it, of an age not known, until a datagram with an echo
// comes: a hint of whom to ask, never evidence. An echo is of this endpoint's clock only in its life (Stamp): one of a
// stamp of another life is none.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/datagram.h"

namespace protocol {

struct Entry {
	uint64_t asked = 0;	// first asked since it was last fresh (0: not)
	uint64_t echo = 0;	// the latest of this node's stamps it echoed, its clock in its life (0: none)
	Stamp stamp;		// ... its own stamp in that datagram
	Stamp theirs;		// its latest stamp heard: echoed back to it
	Record rec;
	Told told;
	int32_t wish = -1;
};

class Evidence {
public:
	explicit Evidence(uint64_t timeout) : timeout(timeout) {}
	const uint64_t timeout;
	std::map<int32_t, Entry> seen;
	Life life;		// this endpoint's (a requester's: none)

	// d's echo as this endpoint takes it: of its life, else none (of an earlier life, it was on its way since the process
	// began; of another not earlier, the node's storage was wiped and the others heard a process before it with its
	// incarnation or a later one: Node::message)
	void own_echo(Datagram &d) const
	{
		if (d.echo.life != life)
			d.echo = Stamp{};
	}

	bool fresh(int32_t x, uint64_t now) const
	{
		auto it = seen.find(x);
		return it != seen.end() && it->second.echo != 0 && now - it->second.echo <= timeout;
	}
	bool absent(int32_t x, uint64_t now) const
	{
		auto it = seen.find(x);
		return it != seen.end() && !fresh(x, now) && it->second.asked != 0 && now - it->second.asked > timeout;
	}
	// every one is fresh or absent: asked, each has given its answer
	template <class Nodes> bool settled(const Nodes &xs, uint64_t now) const
	{
		for (int32_t x : xs)
			if (!fresh(x, now) && !absent(x, now))
				return false;
		return true;
	}
	const Entry *fresh_entry(int32_t x, uint64_t now) const { return fresh(x, now) ? &seen.at(x) : nullptr; }

	// x is asked now: from now it may be judged absent, unless it is fresh
	void asking(int32_t x, uint64_t now)
	{
		Entry &e = seen[x];
		if (!fresh(x, now) && e.asked == 0)
			e.asked = now;
	}
	// a datagram heard of d.from, its echo this endpoint's (own_echo): the newest by its echo (then its own stamp) is its
	// record. True: a newer one
	bool heard(const Datagram &d, uint64_t now)
	{
		Entry &e = seen[d.from];
		e.theirs = std::max(e.theirs, d.stamp);
		if (d.echo.t == 0 && e.echo == 0 && d.stamp > e.stamp) {	// no echo yet: what it says, as a hint
			e.stamp = d.stamp;
			e.rec = d.rec;
			e.told = d.told;
			e.wish = d.wish;
		}
		if (d.echo.t == 0 || d.echo.t < e.echo || (d.echo.t == e.echo && d.stamp <= e.stamp))
			return false;
		e.echo = d.echo.t;
		e.stamp = d.stamp;
		e.rec = d.rec;
		e.told = d.told;
		e.wish = d.wish;
		if (now - d.echo.t <= timeout)
			e.asked = 0;
		return true;
	}
	// it heard x: x sent it something (a requester's address comes with it)
	bool heard_of(int32_t x) const
	{
		auto it = seen.find(x);
		return it != seen.end() && it->second.theirs.t != 0;
	}
	Stamp echo_for(int32_t x) const
	{
		auto it = seen.find(x);
		return it == seen.end() ? Stamp{} : it->second.theirs;
	}
	// Whom to ask for a value, of the candidates (the asker not among them): one that holds it by its record, else one
	// that makes it, else one not heard lately (it may hold it), else one taken as absent (asking it is how it is heard
	// again), else one whose record says it neither holds it nor makes it (it cannot, as its record stands): each kind
	// before the next, so that a candidate that says it cannot never keeps one that may from being asked. Of several
	// alike, the one at `turn`. -1: no candidate
	template <class Holds, class Makes>
	int32_t whom_to_ask(const std::vector<int32_t> &xs, uint64_t now, Holds holds, Makes makes, uint32_t turn) const
	{
		std::array<std::vector<int32_t>, 5> by;
		for (int32_t x : xs) {
			const Entry *e = fresh_entry(x, now);
			by[e ? (holds(x, *e) ? 0 : makes(x, *e) ? 1 : 4) : absent(x, now) ? 3 : 2].push_back(x);
		}
		for (const std::vector<int32_t> &c : by)
			if (!c.empty())
				return c[turn % c.size()];
		return -1;
	}
};

}	// namespace protocol
