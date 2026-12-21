// What a node has heard of the others (the spec's world w, as one node sees it). A node is heard only through its
// echo of this node's stamp: what it said is as old as the echo at most, a bound the node knows. It is believed (fresh)
// while that bound is within the timeout; absent once asked and not heard for longer, the one timeout. Neither, it
// says nothing either way: a value it may hold is not counted on, nor counted lost. What a node says before it echoes
// anything (the first this node hears of it) is kept as it said it, of an age not known, until a datagram with an echo
// comes: a hint of whom to ask, never evidence. An echo is of this endpoint's clock only in its life (Stamp): one of a
// stamp of another life is none. A datagram carries as many of the sender's lanes as fit, so what it said of each lane
// has an echo of its own.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/datagram.h"

namespace protocol {

// what one said of a lane, or a requester of its request
struct Heard {
	uint64_t echo = 0;	// the stamp of this node's that the datagram which carried it echoed (0: none)
	Stamp stamp;		// ... its own stamp in it
	Told told;
	LaneRecord rec;
};

struct Entry {
	uint64_t asked = 0;	// first asked since it was last fresh (0: not)
	uint64_t echo = 0;	// the latest of this node's stamps it echoed, its clock in its life (0: none)
	Stamp stamp;		// ... its own stamp in that datagram
	Stamp theirs;		// its latest stamp heard: echoed back to it
	Self self;
	int32_t wish = -1;
	std::vector<Heard> said;	// by lane; a requester's: one, of its request
};

class Evidence {
public:
	// nodes: how many, an endpoint from there on a requester; lanes: what a node says of
	Evidence(uint64_t timeout, int32_t nodes, int lanes) : timeout(timeout), nodes(nodes), lanes(lanes) {}
	const uint64_t timeout;
	const int32_t nodes;
	const int lanes;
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
	const Entry *fresh_entry(int32_t x, uint64_t now) const { return fresh(x, now) ? &seen.at(x) : nullptr; }
	// what x said of the lane (a requester: of its request), as fresh as fresh says of x itself (none: it is not)
	const Heard *fresh_said(int32_t x, int lane, uint64_t now) const
	{
		auto it = seen.find(x);
		return it == seen.end() ? nullptr : fresh_said(x, it->second, lane, now);
	}
	const Heard *fresh_said(int32_t x, const Entry &e, int lane, uint64_t now) const
	{
		const size_t k = x < nodes ? (size_t)lane : 0;
		return k < e.said.size() && e.said[k].echo != 0 && now - e.said[k].echo <= timeout ? &e.said[k] : nullptr;
	}
	// every node but `but` is absent or fresh: asked, each has given its answer (settled), and of the lane (settled_on)
	bool settled(int32_t but, uint64_t now) const
	{
		return all_nodes(but, now, [](int32_t, const Entry &) { return true; });
	}
	bool settled_on(int lane, int32_t but, uint64_t now) const
	{
		return all_nodes(but, now, [&](int32_t x, const Entry &e) { return fresh_said(x, e, lane, now) != nullptr; });
	}

	// x is asked now: from now it may be judged absent, unless it is fresh
	void asking(int32_t x, uint64_t now)
	{
		Entry &e = seen[x];
		if (!fresh(x, now) && e.asked == 0)
			e.asked = now;
	}
	// a datagram heard of d.from, its echo this endpoint's (own_echo): of what it says of itself, and of each lane, the
	// newest by its echo (then its own stamp) stands. True: a newer one of itself
	bool heard(const Datagram &d, uint64_t now)
	{
		Entry &e = seen[d.from];
		const bool node = d.from < nodes;
		if (e.said.empty())
			e.said.resize(node ? (size_t)lanes : 1);
		e.theirs = std::max(e.theirs, d.stamp);
		auto newer = [&](uint64_t echo, const Stamp &stamp) {	// with no echo, a hint: until one comes with one
			if (d.echo.t == 0)
				return echo == 0 && d.stamp > stamp;
			return d.echo.t > echo || (d.echo.t == echo && d.stamp > stamp);
		};
		for (const Section &s : d.sections)
			if (const size_t k = node ? s.lane : 0; k < e.said.size() && newer(e.said[k].echo, e.said[k].stamp))
				e.said[k] = Heard{ d.echo.t, d.stamp, s.told, s.rec };
		if (!newer(e.echo, e.stamp))
			return false;
		e.echo = d.echo.t;
		e.stamp = d.stamp;
		e.self = d.self;
		e.wish = d.wish;
		if (d.echo.t != 0 && now - d.echo.t <= timeout)
			e.asked = 0;
		return d.echo.t != 0;
	}
	// the coordinator a node heard (its entry e) follows is there, as far as this one can tell: it does not take it as
	// absent, or the node heard it later than it took it so (one cut off hears of it by those that are not)
	bool follows_one_there(const Entry &e, uint64_t now) const
	{
		const int32_t c = e.self.coordinator;
		return c >= 0 && (!absent(c, now) || now - e.self.coordinator_age > seen.at(c).asked + timeout);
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
	// Whom to ask for a value of the lane (-1: of no lane), of the candidates (the asker not among them): one that holds
	// it by its record, else one that makes it, else one not heard lately (it may hold it), else one taken as absent
	// (asking it is how it is heard again), else one whose record says it neither holds it nor makes it (it cannot, as its
	// record stands): each kind before the next, so that a candidate that says it cannot never keeps one that may from
	// being asked. Of several alike, the one at `turn`. -1: no candidate
	template <class Holds, class Makes>
	int32_t whom_to_ask(const std::vector<int32_t> &xs, int lane, uint64_t now, Holds holds, Makes makes, uint32_t turn) const
	{
		std::array<std::vector<int32_t>, 5> by;
		for (int32_t x : xs) {
			const Entry *e = fresh_entry(x, now);
			if (e && lane >= 0 && !fresh_said(x, *e, lane, now))
				e = nullptr;
			by[e ? (holds(x, *e) ? 0 : makes(x, *e) ? 1 : 4) : absent(x, now) ? 3 : 2].push_back(x);
		}
		for (const std::vector<int32_t> &c : by)
			if (!c.empty())
				return c[turn % c.size()];
		return -1;
	}

private:
	template <class Said> bool all_nodes(int32_t but, uint64_t now, Said said) const
	{
		auto it = seen.begin();		// in the endpoints' order, as x goes
		for (int32_t x = 0; x < nodes; x++) {
			while (it != seen.end() && it->first < x)
				++it;
			if (x == but)
				continue;
			if (it == seen.end() || it->first != x)
				return false;	// not asked yet
			const Entry &e = it->second;
			const bool is_fresh = e.echo != 0 && now - e.echo <= timeout;
			if (is_fresh ? !said(x, e) : e.asked == 0 || now - e.asked <= timeout)
				return false;
		}
		return true;
	}
};

}	// namespace protocol
