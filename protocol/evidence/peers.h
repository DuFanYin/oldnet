// What a node knows of the others. Owns the evidence, the hearsay, the placement and the roster, and the turn in which
// the node meets every other node so that the rosters converge; says which nodes' evidence changed since the node last
// settled. It knows nothing of values or of a request's run: what a node said of its lane is kept as it was said.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/evidence/evidence.h"
#include "protocol/evidence/hearsay.h"
#include "protocol/evidence/placement.h"
#include "protocol/evidence/roster.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace protocol {

class Peers {
public:
	// changed: where the nodes whose evidence changed are appended (Changes::peers)
	Peers(const Env &env, std::vector<int32_t> &changed)
		: ev(env.times, env.terms.link, env.layout.N), hearsay(env.times, env.terms.link, env.layout.N), placement(env.graph), roster(env, placement), changed(changed),
		  env(env), requesters_heard(env.terms.requesters_heard), again(env.times.ask_again(env.terms.link)), stride(stride_of(env.id, env.layout.N))
	{
	}
	Evidence ev;
	Hearsay hearsay;	// fed each datagram that Evidence hears (hear)
	Placement placement;	// written by Roster when it puts an entry, by take_changed when a node is gone or back
	Roster roster;		// who is where: whom to ask, and no evidence of anything

	// ---- the process
	// begins: it starts at t, in this life. wiped, wiped_by_an_entry: its storage was wiped and the others heard a
	// process before it with its incarnation or a later one, as a datagram's echo shows, or a roster entry another
	// node keeps of this node; ev.life has the incarnation after from then. list_own: its own roster entry, in the
	// life it is in.
	void begins(uint64_t t, const Life &life) { ev.begins(t, life); }
	bool wiped(const Datagram &d) { return ev.wiped(d); }
	bool wiped_by_an_entry()
	{
		const std::optional<Life> &other = roster.other_life();
		return other && ev.outlived(*other);
	}
	bool list_own(int32_t shard, const OffLayout &storage, const std::vector<int32_t> &holds) { return roster.own(ev.life, shard, storage, holds); }
	template <class Ask> void repeat_unanswered_asks(uint64_t now, Ask ask) { ev.repeat_unanswered_asks(now, ask); }
	// ---- what comes in
	// A datagram from another endpoint is heard: what it says of itself and of its lane replaces what it said
	// before, its roster entries are taken (back: a datagram should go back to it now, for the roster), and the
	// nodes whose evidence changed are appended to `changed`. Where it shows that the network was cut, the absences
	// the cut may have had a part in are voided (Evidence::forget_absences).
	void hear(const Datagram &d, uint64_t now, bool &back);
	void period(uint64_t now);	// once per poll period: the requesters not heard for a timeout are forgotten
	// ---- what goes out
	// tell: the roster entries for a datagram to endpoint `to`, within `room` bytes. sent: a datagram goes to it,
	// with this node's stamp from here on (Evidence::stamps; returned: its time); one that asks is recorded as an
	// ask, and its entries as told.
	std::vector<Listing> tell(int32_t to, size_t room, uint64_t now) { return roster.tell(to, room, now, ev.answering_entry(to, now) != nullptr); }
	uint64_t sent(int32_t to, Datagram &d, uint64_t now)
	{
		d.stamp = ev.stamps(now);
		if (d.asking)
			ev.asking(to, d.stamp.t);
		if (!d.entries.empty())
			roster.told(to, d.stamp.t, now);
		return d.stamp.t;
	}
	// what waits for endpoint `to` is not sent: a node that is gone, a requester that is absent
	bool gone(int32_t to, uint64_t now) const { return env.layout.is_node(to) ? hearsay.gone(to, now) : ev.absent(to, now); }
	// ---- meeting every other node in turn
	// A roster change reaches whoever speaks with a node that has it, and how long ago each node was alive reaches
	// whoever is told it (Datagram::ago). So that both reach every node, whoever is present, a node meets one other
	// node per meeting period, in an order of its own that has every other node, the gone ones too: a node that is
	// back, or was never away but for a cut of the network, is found by being asked and by nothing else.
	//
	// A meeting is three datagrams: this node asks; the other answers, with its ago column; this node answers that
	// with its own. So each column comes with an echo of what its receiver said a moment before, and serves both.
	// While the node asked last has not answered for as long as an answer takes, the next is asked at once, not a
	// period later.
	//
	// meet: the node to ask now (-1: none); period: a meeting period has begun. met_by: the stamp of the datagram
	// that asked it.
	int32_t meet(uint64_t now, bool period);
	void met_by(uint64_t stamp) { met_stamp = stamp; }
	// Whether d is the first answer of the node being met: this node's ago column should go back to it, and the
	// meeting is over.
	bool met_answers(const Datagram &d)
	{
		if (met < 0 || d.from != met || d.ago.empty() || d.echo.t < met_stamp)
			return false;
		met = -1;
		return true;
	}

	static uint64_t held_most(const Layout &layout, const Terms &t) { return Evidence::held_most(layout, t) + Hearsay::held_most(layout) + Roster::held_most(layout, t); }
	// ---- what changed
	// The nodes whose evidence changed since the node last settled, by what they said or because absences were
	// voided.
	std::vector<int32_t> &changed;
	// Takes them, with the nodes whose fresh, quiet or absent changed by time alone (Evidence::turned) and those
	// that came to be gone, or gone no more (Hearsay::went). Placement::gone is updated for the latter, and the
	// pairing goes by it: a node not known alive for a timeout is not present, whoever heard it last.
	std::vector<int32_t> take_changed(uint64_t now)
	{
		std::vector<int32_t> heard = std::exchange(changed, {});
		for (int32_t x : ev.turned(now))
			heard.push_back(x);
		for (int32_t x : hearsay.went(now))
			if (x != env.id) {
				placement.gone(x, hearsay.taken_gone(x));
				heard.push_back(x);
			}
		return heard;
	}

private:
	const Env &env;
	const int requesters_heard;
	// The node's order through the other nodes: from the one after it, in steps of a stride of its own that is
	// coprime to their number, so that as many meeting periods as there are other nodes take it to each of them
	// once. Another node has another stride: who meets whom is as good as random, and what one node has reaches all
	// in a few times the logarithm of their number of periods, not in its square root (with every node one step on
	// each period, news would travel only a period's step farther each time).
	static uint32_t stride_of(int32_t id, int32_t nodes);
	const uint64_t again;		// the time an answer takes (Timing::ask_again)
	const uint32_t stride;
	uint32_t meet_turn = 0;
	int32_t met = -1;		// the node asked last in that turn (-1: none, or it answered)
	uint64_t met_at = 0, met_stamp = 0;	// when it was asked, and the stamp of the datagram that asked it
};

}	// namespace protocol
