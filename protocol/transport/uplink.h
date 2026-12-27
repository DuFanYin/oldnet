// A node's uplink: the pieces it sends wait here, not on the link, and leave no faster than the link takes them, in
// three priority classes with one FIFO position per asker and value. What else the node sends (asks, records, answers)
// goes at once and only takes the link's time (sent).
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/settings.h"

namespace protocol {

// It knows pieces and the kinds of their names, nothing of requests.
//
// Invariant: the bytes queued ahead of a value (those of its class's earlier positions that have yet to leave) only
// shrink, down to zero. That is what a node reports of a value it is asked for (give, ahead; Answer::ahead), and why
// its asker stays with it.
class Uplink {
public:
	// A value's bytes, shared with whoever holds the value, not copied: a piece is cut from them as it leaves, and
	// they stay alive until their last queued piece has left, whether or not the node still holds the value.
	using Bytes = std::shared_ptr<const std::vector<char>>;

	// link: this node's own. run_most: the most pieces sent that one parity follows (Timing::run of this link; 0:
	// no parity is sent). longest: the size assumed for a value that is still being read from storage
	// (Terms::range_bytes, about the largest value there is).
	Uplink(const Timing &times, const Link &link, uint32_t run_most, uint64_t longest) : times(times), link(link), run_most(run_most), longest(longest) {}

	// A datagram of `bytes` bytes leaves at `now`: the link is busy until it has sent it.
	void sent(size_t bytes, uint64_t now)
	{
		free_at_ = std::max(free_at_, now) + times.on_link(link, bytes);
	}
	uint64_t free_at() const { return free_at_; }	// when the link has sent all it was handed

	// Node `to` asks for a value that must first be read from storage: the value gets its position now.
	void asked(int32_t to, const Ask &a, Class of, uint64_t now)
	{
		Place &p = place(to, a, of, longest, now);
		p.reads = true;
		owes(p);
	}
	// The value will not be sent to `to` after all: its position is released, unless pieces of it are still queued.
	void let_go(int32_t to, const Name &n)
	{
		const auto p = places.find({ to, n });
		if (p == places.end())
			return;
		p->second.reads = false;
		owes(p->second);
		if (p->second.waits == 0)
			go(p);
	}
	// ahead: the bytes of its class queued before what `to` asked for (0: it is next); (to, n) must have a
	// position. waiting: the same for a value that would be asked for now in class `of`.
	uint32_t ahead(int32_t to, const Name &n) const
	{
		const Place &p = places.at({ to, n });
		return ahead(line(p.of), p.turn);
	}
	uint32_t waiting(Class of) const { return ahead(line(of), line(of).next_turn); }
	// Whether what leaves next in a class is still being read from storage.
	bool reads_next(Class of) const
	{
		const Line &l = line(of);
		// the position of the first queued entry
		const uint64_t next = l.waits.empty() ? l.next_turn : l.waits.begin()->first.first;
		return std::any_of(l.owed.begin(), l.owed.lower_bound({ next, 0 }), [](const auto &kv) { return kv.second.reads; });
	}

	// Queues the pieces of the window asked, each for a datagram of its own, at the value's position in its class's
	// queue. Not queued: pieces already queued, and pieces that may still be in flight, sent less than
	// Timing::crossing before the ask arrived (at), unless the ask says they were lost (Ask::lost). An ask in
	// another class than before moves the value's position, and its queued pieces, to the end of that class's
	// queue. asker: the link to the asker. Returns the bytes of the class queued before the value (0: it is next,
	// or a piece asked for is in flight).
	uint32_t give(int32_t to, const Ask &a, const Bytes &bytes, uint64_t at, const Link &asker, Class of);

	// Sends queued pieces: class step first, then bulk, then spare, and only as far ahead of the link as two late
	// wakeups can cost (Timing::late). What is handed to the link cannot be taken back: handing over this late, a
	// piece queued a moment later in a higher class has next to nothing ahead of it, and the retry timers hold,
	// which assume next to nothing queued on either link. gone(to): true drops the piece (whom not to send to is
	// the node's decision). send(to, piece): the node sends it in a datagram and calls sent().
	//
	// A piece no step waits for is dropped, not sent, once its asker has not asked for the value for
	// Timing::said_still, counted from when the last ask was heard and not from when a piece last left: an asker
	// that lacks a value asks for it every ask_again, so this one asks no more, and takes the node for one that sends
	// it nothing (Timing::slot_void).
	template <class Gone, class Send> void drain(uint64_t now, Gone gone, Send send)
	{
		for (;;) {
			size_t c = 0;
			while (c + 1 < classes && lines[c].waits.empty())
				c++;
			Line &l = lines[c];
			if (l.waits.empty() || free_at_ >= now + 2 * times.late)
				break;
			const Key at = l.waits.begin()->first;
			const Queued q = std::move(l.waits.begin()->second);
			l.waits.erase(l.waits.begin());
			Place *p = nullptr;	// null for a parity: what it covers has left
			if (q.parity)
				l.owed.erase(at);
			else {
				queued.erase({ q.to, q.name, q.off });
				p = &places.at({ q.to, q.name });
				p->waits--;
			}
			// (or no step waits for it, and its asker has not asked for the value again for said_still: it has
			// it, or asks another node, and counts on nothing more of it from here)
			if (gone(q.to) || (c != (size_t)Class::step && !asked_still(q, now))) {
				runs.erase({ q.to, q.name });
				continue;
			}
			if (p && run_most > 0)
				run_on(q, l, at);
			send(q.to, q.parity ? parity_at(q.name, *q.bytes, q.off, q.parity) : piece_at(q.name, *q.bytes, q.off));
			if (q.parity <= 1)	// a piece, or a one-piece parity, which is the piece: when it left
				gave[{ q.to, q.name }][q.off] = free_at_;
			if (p) {
				p->gone = std::max<uint64_t>(p->gone, q.off + size_of(q));
				p->used = std::max(p->used, free_at_);
				owes(*p);
			}
		}
	}

	// When the node should next call drain: Timing::late before the link has sent what it was handed, so that it is
	// handed more before it runs dry even if the call comes that late. 0: nothing is queued; the node's next tick
	// is soon enough.
	uint64_t wanted_at() const
	{
		const auto waits = [](const Line &l) { return !l.waits.empty(); };
		return std::any_of(lines.begin(), lines.end(), waits) ? std::max(free_at_, times.late + 1) - times.late : 0;
	}

	// Forgets the pieces sent more than `after` ago (asked for again, they count as lost), and releases the
	// positions with nothing queued that were neither asked for nor sent from for Timing::said_still, by when an
	// asker that still wanted the value would have repeated its ask.
	void forget(uint64_t now, uint64_t after);

	// ---- memory budget (Node::held_most)
	// The most queued for one asker: a window's pieces (Timing::window), the parities queued for their runs (one
	// per name and one per Timing::run pieces), and the positions of the `names` names it asks for at once. The
	// window's bytes are the values', shared; they count here because a value the node no longer holds stays alive
	// while pieces of it are queued.
	static uint64_t outbox_most(const Timing &times, const Link &link, uint64_t names)
	{
		const uint64_t window = times.window(link), pieces = (window + piece_bytes - 1) / piece_bytes;
		const uint64_t runs = names + pieces / times.run(link);
		return window + pieces * queued_held + runs * (parity_held + run_held) + names * place_held;
	}
	// The most kept of what was sent: a record for each piece the link sends in a timeout, and the positions of the
	// values sent last, at least a piece each, which linger for Timing::said_still.
	static uint64_t gave_most(const Timing &times, const Link &link)
	{
		const auto pieces = [&](uint64_t in) { return (uint64_t)(link.up_mbit * 1e6 / 8 * ((double)in / 1e6) / 1e3 / (double)piece_bytes); };
		return pieces(times.timeout) * gave_held + pieces(times.said_still(link)) * place_held;
	}

private:
	// Bytes counted per entry, map overhead included: a queued piece (in its queue and in `queued`); a queued
	// parity (in its queue and in `owed`); a run in progress; a record of a piece sent; a position (in `places` and
	// in `owed`).
	static constexpr uint64_t queued_held = 112 + 80, parity_held = 112 + 80, run_held = 96, gave_held = 48, place_held = 128 + 80;
	const Timing times;
	const Link link;
	const uint32_t run_most;	// the most pieces in a run (0: no parity)
	const uint64_t longest;
	struct Queued {
		int32_t to;
		Name name;
		uint32_t off;
		Bytes bytes;
		uint8_t parity = 0;	// nonzero: not a piece but the parity of this many pieces from off
	};
	// The bytes an entry counts for in its queue (the piece of an empty value counts one byte, so that it takes a
	// turn).
	static uint32_t size_of(const Queued &q) { return std::max(piece_len((uint32_t)q.bytes->size(), q.off), 1u); }
	// The queue position of what one node asks of one value: taken at its first ask and kept until it stops asking.
	// Within a class the first asked is the first sent, value by value: a value's later windows, and what was lost
	// of it, go at its position, before values asked for later. (Queued window by window at the tail, two values
	// would alternate and each be whole as late as the other; and what was read from storage for both would go out
	// at once, leaving the link idle during the next read.) While a position has nothing to send, its next window
	// not yet asked for or its value still being read, what is behind it leaves in its stead.
	struct Place {
		Class of = Class::step;
		uint64_t turn = 0;	// order within the class: lower leaves first
		// the value's size; the end of the furthest piece sent (at first: where its asker began)
		uint64_t size = 0, gone = 0;
		uint64_t used = 0;		// when it was last asked for, or a piece of it left
		uint64_t asked = 0;		// when it was last asked for
		uint32_t waits = 0;		// its queued pieces
		bool reads = false;		// still being read from storage
	};
	std::map<std::pair<int32_t, Name>, Place> places;
	// A queue key: (the position's turn, the entry's sequence number in the class). (turn, 0) stands for the
	// position itself.
	using Key = std::pair<uint64_t, uint64_t>;
	// One class's queue. waits: the queued pieces and parities, by key. owed: the bytes yet to leave, for each
	// position (under (turn, 0)) and for each queued parity. next_turn: the next position's turn. given: the last
	// sequence number used.
	struct Line {
		std::map<Key, Queued> waits;
		struct Owed {
			uint64_t bytes = 0;
			bool reads = false;	// (Place::reads)
		};
		std::map<Key, Owed> owed;
		uint64_t next_turn = 0, given = 0;
	};
	std::array<Line, classes> lines;
	// whether the value of a queued piece or parity was asked for said_still ago or less
	bool asked_still(const Queued &q, uint64_t now) const
	{
		const auto p = places.find({ q.to, q.name });
		return p != places.end() && now <= p->second.asked + times.said_still(link);
	}
	Line &line(Class c) { return lines[(size_t)c]; }
	const Line &line(Class c) const { return lines[(size_t)c]; }
	static uint32_t ahead(const Line &l, uint64_t turn)
	{
		uint64_t b = 0;
		for (auto o = l.owed.begin(); o != l.owed.end() && o->first.first < turn; ++o)
			b += o->second.bytes;
		return (uint32_t)std::min<uint64_t>(b, UINT32_MAX - 3);
	}
	// The position of what `to` asks for: the one it has, or a new one at the end of this class's queue; a position
	// in another class moves there with its queued pieces.
	Place &place(int32_t to, const Ask &a, Class of, uint64_t size, uint64_t at);
	void owes(const Place &p)	// brings the position's entry in `owed` up to date
	{
		if (p.size > p.gone || p.reads)
			line(p.of).owed[{ p.turn, 0 }] = { p.size - std::min(p.gone, p.size), p.reads };
		else
			line(p.of).owed.erase({ p.turn, 0 });
	}
	std::map<std::pair<int32_t, Name>, Place>::iterator go(std::map<std::pair<int32_t, Name>, Place>::iterator p)
	{
		line(p->second.of).owed.erase({ p->second.turn, 0 });
		return places.erase(p);
	}
	// the sequence number of each queued piece (parities are not here)
	std::map<std::tuple<int32_t, Name, uint32_t>, uint64_t> queued;
	// A run in progress: consecutive pieces of one value sent to one node, each sent while the next is queued; from
	// `off`, `count` pieces so far. A value asked for a window at a time, the window moving on as its pieces
	// arrive, thus goes in runs as long as it flows without a stop, not one run per ask.
	struct Run {
		uint32_t off;
		uint8_t count;
	};
	std::map<std::pair<int32_t, Name>, Run> runs;
	// A piece leaves from key `at`: it extends the run in progress or begins one. The run ends with it at run_most
	// pieces, or when the piece after it is not queued. Its parity is then queued behind what is queued of the
	// value; in class step, behind everything queued in the class: each of those is awaited by some step now, and a
	// parity only repairs a possible loss. A queued parity keeps the value's bytes alive: it is made of them when
	// it leaves.
	void run_on(const Queued &q, Line &l, const Key &at);
	uint64_t free_at_ = 0;
	// The pieces sent, kept for a timeout: by asker and value, by offset, when each left the link as the node paces
	// it (free_at once it was sent). A piece asked for again less than Timing::crossing after it left crossed the
	// ask in flight and is not sent again; asked for later than that, it was lost. Judged by time alone: a piece's
	// datagram has no stamp an ask could echo.
	std::map<std::pair<int32_t, Name>, std::map<uint32_t, uint64_t>> gave;
	static bool on_its_way(const std::map<uint32_t, uint64_t> &of, uint32_t off, uint64_t at, uint64_t crossing)
	{
		const auto s = of.find(off);
		return s != of.end() && at < s->second + crossing;
	}
};

}	// namespace protocol
