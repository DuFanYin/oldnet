// A node's link up (Link::up_mbit): the pieces it gives leave in the order given, no faster than the link takes them,
// so that they wait here and not on the link; a piece given again while it waits keeps its place. What else the node
// sends (asks, records, an answer with no piece) goes at once, and takes the link's time all the same (sent).
//
// What waits is which piece of which value for whom, with the value's bytes shared, not copied (Values::share): a
// piece's bytes are taken of them as it leaves, and they are there until the last piece of them left, whether the node
// holds the value still or not.
//
// The pieces given are followed by their parity (Switches::parity; Piece::parity): a value's pieces that leave for one
// node one after another in the value, each while the next waits, are a run, of so many at most (Timing::run): a value
// asked for a window at a time, the window moved on as its pieces come, goes in runs as long as it goes without a
// stop, not one to each ask. Once the last of a run leaves, the run's parity waits at the value's place, as what is left
// of it does: the value is whole with it, and its bytes, which the parity is made of, go with it. But a step's waits
// behind all that waits then for a step: each of those is what some node's step waits for now, and a parity only what one
// may have lost. Who takes them and misses one of a run makes it of the others: a loss costs that wait, not an ask again.
// Of one piece the parity is the piece: a value of one piece goes twice.
//
// What waits is in lines, one a class (Class): the pieces a step waits for go first, so that no step waits behind a
// shard's weights on their way to a node; those go when none
// waits, and are handed to the link only as it comes free, so that a step's piece given a moment later has next to none
// of them before it (drain, wanted_at). Last, when nothing else waits and as the link comes free all the same, what is
// only one more copy for its asker.
//
// Within a line the first asked is the first given, value by value: what one node asks of a value has one place there
// (Place), from the first it asks for it until it asks for it no more. The value's later windows are given at that place,
// and what was lost of it, before what was asked for later. Given window by window at the line's end, two values would
// go a window of each in turn: the first is whole when the second is, for nothing; and what was read for the two goes
// from memory at one time, so that the link has nothing to send while the next is read. While a place has nothing to
// send, its next window not asked for yet or the value still to be read of the storage (asked), what is behind it leaves
// in its stead.
//
// So what waits before a value, the bytes of its class's values before it that have yet to leave, only goes down, and
// comes to nothing: that is what a node says of a value it is asked for (give, ahead; Answer), and by which its asker
// stays with it.
//
// It knows the pieces and their names' kinds, nothing of the requests: whom a piece is not sent to (one absent) and what
// a datagram carries beside it are the node's (drain's absent and send).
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

class Uplink {
public:
	using Bytes = std::shared_ptr<const std::vector<char>>;	// a value's, shared with who holds it

	// its own link's condition; whether the pieces given are followed by their parity; the bytes a value still to be read
	// is taken to have (Terms::range_bytes, about the longest there is but a checkpoint)
	Uplink(const Timing &times, const Link &link, bool parity, uint64_t longest) : times(times), link(link), run_most(parity ? times.run(link) : 0), longest(longest) {}

	// a datagram of this many bytes leaves at `now`: the link is taken until it has sent it
	void sent(size_t bytes, uint64_t now)
	{
		free_at_ = std::max(free_at_, now) + times.on_link(link, bytes);
	}
	uint64_t free_at() const { return free_at_; }	// when it has sent all it was given

	// Node `to` asks for a value that is still to be read of the storage: it has its place from now
	void asked(int32_t to, const Ask &a, Class of, uint64_t now)
	{
		Place &p = place(to, a, of, longest, now);
		p.reads = true;
		owes(p);
	}
	// ... it is not to be given it: its place goes (but with pieces of it that wait still)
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
	// The bytes that are to leave before what a node asked for, of its class (0: it is its turn): of each value before it,
	// what has yet to leave. And before what would be asked for now of a class
	uint32_t ahead(int32_t to, const Name &n) const
	{
		const Place &p = places.at({ to, n });
		return ahead(line(p.of), p.turn);
	}
	uint32_t waiting(Class of) const { return ahead(line(of), line(of).next_turn); }
	// what is next to leave of a class is still to be read
	bool reads_next(Class of) const
	{
		const Line &l = line(of);
		const uint64_t next = l.waits.empty() ? l.next_turn : l.waits.begin()->first.first;	// (the place of the first piece that waits)
		return std::any_of(l.owed.begin(), l.owed.lower_bound({ next, 0 }), [](const auto &kv) { return kv.second.reads; });
	}

	// The pieces of the window asked, of a value of these bytes, each to go in a datagram of its own, at the value's place
	// in its class's line: but those waiting already, and those that may be on their way, sent after the latest the asker
	// heard (echo) and less than two trips before the ask came (at: it crossed them; one asked later than that was lost).
	// A piece that left in a datagram with no stamp (of a class no step waits for) may be on its way for as long, whatever
	// the asker heard since. A value asked for as of another class now has its place at the end of that one's line, and
	// what waits of it goes there. asker: the condition of the link to it. Returns the bytes of the class that are to
	// leave before the value's (0: it is its turn, or a piece asked for is on its way)
	uint32_t give(int32_t to, const Ask &a, const Bytes &bytes, uint64_t echo, uint64_t at, const Link &asker, Class of);

	// The pieces that wait. Those a step waits for, as many as the link takes by the next tick (a datagram's worth
	// ahead): the node is called again by then. Those no step waits for, when none of those waits, and then
	// one more copy's, only as far ahead of the link as the call asked for them may come late twice over (wanted_at):
	// what was handed to the link is not taken back, and a step's piece given next leaves behind all of it. absent(to):
	// the piece is dropped; send(to, piece, bulk): the node sends it in a datagram (sent) and gives that one's stamp (0:
	// it carries none), bulk saying it is of those that go when none a step waits for does
	template <class Absent, class Send> void drain(uint64_t now, uint64_t tick, Absent absent, Send send)
	{
		for (;;) {
			size_t c = 0;
			while (c + 1 < classes && lines[c].waits.empty())
				c++;
			const bool bulk = c != (size_t)Class::step;
			Line &l = lines[c];
			if (l.waits.empty() || free_at_ >= now + (bulk ? 2 * times.late : tick))
				break;
			const Key at = l.waits.begin()->first;
			const Queued q = std::move(l.waits.begin()->second);
			l.waits.erase(l.waits.begin());
			Place *p = nullptr;	// (a parity has none: it is of what left)
			if (q.parity)
				l.owed.erase(at);
			else {
				queued.erase({ q.to, q.name, q.off });
				p = &places.at({ q.to, q.name });
				p->waits--;
			}
			if (absent(q.to)) {
				runs.erase({ q.to, q.name });
				continue;
			}
			if (p && run_most > 0)
				run_on(q, l, at);
			const uint64_t stamp = send(q.to, q.parity ? parity_at(q.name, *q.bytes, q.off, q.parity) : piece_at(q.name, *q.bytes, q.off), bulk);
			if (q.parity <= 1)	// a piece, or all of one (its parity): it left then
				gave[{ q.to, q.name }][q.off] = Gave{ stamp, free_at_ };
			if (p) {
				p->gone = std::max<uint64_t>(p->gone, q.off + size_of(q));
				p->used = std::max(p->used, free_at_);
				owes(*p);
			}
		}
	}

	// When the node is to be called next for what waits here (drain): with pieces no step waits for
	// waiting (or one more copy's) and none a step waits for, as late (Timing::late) before the link has sent what it was
	// given, so that it is given more before it stands still though the call comes that late. 0: not before the node's
	// next tick (nothing waits; or a step's pieces do, which went as far ahead as that)
	uint64_t wanted_at() const
	{
		const auto waits = [](const Line &l) { return !l.waits.empty(); };
		return !waits(line(Class::step)) && std::any_of(lines.begin(), lines.end(), waits) ? std::max(free_at_, times.late + 1) - times.late : 0;
	}

	// What left this long ago is forgotten: asked again, it was lost. And the place of a value goes of which no piece waits
	// or left for as long as an ask is not said again by one that wants it still (Timing::said_still), nor was it asked for
	void forget(uint64_t now, uint64_t after);

	// ---- what it holds at most, as a node's budget counts it (Node::held_most)
	// What waits here of one asker: a window's pieces (Timing::window), and the parities that wait of their runs, one of
	// each of the `names` names it waits for at once and of every Timing::run pieces; and the places of those names. The
	// window's bytes are the values', shared, not the pieces' own: they are held here still for the values the node no
	// longer holds while pieces of them wait
	static uint64_t outbox_most(const Timing &times, const Link &link, uint64_t names)
	{
		const uint64_t window = times.window(link), pieces = (window + piece_bytes - 1) / piece_bytes;
		const uint64_t runs = names + pieces / times.run(link);
		return window + pieces * queued_held + runs * (parity_held + run_held) + names * place_held;
	}
	// the pieces its link gives in a timeout, each kept that long (gave); and the places of the values given last, each a
	// piece's at least, which stay a while after (forget)
	static uint64_t gave_most(const Timing &times, const Link &link)
	{
		const auto pieces = [&](uint64_t in) { return (uint64_t)(link.up_mbit * 1e6 / 8 * ((double)in / 1e6) / 1e3 / (double)piece_bytes); };
		return pieces(times.timeout) * gave_held + pieces(times.said_still(link)) * place_held;
	}

private:
	// What each costs (outbox_most, gave_most). A piece waiting for the link up (Line::waits: its place, whom for, its
	// name and offset, its value's bytes shared, in a map; and in the map of those queued, where it waits). A run's parity
	// that waits: its entry in the line, and its bytes there (Line::owed). A run under way, of each name an asker waits for
	// (runs: a map's). A piece given, kept for a timeout (gave: its offset, its stamp and when it left, in a map). A value's
	// place (places), and its bytes in the line
	static constexpr uint64_t queued_held = 112 + 80, parity_held = 112 + 80, run_held = 96, gave_held = 64, place_held = 112 + 80;
	const Timing times;
	const Link link;
	const uint32_t run_most;	// the pieces of a run at most (0: no parity)
	const uint64_t longest;
	struct Queued {
		int32_t to;
		Name name;	// the piece: of this value, from this offset, of these bytes
		uint32_t off;
		Bytes bytes;
		uint8_t parity = 0;	// no piece but the parity of this many pieces from off
	};
	// what one takes of its line: its bytes (one of an empty value, a byte: it takes its turn)
	static uint32_t size_of(const Queued &q) { return std::max(piece_len((uint32_t)q.bytes->size(), q.off), 1u); }
	// The place of what a node asks of a value, in its class's line: the first asked for before the others (turn)
	struct Place {
		Class of = Class::step;
		uint64_t turn = 0;
		uint64_t size = 0, gone = 0;	// the value's bytes, and those of it up to the furthest that left (or that its asker had as it first asked)
		uint64_t used = 0;		// when it was asked for last, or a piece of it left
		uint32_t waits = 0;		// the pieces of it that wait
		bool reads = false;		// it is still to be read
	};
	std::map<std::pair<int32_t, Name>, Place> places;
	// Where something waits in a line: at which place, and of what waits there after how much given to the line before it
	// (0: the place itself)
	using Key = std::pair<uint64_t, uint64_t>;
	// A class's line: what waits, place by place; what is still to leave, of each place (its own key) and of each parity
	// that waits; the places taken in it so far, and what was given to it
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
	Line &line(Class c) { return lines[(size_t)c]; }
	const Line &line(Class c) const { return lines[(size_t)c]; }
	static uint32_t ahead(const Line &l, uint64_t turn)
	{
		uint64_t b = 0;
		for (auto o = l.owed.begin(); o != l.owed.end() && o->first.first < turn; ++o)
			b += o->second.bytes;
		return (uint32_t)std::min<uint64_t>(b, UINT32_MAX - 3);
	}
	// the place of what `to` asks for: the one it has; or one at the end of this class's line, with what waits of it
	Place &place(int32_t to, const Ask &a, Class of, uint64_t size, uint64_t at);
	void owes(const Place &p)	// what is still to leave at it, in its line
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
	std::map<std::tuple<int32_t, Name, uint32_t>, uint64_t> queued;	// where a piece waits (no parity) at its value's place
	// The run under way of a value's pieces leaving for a node: from its first piece, so many left. A piece that leaves
	// while the one after it in the value waits is followed by that one in its run
	struct Run {
		uint32_t off;
		uint8_t count;
	};
	std::map<std::pair<int32_t, Name>, Run> runs;
	// a piece leaves from its place in the line (at): it goes on the run under way or begins one; the run ends with it at
	// run_most, or when the piece after it does not wait, and its parity is put behind what waits of the value now (a
	// step's behind what waits in the line)
	void run_on(const Queued &q, Line &l, const Key &at);
	uint64_t free_at_ = 0;
	// the pieces that left, for a timeout: by asker and value, by offset, the stamp of the datagram and when it left the
	// link as the node paces it (free_at once it was sent). A piece asked again by one whose ask echoes an earlier stamp,
	// less than two trips after it left, crossed the ask and is not given again; one asked by an ask that echoes it or a
	// later, or later than that, was lost. stamp 0: the datagram carried none, and the piece is on its way those two trips
	struct Gave {
		uint64_t stamp, left;
	};
	std::map<std::pair<int32_t, Name>, std::map<uint32_t, Gave>> gave;
	static bool on_its_way(const std::map<uint32_t, Gave> &of, uint32_t off, uint64_t echo, uint64_t at, uint64_t crossing)
	{
		const auto s = of.find(off);
		return s != of.end() && (s->second.stamp == 0 || s->second.stamp > echo) && at < s->second.left + crossing;
	}
};

}	// namespace protocol
