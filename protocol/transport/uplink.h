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
// stop, not one to each ask. Once the last of a run leaves, the run's parity waits behind what waits then. Who takes
// them and misses one of a run makes it of the others: a loss costs that wait, not an ask again. Of one piece the
// parity is the piece: a value of one piece goes twice.
//
// What waits is in lines, one a class (Class): the pieces a step waits for go first, so that no step waits behind a
// snapshot or a shard's weights on their way to a node (a checkpoint's copy, a KV cache taken); those go when none
// waits, and are handed to the link only as it comes free, so that a step's piece given a moment later has next to none
// of them before it (drain, wanted_at). Last, when nothing else waits and as the link comes free all the same, what is
// only one more copy for its asker.
//
// Within a line the first asked is the first given. A place in it is the bytes given to the line before it, and stays:
// what is asked later is behind. So what waits before a value of its own class only goes down, and comes to nothing:
// that is what a node says of a value it is asked for (give, ahead; Answer), and by which its asker stays with it. What
// a node is asked for and has yet to read of its storage has its place from when it was asked (keep), and is given
// there; while it is not there yet, what is behind it leaves in its stead.
//
// It knows the pieces and their names' kinds, nothing of the requests: whom a piece is not sent to (one absent) and what
// a datagram carries beside it are the node's (drain's absent and send).
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/settings.h"

namespace protocol {

class Uplink {
public:
	using Bytes = std::shared_ptr<const std::vector<char>>;	// a value's, shared with who holds it

	// its own link's condition, and whether the pieces given are followed by their parity
	Uplink(const Timing &times, const Link &link, bool parity) : times(times), link(link), run_most(parity ? times.run(link) : 0) {}

	// a datagram of this many bytes leaves at `now`: the link is taken until it has sent it
	void sent(size_t bytes, uint64_t now)
	{
		free_at_ = std::max(free_at_, now) + times.on_link(link, bytes);
	}
	uint64_t free_at() const { return free_at_; }	// when it has sent all it was given

	// A place kept in a class's line for what a node asked of a value still to be read: as long as the window asked, the
	// most it is given at once. What is given in it (give) takes of it, run of pieces after run; what is left of it is
	// let go of, once (let_go)
	struct Place {
		Class of = Class::step;
		uint64_t at = 0;	// the bytes given to the line before it
		uint32_t bytes = 0;
		uint64_t kept_at = 0;	// ... as it was kept
	};
	Place keep(Class of, const Link &asker)
	{
		Line &l = line(of);
		const Place p{ of, l.given, pieces_of(times.window(asker)) * piece_bytes, l.given };
		l.given += p.bytes;
		l.places.insert(p.kept_at);
		return p;
	}
	void let_go(const Place &p) { line(p.of).places.erase(p.kept_at); }
	// The bytes of its class that are to leave before what is given at a place (0: it is its turn), at most: what was kept
	// and not used of a place before it is counted until its turn is over. And before what would be given at the end of a
	// class's line now
	uint32_t ahead(const Place &p) const { return ahead(p.of, p.at); }
	uint32_t waiting(Class of) const { return ahead(of, line(of).given); }
	// what is next to leave of a class is what a place is kept for: it is still to be read
	bool reads_next(Class of) const
	{
		const Line &l = line(of);
		return !l.places.empty() && (l.waits.empty() || *l.places.begin() < l.waits.begin()->first);
	}

	// The pieces of the window asked, of a value of these bytes, each to go in a datagram of its own, at the end of its
	// class's line, or at the place kept for them: but those waiting already, and those that may be on their way, sent
	// after the latest the asker heard (echo) and less than two trips before the ask came (at: it crossed them; one asked
	// later than that was lost). A piece that left in a datagram with no stamp (of a class no step waits for) may be
	// on its way for as long, whatever the asker heard since. One that waits in a lower class's line, asked for as of
	// this one now, goes to the end of this one's. asker: the condition of the link to it. Returns the bytes of the class
	// that are to leave before the first of the pieces (0: it leaves next, or is on its way)
	uint32_t give(int32_t to, const Ask &a, const Bytes &bytes, uint64_t echo, uint64_t at, const Link &asker, Class of, Place *kept = nullptr);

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
			const Queued q = std::move(l.waits.begin()->second);
			l.waits.erase(l.waits.begin());
			if (!q.parity)
				queued.erase({ q.to, q.name, q.off });
			if (absent(q.to)) {
				runs.erase({ q.to, q.name });
				continue;
			}
			if (!q.parity && run_most > 0)
				run_on(q, l);
			const uint64_t stamp = send(q.to, q.parity ? parity_at(q.name, *q.bytes, q.off, q.parity) : piece_at(q.name, *q.bytes, q.off), bulk);
			if (q.parity <= 1)	// a piece, or all of one (its parity): it left then
				gave[{ q.to, q.name }][q.off] = Gave{ stamp, free_at_ };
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

	// what left this long ago is forgotten: asked again, it was lost
	void forget(uint64_t now, uint64_t after);

	// ---- what it holds at most, as a node's budget counts it (Node::held_most)
	// What waits here of one asker: a window's pieces (Timing::window), and the parities that wait of their runs, one of
	// each of the `names` names it waits for at once and of every Timing::run pieces. The window's bytes are the
	// values', shared, not the pieces' own: they are held here still for the values the node no longer holds while
	// pieces of them wait
	static uint64_t outbox_most(const Timing &times, const Link &link, uint64_t names)
	{
		const uint64_t window = times.window(link), pieces = (window + piece_bytes - 1) / piece_bytes;
		const uint64_t runs = names + pieces / times.run(link);
		return window + pieces * queued_held + runs * (parity_held + run_held);
	}
	// the pieces its link gives in a timeout, each kept that long (gave)
	static uint64_t gave_most(const Timing &times, const Link &link)
	{
		const double pieces = link.up_mbit * 1e6 / 8 * ((double)times.timeout / 1e6) / 1e3 / (double)piece_bytes;
		return (uint64_t)pieces * gave_held;
	}

private:
	// What each costs (outbox_most, gave_most). A piece waiting for the link up (Line::waits: its place, whom for, its
	// name and offset, its value's bytes shared, in a map; and in the map of those queued, where it waits). A run's parity
	// that waits: its entry in the line. A run under way, of each name an asker waits for (runs: a map's). A piece given,
	// kept for a timeout (gave: its offset, its stamp and when it left, in a map)
	static constexpr uint64_t queued_held = 112 + 96, parity_held = 112, run_held = 96, gave_held = 64;
	const Timing times;
	const Link link;
	const uint32_t run_most;	// the pieces of a run at most (0: no parity)
	struct Queued {
		int32_t to;
		Name name;	// the piece: of this value, from this offset, of these bytes
		uint32_t off;
		Bytes bytes;
		uint8_t parity = 0;	// no piece but the parity of this many pieces from off
	};
	// what one takes of its line: its bytes (one of an empty value, a byte: no two have one place)
	static uint32_t size_of(const Queued &q) { return std::max(piece_len((uint32_t)q.bytes->size(), q.off), 1u); }
	// A class's line: what waits, by its place; the places kept for what is still to be read (Place::kept_at); and the
	// bytes given to it so far, those kept among them. Its front, the first of those that wait and those kept, only goes on
	struct Line {
		std::map<uint64_t, Queued> waits;
		std::set<uint64_t> places;
		uint64_t given = 0;
		uint64_t front() const { return std::min(waits.empty() ? given : waits.begin()->first, places.empty() ? given : *places.begin()); }
	};
	std::array<Line, classes> lines;
	Line &line(Class c) { return lines[(size_t)c]; }
	const Line &line(Class c) const { return lines[(size_t)c]; }
	uint32_t ahead(Class c, uint64_t at) const { return (uint32_t)std::min<uint64_t>(at - std::min(at, line(c).front()), UINT32_MAX - 3); }
	static uint64_t put(Line &l, Queued &&q)	// at its end: its place
	{
		const uint64_t at = l.given;
		l.given += size_of(q);
		l.waits.emplace(at, std::move(q));
		return at;
	}
	// where a piece waits (no parity): in which line, at which place
	struct Where {
		Class of = Class::step;
		uint64_t at = 0;
	};
	std::map<std::tuple<int32_t, Name, uint32_t>, Where> queued;
	// The run under way of a value's pieces leaving for a node: from its first piece, so many left. A piece that leaves
	// while the one after it in the value waits is followed by that one in its run
	struct Run {
		uint32_t off;
		uint8_t count;
	};
	std::map<std::pair<int32_t, Name>, Run> runs;
	// a piece leaves: it goes on the run under way or begins one; the run ends with it at run_most, or when the piece
	// after it does not wait, and its parity is put at the end of the piece's line
	void run_on(const Queued &q, Line &l);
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
