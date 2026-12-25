// One settling's asks, and the pieces that come of them. Each value an owner lacks and has not asked for lately is
// asked of one node, a window at a time (ask: of whom is Sources'); the asks to a node go together in its datagrams,
// one sent as it is full and the others as the settling's asks end (send). A piece that comes is put where it is
// missing, and its value given to its owner once whole (take_piece). It knows the names, the windows and the datagrams, not
// why a value is wanted nor how its candidates came to be.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/evidence/evidence.h"
#include "protocol/evidence/sender.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/owner.h"
#include "protocol/exchange/sources.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// A piece of a value owner o asked for, come of node `from` in that life of its: false, not one, or it came before. Its value whole, it is
// the owner's (Owner::put). settles: set if there is anything to settle for: the value came whole, or the window
// asked of it came half and is to be asked on now; a piece more of a value not whole is nothing else the node decides
// by. last_window_once: Settings::last_window_once
bool take_piece(Owner &o, const Piece &p, int32_t from, const Life &life, uint64_t now, bool last_window_once, bool &settles);

// What one settling asks: the datagrams, by the node asked. And of the asks that wait at a node that is to make the
// value (Settings::asked_once): those said to it now; those that wait there with nothing new to say, which go with
// whatever is said to that node, so that a datagram which says an ask to a maker names all that waits there (to be
// made: a value of which a piece came waits no more, and is asked for by its pieces); the nodes whose asks took more
// than one datagram (no one of them names all)
class Asking {
public:
	Asking(const Sources &src, Sender &sender, Evidence &ev) : src(src), sender(sender), ev(ev) {}
	// ws: what the owner wants, in the order it asks for it; same: ws is what it last asked for (Fetch::listed)
	void ask(Owner &owner, const std::vector<Want> &ws, bool same);
	void send();	// what was not sent as it was asked, with what else waits at the makers asked

private:
	const Sources &src;
	Sender &sender;
	Evidence &ev;
	struct Of {
		Fetch *fetch;
		int lane;	// (-1: of no lane)
	};
	std::map<int32_t, Datagram> out;
	std::vector<std::pair<int32_t, Asked *>> said;
	std::vector<Of> asking;			// what was asked for this time, in that order
	std::set<const Asked *> windows;	// the asks said this time by their windows: those do not go again with what waits
	std::set<int32_t> split;
	Datagram &datagram(int32_t x, int lane);
	void waiting();
};

}	// namespace protocol
