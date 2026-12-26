// One settling's asks, and the pieces that come of them. Each value an owner lacks and has not asked for lately is
// asked of one node, a window at a time (ask: of whom is Sources'); the asks to a node go together in its datagrams,
// one sent as it is full and the others as the settling's asks end (send). A piece that comes is put where it is
// missing, and its value given to its owner once whole (take_piece). It knows the names, the windows and the datagrams, not
// why a value is wanted nor how its candidates came to be.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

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

// What one settling asks: the datagrams, by the node asked
class Asking {
public:
	Asking(const Sources &src, Sender &sender) : src(src), sender(sender) {}
	// for what it said it wants (Owner::say_wants); heard: the nodes of which what is heard is other than when it last asked
	void ask(Owner &owner, const std::vector<int32_t> &heard);
	// the place of which of several alike `w` is asked: the asker's (Sources::place), and for what is asked several at
	// once of the same nodes, a value of each step or each range of one whole, that one's number on from it
	static uint32_t turn_of(const Want &w, uint32_t place) { return w.peer || in_storage(w.name) ? place + (uint32_t)w.name.step : place; }
	void send();	// what was not sent as it was asked

private:
	const Sources &src;
	Sender &sender;
	std::map<int32_t, Datagram> out;
	Datagram &datagram(int32_t x);
};

}	// namespace protocol
