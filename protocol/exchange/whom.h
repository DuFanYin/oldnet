// Of whom a value a node lacks is asked now: by what the others say of it (Holders), by where its ask was left and by
// which of them this turn is through with. Functions of what they read; the ask's own state is the fetch's (Asked).
#pragma once
#include <cstdint>
#include <optional>

#include "protocol/evidence/placement.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/slots.h"

namespace protocol {

// Of whom it is asked: one that gives it (who_gives), else one that is to make it (left_with), else the next by name
// (Holders::next).
struct Whom {
	int32_t x = -1;		// the node (-1: none to ask now, or in this turn any more)
	bool taken = false;	// ... gives it: it holds it
	// it is to make it, and the ask is left with it: what it is to the value (no: it is not)
	Maker maker = Maker::no;
	// Set when it was looked for by name: how far the turn came (Asked::named, once this result is acted on). over:
	// no one was left in the turn, which is to begin again. waits: it is asked of no one for want of a slot.
	std::optional<Placement::Turn> named = {};
	bool over = false, waits = false;
	Whom() = default;
	Whom(int32_t x, bool taken = false, Maker maker = Maker::no) : x(x), taken(taken), maker(maker) {}
	Whom(const Holders::Next &n) : x(n.x), named(n.named), over(n.over), waits(n.waits) {}
	bool operator==(const Whom &) const = default;
};

// One that holds the value, and that this turn is not through with (Asked::passed): by its own word or by a piece that
// came of it (Asked::from), if it is the one asked, so that a value comes of one node while that one gives; else one whose
// record says so, a fact: the one asked last, else the asker's counterpart, else another (Holders::holder); else that
// node of its word. What the hint said it holds is asked of that one alone (Want::said). What takes a slot is asked of a
// node that has one, or while one is free.
Whom who_gives(const Holders &holders, const Want &w, const Asked &a, const Slots &slots, uint64_t now);

// ---- asks kept: the node that is to make a value
Whom left_with(const Holders &holders, const Want &w, const Asked &a, uint64_t now);
Maker to_make(const Holders &holders, int32_t x, const Name &n, const Asked &a, uint64_t now);

}	// namespace protocol
