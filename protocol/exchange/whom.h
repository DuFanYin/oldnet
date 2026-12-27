// Of whom a value a node lacks is asked now: by what is heard of its candidates (candidates.h), by where its ask was
// left and by which of them this turn is through with. Functions of what they read; the ask's own state is the
// fetch's (Asked).
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/evidence/choice.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/placement.h"
#include "protocol/exchange/candidates.h"
#include "protocol/exchange/far.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/slots.h"

namespace protocol {

// The next of a want's candidates by name, continuing the ask's turn (Asked::named): the hint first (for the request
// itself: a node heard to say it has it; else its requester), then from where the asker's turn begins. A node that does
// not answer is passed over until an ask of it is due (at most skipped_most of them at a time); so are `but`, the nodes
// listed on shard `but_on`, and its counterpart if it did not answer (Asked::own_silent). named: how far the turn came,
// for the caller to keep; over: no candidate was left. A node that has no slot, none being free (slots), is not passed
// over: the turn waits before it (waits), and no one is asked, until it has one. Passing it would bring the turn round
// to the nodes that hold the slots, whose slots would then never be free.
constexpr int skipped_most = 8;
struct ByName {
	int32_t x = -1;		// the node (-1: none to ask now)
	Placement::Turn named;
	bool over = false;
	bool waits = false;	// the next of them has no slot: none is asked until it has
};
ByName by_name(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, const Want &w, const Asked &a, uint32_t turn,
	       int32_t but = -1, int32_t but_on = -1, const Slots *slots = nullptr);

// Of whom a value it lacks is asked now (whom): one that gives it, else one that is to make it, else the next by name.
// turn: which of several alike, by the asker's place (place); far: how far each node's log of the request is
struct Whom {
	int32_t x = -1;		// the node (-1: none to ask now, or in this turn any more)
	bool taken = false;	// ... gives it: it holds it
	// it is to make it, and the ask is left with it: what it is to the value (no: it is not)
	Maker maker = Maker::no;
	// Set when it was looked for by name: how far the turn came (Asked::named, once this result is acted on). over:
	// no one was left in the turn, which is to begin again.
	std::optional<Placement::Turn> named = {};
	bool over = false;
	bool waits = false;	// it is asked of no one for want of a slot (ByName::waits)
	Whom() = default;
	Whom(int32_t x, bool taken = false, Maker maker = Maker::no) : x(x), taken(taken), maker(maker) {}
	Whom(const ByName &b) : x(b.x), named(b.named), over(b.over), waits(b.waits) {}
	bool operator==(const Whom &) const = default;
};

// asks: what this node asks for now, a fetch of each of its holdings
// slots: the node's (Slots). What takes a slot (takes_slot) is asked of a node that has one, or while one is free,
// and of no other, whichever of the above the node is; and it is asked only of a node that may hold it: its ask is
// left with none that is to make it.
Whom whom(const Env &env, const Switches &switches, const Verifier &verify, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now,
	  const std::vector<const Fetch *> &asks, const Want &w, const Asked &a, const RequestId *request, uint32_t turn, const Far *far, const Slots &slots);
// What takes a slot of the node's link down (Slots): what comes several at once and no step waits for, a range of
// weights or tables, or a value to fill a log. (What a header lacks, a request or a token, is a datagram each.)
inline bool takes_slot(const Want &w) { return w.of != Class::step && (w.peer || in_storage(w.name)); }
// The asker's counterpart for the value of an ask, as things are now; the caller stores it in the ask
// (Fetch::counterpart_is) before whom is called. None for a value asked of the node that says it has it, or of any node
// of a stage alike. stands_in: it stands in for one that is gone. silent: it is still the one that did not answer
// (Asked::own_silent).
struct Own {
	int32_t x = -1;
	bool stands_in = false, silent = false;
};
Own own_node(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, const Want &w, const Asked &a);
// a node that holds the value and that this turn is not done with, not the node asked last nor its counterpart (-1:
// none)
int32_t giver(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, const std::vector<const Fetch *> &asks, const Want &w,
	      const Asked &a, const RequestId *request, uint32_t turn, const Far *far, const Slots *slots = nullptr);
// Its counterpart for a value (Placement::counterpart; -1: none, or it is on no shard), among the present nodes: each
// on the shard its roster entry says (Placement::on), except those this node takes as gone. A forecast, the roster
// being no evidence: it says whom to ask first, and a node asked that does not give is passed like any other.
int32_t counterpart(const Env &env, const Placement &placement, int32_t shard, const Name &n);
// Whether `own` does not answer and is its counterpart only because this node takes others as gone: by the roster alone
// it would be another node.
bool stands_in(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, int32_t own, const Name &n);
std::map<int32_t, int> in_bulk(const std::vector<const Fetch *> &asks, const Want &w);
Classified least_asked(const Env &env, const std::vector<const Fetch *> &asks, const Want &w, const Choice &c, uint32_t turn);
// ---- asks kept: the node that is to make a value
Maker to_make(const Env &env, const Evidence &ev, uint64_t now, int32_t x, const Name &n, const Asked &a, const RequestId *request);
Whom left_with(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now,
	       const std::vector<const Fetch *> &asks, const Want &w, const Asked &a, const RequestId *request, uint32_t turn, const Far *far);

}	// namespace protocol
