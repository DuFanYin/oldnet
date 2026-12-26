// What is done with what others ask of an owner (Give, with its owner): an ask is answered with which of three the value
// is there (Answer), and given if the owner holds what is asked; else noted as a job if the owner makes it when asked,
// or to be read if it is in its storage; and kept if it is in its storage, or, where asks are kept
// (Switches::asks_kept), if the owner is to have it: so many of each at most (Give::Most). The asks kept are given once
// it does; and what was made for others goes once no one asks. The pieces it gives go to the node's link up
// (protocol/transport/uplink.h). How a value is made, and whether it will be, is the owner's to say.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/evidence/evidence.h"
#include "protocol/exchange/give.h"
#include "protocol/exchange/owner.h"
#include "protocol/exchange/values.h"
#include "protocol/io/network.h"
#include "protocol/transport/uplink.h"

namespace protocol {

// Made as it is used, of the node as it is then
struct Giving {
	const int id;
	const Switches &switches;
	const Timing &times;
	const bool verify;
	const Evidence &ev;
	Uplink &up;
	NodeNetwork &net;	// (its log)
	const uint64_t now;

	// an ask of `from`: what is said of the value to it
	Answer answer(Owner &o, const Ask &a, int32_t from) const;
	void make_for(Owner &o, const Name &n, int32_t from, Class of) const;
	// the asks `from` left with the owner for what it is to make (Give::left), said again all at once, as before: each
	// as if said again by name
	void as_before(Owner &o, int32_t from) const;
	void over(Owner &o) const;	// the owner is no more: the places on the link up of what its asks kept are for go with them
	// Node `from` computes request r no more: what it asked for its steps and its logs of r goes, asked no more of whoever
	// kept the ask. (Not the request itself and its tokens: its header may lack them still)
	void let_go(Owner &o, int32_t from, const RequestId &r) const;
	// The asks kept (Settings::asks_kept), looked at: held_changed, the names whose being held changed since the owner
	// last settled. The askers of those dropped as what the owner makes no more: each is to be told so at once, by
	// what the node says of itself
	std::set<int32_t> kept(Owner &o, const std::vector<Name> &held_changed) const;
	void expire(Give &g, Values &v) const;

private:
	// a run of pieces asked is given (at: when the ask came)
	uint32_t give(Owner &o, int32_t to, const Ask &a, const Values::Bytes &b, uint64_t at, Class of) const;
};

}	// namespace protocol
