// What is done with what others ask of an owner (Give, with its owner): an ask is answered, given if the owner holds
// what is asked, else noted as a job if the owner makes it when asked, and kept where asks are (Switches::asks_kept) if
// the owner is to have it; the asks kept are answered once it does; and what was made for others goes once no one
// asks. The pieces it gives go to the node's link up (protocol/transport/uplink.h). How a value is made, and whether
// it will be, is the owner's to say.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/base/layout.h"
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
	const Layout &layout;
	const Switches &switches;
	const Timing &times;
	const bool verify;
	const Evidence &ev;
	Uplink &up;
	NodeNetwork &net;	// (its log)
	const uint64_t now;

	// an ask of `from`, in a datagram of this echo, in which it says it is on this shard (Self::shard)
	void answer(Owner &o, const Ask &a, int32_t from, uint64_t echo, int32_t shard) const;
	void make_for(Owner &o, const Name &n, int32_t from, bool spare) const;
	// What is asked is only one more copy for an asker on this shard: what a storage holds, but that shard's weights (its
	// storage holds the rest only to hold it: Residence::pull). By what the asker says with its ask, whatever else is
	// believed of it (one stale costs only time). Given and read when nothing else waits (Uplink::give;
	// WeightsExchange::make)
	static bool spare(const Name &n, int32_t shard) { return in_storage(n) && !(n.kind == Kind::weights && n.at == shard); }
	// The asks kept (Settings::asks_kept), looked at: held_changed, the names whose being held changed since the owner
	// last settled. The askers of those dropped as what the owner makes no more: each is to be told so at once, by
	// what the node says of itself
	std::set<int32_t> kept(Owner &o, const std::vector<Name> &held_changed) const;
	// (a value goes this long after it was last asked for; a job no one asks for, a timeout after)
	void expire(Give &g, Values &v, uint64_t value_after) const;
};

}	// namespace protocol
