// The giving side: what is done with what others ask of this node. An ask is answered by where its value is here
// (Holdings), kept while the value is read, and given once it is here. Its state: one table of kept asks per holding
// (Give).
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/evidence/evidence.h"
#include "protocol/exchange/give.h"
#include "protocol/exchange/holdings.h"
#include "protocol/exchange/hooks.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

class Giver {
public:
	Giver(const Env &env, const Verifier &verify, const Evidence &ev, Uplink &up, Holdings &holdings);
	void attach(Keeping *keeping) { keeping_ = keeping; }

	// Answers a datagram's asks, each by the holding its name is asked of: one answer per value (a value's asks,
	// one per run of missing pieces, come one after another). When the sender says the asks it left here are as
	// before (AsBefore), that is judged before this datagram's asks are taken. self: what the node says of itself, as of
	// its last settle.
	struct Said {
		std::vector<Answer> answers;
		std::optional<AsBefore::Answer> as_before;
	};
	Said answer(const Datagram &d, const Self &self, uint64_t now);
	// Node `from` no longer computes request r: its asks for r's step values and logs are dropped from whichever
	// holding kept them. (Not those for the request itself and its tokens: its header may still lack them.)
	void let_go(int32_t from, const RequestId &r);
	// Looks at the asks holding c keeps: each is answered once the value is here, or dropped three poll periods
	// after it was last said, or once the value is to be had no more. held_changed: the names whose being held
	// changed since this holding was last looked at. Returns the askers of the asks dropped because the value is to
	// be had no more: each must be told so at once.
	std::set<int32_t> kept(Holding c, const std::vector<Name> &held_changed, const Self &self, uint64_t now);
	// The lane's run was replaced, or ended: the asks the run kept are dropped, with their positions on the uplink.
	void run_changed();

	const Give &asks(Holding c) const { return give_[(size_t)c]; }

private:
	const Env &env_;
	const Evidence &ev_;
	Uplink &up_;
	Holdings &holdings_;
	Keeping *keeping_ = nullptr;	// (none: an ask for what the run has yet to make is not kept)
	// by Holding: the asks for what is in the storage. Each has its position in its class's line on the uplink from when
	// it was asked (Uplink::asked), and is given what is read only if it is still being said (Timing::said_still): its
	// asker repeats it as long as it relies on this node.
	std::array<Give, holdings> give_;

	Answer answer(Holding c, const Ask &a, int32_t from, const Self &self, uint64_t now);
};

}	// namespace protocol
