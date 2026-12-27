// The giving side: what is done with what others ask of this node. An ask is answered by where its value is here
// (Holdings), kept if the value is yet to come, and given once it is here. Its state: one table of kept asks per
// holding (Give).
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/evidence/evidence.h"
#include "protocol/exchange/give.h"
#include "protocol/exchange/holdings.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

class Giver {
public:
	Giver(const Env &env, const Switches &switches, const Verifier &verify, const Evidence &ev, Uplink &up, Holdings &holdings);

	// Answers a datagram's asks, each by the holding its name is asked of: one answer per value (a value's asks,
	// one per run of missing pieces, come one after another). When the sender says the asks it left here are as
	// before (AsBefore): they are, if as many are kept for it as it says, with that digest, checked before this
	// datagram's asks are taken; then each counts as said again by name. self: what the node says of itself, as of
	// its last settle.
	struct Said {
		std::vector<Answer> answers;
		std::optional<AsBefore::Answer> as_before;
	};
	Said answer(const Datagram &d, const Self &self, uint64_t now);
	// Node `from` no longer computes request r: its asks for r's step values and logs are dropped from whichever
	// holding kept them. (Not those for the request itself and its tokens: its header may still lack them.)
	void let_go(int32_t from, const RequestId &r);
	// Examines the asks holding c keeps: each is answered once the value is here, or dropped three poll periods
	// after it was last said, or once the value is to be had no more. held_changed: the names whose being held
	// changed since this holding was last examined. Returns the askers of the asks dropped because the value is to
	// be had no more: each must be told so at once.
	std::set<int32_t> kept(Holding c, const std::vector<Name> &held_changed, const Self &self, uint64_t now);
	// The lane's run was replaced, or ended: the asks the run kept are dropped, with their positions on the uplink.
	void run_changed();

	const Give &asks(Holding c) const { return give_[(size_t)c]; }

private:
	const Env &env_;
	const Switches &switches_;
	const Verifier &verify_;
	const Evidence &ev_;
	Uplink &up_;
	Holdings &holdings_;
	std::array<Give, holdings> give_;	// by Holding
	std::array<OnChange<Holdings::WillHave>, holdings> will_have_;	// ... what its asks were last all examined by

	Answer answer(Holding c, const Ask &a, int32_t from, const Self &self, uint64_t now);
	void as_before(Holding c, int32_t from, const Self &self, uint64_t now);
};

}	// namespace protocol
