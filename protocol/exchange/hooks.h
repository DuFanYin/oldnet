// Where an optimization is let into the exchange: what the core asks it, at which point, and what it is told. With none
// attached the core goes by its own rules. No answer says what a value is, who holds it, or that it is held.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/evidence/evidence.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/give.h"
#include "protocol/exchange/holdings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// The asking side, for a value no node is said to hold (Asker). One that is said to hold it is asked at once, and this is
// not asked then; nor is it of a value that takes a slot of the link down (takes_slot). Not attached: the next by name is
// asked, each time an ask goes unanswered.
class Waiting {
public:
	virtual ~Waiting() = default;

	// ---- asked by the core
	struct Stay {
		int32_t at = -1;	// the node the ask is left with (-1: none, the next by name is asked)
		bool soon = false;	// ... which is to have the value soon
		// false: that node has the ask, and it is not said to it now, unless it would say something new. until: and it is
		// not looked at before then either (0: it is, as if it had been said), a poll period at the most, unless what
		// is heard of the node changes.
		bool say = true;
		uint64_t until = 0;
		bool operator==(const Stay &) const = default;
	};
	// Where the ask a of w, which is due, waits.
	virtual Stay stay(Holding h, const Want &w, const Asked &a, uint64_t now) = 0;
	// The ask a is with a node that is not said to hold the value: whether another is asked besides, for the value if it
	// holds it now. near: the counterpart and the nodes of this node's shard; next: the next by name.
	struct Besides {
		bool near = false, next = false;
	};
	virtual Besides besides(Holding h, const Want &w, const Asked &a, uint64_t now) = 0;
	// The ask a was said to the node it is left with now (anew: it says something new): what is said to that node again
	// with it.
	virtual std::vector<Ask> said(Holding h, const Want &w, const Asked &a, bool anew, uint64_t now) = 0;
	// All that was due is asked. By node: a word that its asks of these names are as before, said in place of them.
	struct Same {
		AsBefore word;
		std::set<Name> names;
	};
	virtual std::map<int32_t, Same> together() = 0;

	// ---- told by the core
	// what comes from a node: in which life of its, having heard this node's stamp `echo`
	struct Word {
		int32_t from = -1;
		Life life;
		uint64_t echo = 0;
	};
	virtual void answered(Holding h, const Answer &s, const Word &by) = 0;	// (Fetch::answered is told after)
	virtual void answered(const AsBefore::Answer &s, const Word &by) = 0;
	// an ask, and a time
	struct By {
		Name name;
		uint64_t by = 0;
	};
	// A piece of n came from `from`. Returns the asks of which what is missing by then was lost on its way from there.
	virtual std::vector<By> came(Holding h, const Name &n, const Fetch::Took &took, int32_t from, uint64_t now) = 0;
	// Value n was put in the run's memory. Returns the asks to be looked at by then, if not sooner.
	virtual std::vector<By> made(const Name &n, uint64_t now) = 0;
	virtual void heard(const std::vector<int32_t> &of) = 0;		// what these nodes say changed; as often as the run asks
	virtual void gone(Holding h, const Name &n) = 0;		// n is asked for no more
	virtual void run_changed() = 0;					// the lane's run was replaced, or ended
};

// The giving side, for what is asked of the lane's run and neither held nor read of the storage (Giver). Not attached:
// nothing is kept of such an ask.
class Keeping {
public:
	virtual ~Keeping() = default;
	// Node `from` asks for such a value: whether its ask is kept, which the answer then says. self: what the node says of
	// itself.
	virtual bool keep(const Ask &a, int32_t from, const Self &self, uint64_t now) = 0;
	// ... by now the value is read of the storage, and the giving side keeps the ask itself
	virtual void forget(const Name &n, int32_t from) = 0;
	// `from` says in one word that the asks it left are as before: the answer, and, if they are, those asks, each of which
	// counts as said again by name.
	struct Again {
		AsBefore::Answer answer;
		std::vector<Ask> asks;
	};
	virtual Again as_before(const AsBefore &said, int32_t from) const = 0;
	// The asks kept that end now (Give::look): the giving side gives those whose value is here, and tells those whose
	// value is to be had no more.
	virtual std::vector<Give::Gone> due(const std::vector<Name> &held_changed, const Self &self, uint64_t now) = 0;
	virtual void let_go(int32_t from, const RequestId &r) = 0;	// `from` computes request r no more
	virtual void run_changed() = 0;					// the lane's run was replaced, or ended
};

}	// namespace protocol
