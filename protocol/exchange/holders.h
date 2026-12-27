// Who holds a value and who is to make it, by what is heard of the others and by who is where: by this a node that lacks
// it chooses whom to ask (whom). Kept: how far each node's log is of the request its lane computes, and who has the
// request itself. All else is read as it is.
#pragma once
#include <climits>
#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/placement.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/slots.h"
#include "protocol/serving/residence.h"

namespace protocol {

// How far each node's log of a request is put at the stage it is on, as the node says (LogTo::shared): per stage, the
// nodes ordered by how far, then by id. Whether a node holds a step's values depends on the node, not on the value's
// name: a step's sums and what its stage takes and hands on are in its log or they are not. So this one index, updated
// one node at a time as it says more, tells for every name who holds it; nothing is kept per name.
class Far {
public:
	Far(int stages, int32_t nodes) : of_((size_t)stages), at_((size_t)nodes, { -1, NONE }) {}
	bool operator==(const Far &) const = default;
	// node x, on this stage, says its log is put through step `to` (stage -1: it says nothing now)
	void says(int32_t x, int stage, int32_t to)
	{
		auto &[g, was] = at_[(size_t)x];
		if (g == stage && was == to)
			return;
		if (g >= 0)
			of_[(size_t)g].erase({ was, x });
		if (stage >= 0)
			of_[(size_t)stage].insert({ to, x });
		g = stage, was = to;
	}
	int32_t most(int stage) const { return stage < 0 || of_[(size_t)stage].empty() ? NONE : of_[(size_t)stage].rbegin()->first; }
	// A node of the stage whose log holds this step: of those for which will_do is true, the first from (step,
	// turn) on in the order, so the least far before the farther, wrapping (-1: none).
	template <class Do> int32_t holder(int stage, int32_t step, int32_t turn, Do will_do) const
	{
		if (most(stage) < step)
			return -1;
		const auto &of = of_[(size_t)stage];
		const auto from = of.lower_bound({ step, turn });
		for (auto it = from; it != of.end(); ++it)
			if (will_do(it->second))
				return it->second;
		for (auto it = of.lower_bound({ step, INT_MIN }); it != from; ++it)
			if (will_do(it->second))
				return it->second;
		return -1;
	}
	// A node of the stage whose log does not hold this step yet: the farthest for which will_do is true (-1: none).
	template <class Do> int32_t nearest(int stage, int32_t step, Do will_do) const
	{
		if (stage < 0)
			return -1;
		const auto &of = of_[(size_t)stage];
		for (auto it = std::make_reverse_iterator(of.lower_bound({ step, INT_MIN })); it != of.rend(); ++it)
			if (will_do(it->second))
				return it->second;
		return -1;
	}

	// Memory budget (Node::held_most), per node: its stage and how far, and its place in its stage's set.
	static uint64_t held_most(int32_t nodes) { return (uint64_t)nodes * (8 + 48); }

private:
	std::vector<std::set<std::pair<int32_t, int32_t>>> of_;	// by stage
	std::vector<std::pair<int, int32_t>> at_;		// by node: the stage, and how far
};

class Holders {
public:
	// res: where this node is, the asker
	Holders(const Env &env, const Verifier &verify, const Evidence &ev, const Placement &placement, const Residence &res)
		: env_(env), verify_(verify), ev_(ev), placement_(placement), res_(res), far_(env.layout.G, 0)
	{
	}
	// ---- of the request the lane computes
	// It computes this one from now on (nullptr: none): what is kept is of the one before, and goes.
	void of(const RequestId *request);
	// Takes what the nodes `heard` say of it now; the first time, what every node heard says. Returns those it took
	// the word of.
	std::vector<int32_t> hear(const std::vector<int32_t> &heard, uint64_t now);
	const Entry *said(int32_t x) const;	// what x says, if it is of the request (nullptr: it is not)
	const Far &far() const { return far_; }
	// the farthest log among its own stage's (NONE: none says, or it is on no shard): its own is filled up to it
	int32_t log_heard() const { return res_.shard() >= 0 ? far_.most(env_.layout.stage(res_.shard())) : NONE; }
	// The node heard last to say it has the request (-1: none): it is asked for the request itself, by its word as
	// it came, with no walk through the nodes heard for those that say so.
	int32_t request_said() const { return request_said_; }

	// ---- what a node is to a value, by what it says
	// x can be asked: it is another node, or a requester once heard (its address comes with what it sends)
	bool can_ask(int32_t x) const { return x >= 0 && x != env_.id && (env_.layout.is_node(x) || ev_.heard_of(x)); }
	// x, which answers, says it holds n: a node by its record (Graph::holds), a requester its request and the tokens
	// it has
	bool holds(int32_t x, const Name &n, uint64_t now) const;

	// ---- whom it may ask for a value: its candidates (Graph::candidates), or for one that fills its stage's log the
	// nodes whose storage may hold that log. They are visited from a place on, no list of them made, so a lookup costs
	// the same however many they are.
	// Which of several alike it is to take: its place among its stage's nodes; and for values wanted several at once of
	// the same nodes (one per step, or the ranges of one whole), the step or the range on from it.
	uint32_t turn(const Want &w) const;
	// The asker's counterpart (Placement::counterpart; -1: none, or any node of a stage will do alike), among the nodes
	// that are there. A forecast: it says whom to ask first. stands_in: that one (own) is it only because the layout's is
	// taken as gone.
	int32_t counterpart(const Want &w) const;
	bool stands_in(const Want &w, int32_t own) const { return placement_.counterpart(w.name, res_.shard(), env_.id, true) != own; }
	// The candidates near the asker's place, in the candidates' order: at most near_most nodes from where its turn
	// begins (Placement::spread), wrapping; the requester, if they have one; and the hint. Who holds a value, or is to
	// make it, is looked for among these where no index of holders is kept (Far). A node past them holds it no less,
	// and is asked in its turn by name.
	static constexpr int near_most = 32;
	std::vector<int32_t> near(const Want &w) const;
	// How many of the nodes near it answer and say their storage holds the whole `unit` is a range of: it is pulled of
	// that many at once.
	int storing(const Name &unit, uint64_t now) const;
	// x says it holds the value, this turn is not through with it (Asked::passed), and it has a slot or needs none
	bool gives(int32_t x, const Want &w, const Asked &a, const Slots &slots, uint64_t now) const
	{
		return !a.is_passed(x) && (!takes_slot(w) || slots.may(x, now)) && holds(x, w.name, now);
	}
	int32_t holder(const Want &w, const Asked &a, const Slots &slots, uint64_t now) const;	// one that gives it (-1: none)
	// ... by what came from it, whatever its record says: a piece of it, or its word that it holds it (Asked::from)
	bool gives_by_word(const Want &w, const Asked &a, const Slots &slots, uint64_t now) const
	{
		const int32_t x = a.from();
		return can_ask(x) && !a.is_passed(x) && ev_.answering_entry(x, now) && ev_.life_heard(x) == a.from_life() && (!takes_slot(w) || slots.may(x, now));
	}
	bool there(int32_t x, uint64_t now) const { return ev_.to_ask(x, now); }	// x was heard, and answers
	// While verifying: none of all the candidates gives it, as none was found.
	void check_none_gives(const Want &w, const Asked &a, const Slots &slots, uint64_t now) const;
	// The nodes of the stage that makes n whose logs do not hold it yet, the farthest first, until take(x) says so.
	// false: no such index says of n.
	template <class Take> bool behind(const Name &n, Take &&take) const
	{
		const bool alike = env_.graph.logged_alike(n).has_value();
		if (alike)
			far_.nearest(env_.graph.made_on(n).stage, n.step, take);
		return alike;
	}
	// The next of the candidates by name, on in the ask's turn (Asked::named): the hint first (for the request itself:
	// a node heard to say it has it; then its requester), then from where the asker's turn begins. A node that does not
	// answer is passed over until an ask of it is due, at most skipped_most of them at a time; so is its counterpart if
	// it did not answer (Asked::own_silent). One that has no slot, none being free, is not passed over: the turn waits
	// before it. Passed, the turn would come round to the nodes that hold the slots, which would then never be free.
	static constexpr int skipped_most = 8;
	struct Next {
		int32_t x = -1;		// (-1: none to ask now)
		Placement::Turn named;	// how far the turn came, for the caller to keep
		bool over = false;	// no candidate was left
		bool waits = false;	// the next of them has no slot: none is asked until it has
	};
	// besides: the value is looked for while its ask is with a node (Asked::to): that one is passed over, and the
	// nodes of the asker's own shard, which are looked at apart (beside).
	Next next(const Want &w, const Asked &a, const Slots &slots, uint64_t now, bool besides = false) const;
	// The likeliest to hold it besides the node its ask is with: its counterpart, then the nodes of its own shard, which
	// take what it takes. Those that may be asked now.
	std::vector<int32_t> beside(const Want &w, const Asked &a, uint64_t now) const;
	// All of the candidates, as a list: to verify, and for the tests.
	std::vector<int32_t> all(const Want &w) const;

private:
	const Env &env_;
	const Verifier &verify_;
	const Evidence &ev_;
	const Placement &placement_;
	const Residence &res_;

	RequestId request_;
	Far far_;
	int32_t request_said_ = -1;
	bool begun_ = false;	// every node heard was looked at once

	bool holds(int32_t x, const Entry &e, const Name &n, uint64_t now) const;
	// x's record, if it is fresh and speaks of this request
	const LaneRecord *record(const Entry &e, const RequestId &r, uint64_t now) const { return ev_.fresh(e, now) && e.said.request == r ? &e.said.rec : nullptr; }
	void says(Far &far, int32_t x, uint64_t now) const;
	Candidates candidates(const Want &w) const;
	// (a node taken as gone is not asked by name: it is asked again as any node not heard, when that is due)
	bool may_ask(int32_t x, uint64_t now) const { return can_ask(x) && !(env_.layout.is_node(x) && placement_.is_gone(x)) && (!ev_.quiet(x, now) || ev_.ask_due(x, now)); }
	uint32_t place() const;	// its place among its stage's nodes
};

}	// namespace protocol
