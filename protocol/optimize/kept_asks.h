// Asks kept (Switches::asks_kept): a value is asked of the node that is to make it before any node has it, and that node
// keeps the ask and gives the value the moment it has it. In a pipeline that flows the node that takes a value waits for
// the one that makes it, so most values are asked before they are: kept, an ask costs the value one trip from the moment it
// is made; not kept, the asker finds it at its next turn through the candidates.
//
// That a node will make a value is a forecast: its record says where it stands, not that what it waits for will come.
// So it decides nothing but where an ask waits. A node that holds the value is asked before any that is to make it, and
// while an ask waits the asker goes on looking for a holder, as fast as without asks kept if its node is behind others.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/evidence/evidence.h"
#include "protocol/exchange/asking.h"
#include "protocol/exchange/give.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/holdings.h"
#include "protocol/exchange/hooks.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/run.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// The asking side of it: where each ask for a value no node is said to hold waits, and what the node it waits at said of
// it. Said once, it is said again only as it says something new, or a poll period after, all that wait at one node together,
// and then one word may go in place of them (AsBefore).
class LeftAsks : public Waiting {
public:
	// asker: whose asks they are
	LeftAsks(const Env &env, const Evidence &ev, const Lane &lane, const Headers &headers, const Asker &asker)
		: env_(env), ev_(ev), lane_(lane), headers_(headers), asker_(asker), made_((size_t)env.layout.G, EMPTY)
	{
	}
	// Memory budget (Node::held_most), of so many names asked for (Asker::names_most): what is known of each ask
	// besides, by its name (120 bytes with the map's), and a node told that its asks are as before for each at most
	// (56); a step for each stage.
	static constexpr uint64_t left_held = 176;
	static uint64_t held_most(const Layout &layout, uint64_t names) { return names * left_held + (uint64_t)layout.G * sizeof(int32_t); }
	Stay stay(Holding h, const Want &w, const Asked &a, uint64_t now) override;
	Besides besides(Holding h, const Want &w, const Asked &a, uint64_t now) override;
	std::vector<Ask> said(Holding h, const Want &w, const Asked &a, bool anew, uint64_t now) override;
	std::map<int32_t, Same> together() override;
	void answered(Holding h, const Answer &s, const Word &by) override;
	void answered(const AsBefore::Answer &s, const Word &by) override;
	std::vector<By> came(Holding h, const Name &n, const Fetch::Took &took, int32_t from, uint64_t now) override;
	std::vector<By> made(const Name &n, uint64_t now) override;
	void heard(const std::vector<int32_t> &of) override;
	void gone(Holding h, const Name &n) override;
	void run_changed() override;

private:
	const Env &env_;
	const Evidence &ev_;
	const Lane &lane_;
	const Headers &headers_;
	const Asker &asker_;

	// What is known of one ask, beside what the asking side keeps of it (Asked)
	struct Left {
		// the node it is left with keeps it: its last word of that (echo 0: it said no such thing, or a piece of the value
		// came since). Of that node alone: void once another is asked (kept_by)
		Word kept;
		uint64_t late_at = 0;	// a value made with it came, an answer's time before: it is late from then on (0: none did)
		// when it was last looked for besides, near and at the next by name
		uint64_t near_at = 0, next_at = 0;
	};
	std::array<std::map<Name, Left>, holdings> left_;	// by Holding, of the names asked for
	// By stage: the farthest step known to be made on it, by what a node of it, or of a later stage, has said its KV cache
	// includes, over all that nodes said while the run lasts (each stage made every step through it). What was made stays
	// made, however long ago it was said and whatever became of that node since.
	std::vector<int32_t> made_;
	// the nodes told that their asks are as before and that have not confirmed it since, each with the digest sent
	std::map<int32_t, uint32_t> unconfirmed_;
	// of the asks said since the last word (together): the nodes to which kept ones were said again, their poll period
	// over; and those to which one said something new
	std::set<int32_t> again_, anew_;

	// what a node is to a value it does not hold. no: it is not to make it. unheard: it stands in for the counterpart,
	// which is gone, and has not answered (Holders::stands_in). later, soon: it is to make it later, or soon
	enum class Maker : uint8_t { no, unheard, later, soon };
	struct Made {
		int32_t x = -1;
		Maker maker = Maker::no;
	};
	Maker makes(int32_t x, const Name &n, uint64_t now) const;	// by its record, a forecast (Graph::makes)
	Maker to_make(int32_t x, const Want &w, const Asked &a, uint64_t now) const;
	Made maker_of(const Want &w, const Asked &a, uint64_t now) const;	// the one to leave it with (x -1: none)
	bool behind(const Want &w, const Asked &a, uint64_t now) const;
	int32_t made_to(int stage) const;
	void says(int32_t shard, int32_t step);				// a node on this shard has made this step
	static bool kept_by(int32_t x, const Left &l, const Asked &a) { return l.kept.echo != 0 && l.kept.from == x && a.to() == x && !a.taken(); }
	const Asked *kept_by(int32_t x, Holding h, const Name &n) const;	// the ask of n, if x keeps it (nullptr: it does not)
};

// The giving side of it: the asks others left with this node for what its lane's run is to make. They have a quota of
// their own: such asks come step after step without end, and in a shared one they would keep out those for what the
// node holds. An ask past the quota is not kept, and its answer does not say it is.
class KeptAsks : public Keeping {
public:
	KeptAsks(const Env &env, const Verifier &verify, const Holdings &holdings)
		: holdings_(holdings), left_(env, verify, holdings, Holding::run, most(env.layout, env.terms))
	{
	}
	bool keep(const Ask &a, int32_t from, const Self &self, uint64_t now) override;
	void forget(const Name &n, int32_t from) override;
	Again as_before(const AsBefore &said, int32_t from) const override;
	std::vector<Give::Gone> due(const std::vector<Name> &held_changed, const Self &self, uint64_t now) override;
	void let_go(int32_t from, const RequestId &r) override;
	void run_changed() override;

	const Give &asks() const { return left_; }
	AsBefore left_by(int32_t from) const;	// what `from` left here, as it says it in one word

	// As many as the takers of its values ask for at once, were it the only node of its shard left. Then the nodes of
	// each other shard all pair with it (Placement::counterpart), as many as a shard has (two at least: it may stand in
	// for one). The stage's other shards ask for its part of each all-reduce of a step, or a slice of it, and for the
	// slice of the sum it makes, for the step they compute and the next (needs); the next stage's shards ask for its
	// stage's output and its part of the handoff, for the step they compute and those they ask ahead.
	static size_t most(const Layout &layout, const Terms &t);
	// Memory budget (Node::held_most): each ask, and its name once more by its asker (by_asker_).
	static uint64_t held_most(const Layout &layout, const Terms &t)
	{
		const size_t n = most(layout, t);
		return Give::held_most(n) + n * by_asker_held;
	}

private:
	static constexpr uint64_t by_asker_held = 64;
	const Holdings &holdings_;
	Give left_;
	std::map<int32_t, std::set<Name>> by_asker_;	// the names of the same asks

	void goes(const Name &n, int32_t from);		// from by_asker_
};

// The same for a requester, which asks for its tokens: whether node x, by what it says of itself (e), is to make token n, so
// that the ask for it is left with x (Requester::attach).
bool makes_token(const Graph &graph, int32_t x, const Entry &e, const Name &n);

}	// namespace protocol
