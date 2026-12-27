// What others ask of one holding and it does not have in memory yet: their asks, kept until the value is here, or is to be
// had no more, or its asker has long not said it. It says which asks end so, and how; who keeps the table acts on it.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/holdings.h"
#include "protocol/serving/values.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

// A kept ask: all that its asker last said of the value (runs: it asks for each run of pieces it lacks separately, in one
// datagram), and when (at).
struct Awaited {
	struct Run {
		uint32_t off = 0, len = 0;
	};
	std::vector<Run> runs;
	uint64_t at = 0;
	Class of = Class::step;	// what its asker wants it for (Ask::of)
};

// The asks kept of one holding (holdings, of), so many at most, whoever and however many ask. One is dropped once it was
// last said longer ago than an ask is kept (Timing::asks_kept_for).
class Give {
public:
	Give(const Env &env, const Verifier &verify, const Holdings &holdings, Holding of, size_t most)
		: env_(env), verify_(verify), holdings_(holdings), of_(of), most_(most)
	{
	}
	size_t most() const { return most_; }
	size_t kept() const { return kept_; }
	const Awaited *find(const Name &n, int32_t from) const;		// the ask of `from` for n (nullptr: none is kept)
	// Keeps an ask of `from`, said at `at`: its run of pieces beside those it asked in the same datagram, and in
	// place of what it asked before. false: as many are kept as may be, and this one is not.
	bool keep(const Ask &a, int32_t from, uint64_t at);
	void forget(const Name &n, int32_t from);	// that ask is kept no more, if it was

	// What becomes of an ask as it is looked at: it waits on; its value is here, to be given; it is dropped, its asker
	// not having said it for long; or the value is to be had no more.
	enum class Fate : uint8_t { waits, given, dropped, no_more };
	struct Gone {
		Name name;
		int32_t from = -1;
		Awaited ask;
		Fate fate = Fate::waits;
	};
	// The asks that end now, kept no more: by name, and those for one name by asker. held_changed: the names whose being
	// held changed since this was last called. self: what the node says of itself.
	std::vector<Gone> look(const std::vector<Name> &held_changed, const Self &self, uint64_t now);
	// Drops what `from` asked of request r's steps, which it computes no more: the names. (Not the request itself nor its
	// tokens: its header may still lack them.)
	std::vector<Name> let_go(int32_t from, const RequestId &r);
	// Drops every ask, what they were for being over: each asker and name.
	std::vector<std::pair<int32_t, Name>> clear();

	// ---- memory budget of what a node holds for others (Node::held_most)
	// As many asks for what is in its storage as the pieces its uplink sends in the time after which an ask is
	// repeated (again: Timing::ask_again). One more ask is repeated by then, and until then the uplink has enough to
	// send, even if no ask is for more than a piece.
	static size_t stored_most(const Link &own, uint64_t again)
	{
		return std::max<size_t>(1, (size_t)(own.up_mbit * 1e6 / 8 * (double)again / 1e9 / piece_bytes));
	}
	static uint64_t held_most(size_t most) { return most * awaited_held; }	// of so many asks kept
	// names_asked: the names an asker is given pieces of at once: for each of its next steps (steps_asked_ahead),
	// an input and the handoff's sum, and an all-reduce's part and its sum, each whole or as a slice. awaited_held:
	// a kept ask, its name by asker (awaited_) and its runs.
	static constexpr uint64_t names_a_step = 4, names_asked = steps_asked_ahead * names_a_step, awaited_held = 160;
	// The values made for askers and held while they are asked for (Values::Kept::asked), of a lane's request: the
	// head's parts, one per step; the table rows read for others, one step's per stage that reads any (a step has
	// at most `tokens` tokens). Counted for the steps the askers are at: one node of each shard of a stage asks
	// this node (Placement::counterpart), for its next steps.
	static uint64_t made_most(const Layout &layout, int tokens, const ValueBytes &b)
	{
		const uint64_t C = (uint64_t)std::max(tokens, 1), steps = (uint64_t)layout.P * steps_asked_ahead;
		return steps * (8 + value_held) + (uint64_t)layout.table_stages.size() * steps * (C * b.rows_for_others + value_held);
	}

private:
	using ByAsker = std::map<int32_t, Awaited>;
	const Env &env_;
	const Verifier &verify_;
	const Holdings &holdings_;
	const Holding of_;
	const size_t most_;
	std::map<Name, ByAsker> awaited_;
	size_t kept_ = 0;
	Earliest since_;				// when the kept asks were said: the earliest
	OnChange<Holdings::WillHave> will_have_;	// what they were last all looked at by

	// of these names and the slices of each, those asked for
	std::set<Name> asked_of(const std::vector<Name> &names) const;
	// what becomes of the asks for n: called with each, one after another
	auto fate_of(const Name &n, const Self &self, uint64_t now) const;
};

}	// namespace protocol
