// What others ask of an endpoint and it does not hold yet: their asks, kept until it has what they asked. What goes of
// these by time alone is looked for when the earliest may have gone. It knows the names and who asked, not how a value
// is made nor whether it will be: the giving side says.
#pragma once
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/cached.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/serving/values.h"
#include "protocol/transport/uplink.h"

namespace protocol {

// A kept ask: for a value in its storage (stored), or else for one it lacks and is to make (Holdings::will_have). It is
// answered once the value is held (read or made), or dropped three poll periods after it was last said
// (Timing::asks_kept_for), or once the node makes the value no more. Kept of it: all that the asker last said of the
// value (runs: it asks for each run of pieces it lacks separately, in one datagram), and when (at). For a value in its
// storage, the ask has its position in its class's line on the uplink from when it was asked (Uplink::asked), and is
// given what is read only if it is still being said (Timing::said_still): its asker repeats it as long as it relies on
// this node.
struct Awaited {
	struct Run {
		uint32_t off = 0, len = 0;
	};
	std::vector<Run> runs;
	uint64_t at = 0;
	Class of = Class::step;	// what its asker wants it for (Ask::of)
	bool stored = false;
};
// What others ask of one holding. Kept asks expire by time alone (three poll periods after they were last said); they
// are scanned only when the earliest may have expired, not each time (Earliest).
class Give {
public:
	// The most asks kept, for each of the two kinds, whoever and however many ask (Giver::answer says what becomes
	// of one more). Each kind has a quota of its own: asks for what it is to make come step after step without end,
	// and in a shared quota they would keep out those for what it holds.
	//
	// For what is in its storage: as many as the pieces its uplink sends in the time after which an ask is
	// repeated. One more ask is repeated by then, and until then the uplink has enough to send, even if no ask is
	// for more than a piece.
	static size_t stored_most(const Link &own, uint64_t again)	// again: Timing::ask_again
	{
		return std::max<size_t>(1, (size_t)(own.up_mbit * 1e6 / 8 * (double)again / 1e9 / piece_bytes));
	}
	// For what it is to make: what the takers of its values ask for at once, were it the only node of its shard
	// left. Then the nodes of each other shard all pair with it (Placement::counterpart), as many as a shard has
	// (two at least: it may stand in for one). The stage's other shards ask for its part of each all-reduce of a
	// step, or a slice of it, and for the slice of the sum it makes, for the step they compute and the next
	// (needs); the next stage's shards ask for its stage's output and its part of the handoff, for the step they
	// compute and those they ask ahead.
	static size_t to_make_most(const Layout &layout, const Terms &t)
	{
		size_t rounds = 1;	// the handoff's own, or the head's
		for (const ModelShape::Stage &s : t.model.stages)
			rounds = std::max(rounds, s.allreduces.size() + 1);
		const size_t P = (size_t)layout.P, k = std::max<size_t>(2, ((size_t)layout.N + (size_t)layout.S - 1) / (size_t)std::max(layout.S, 1));
		return k * ((P - 1) * 2 * rounds * 2 + P * 2 * (1 + (size_t)steps_asked_ahead));
	}
	struct Most {
		size_t stored = 0, to_make = 0;
	};
	explicit Give(const Most &most) : most_(most) {}
	const Most &most() const { return most_; }
	size_t kept(bool stored) const { return kept_[stored]; }	// how many, of that kind
	const Awaited *find(const Name &n, int32_t from) const;		// the ask of `from` for n (nullptr: none is kept)
	// The asks of `from` for what it is to make, which it means when it says its asks are as before (AsBefore): how
	// many, and the xor of name_digest over their names; and each, as it said it last.
	AsBefore as_before(int32_t from) const;
	std::vector<Ask> left_by(int32_t from) const;
	// Keeps an ask of `from`, said at `at`: its run of pieces beside those it asked in the same datagram, and in
	// place of what it asked before. nullptr: the quota is full.
	const Awaited *keep(const Ask &a, int32_t from, uint64_t at, bool stored);

	// Examining the kept asks. settle(n, goes): those for one name, asker by asker; goes(from, ask) returns true
	// when the ask is kept no more (given, or dropped). settle_all: all of them; goes_of(name) gives the predicate
	// for a name's asks. due: they are all to be examined, for the earliest may have waited as long as an ask is
	// kept. asked_of: of these names and the slices of each, those asked for, in the order of the names. first_to_go:
	// with nothing done, the first name of which an ask would go (nullptr: none).
	template <class Goes> void settle(const Name &n, Goes &&goes)
	{
		if (const auto it = awaited_.find(n); it != awaited_.end()) {
			look(it->first, it->second, goes);
			if (it->second.empty())
				awaited_.erase(it);
		}
	}
	template <class GoesOf> void settle_all(GoesOf &&goes_of)
	{
		uint64_t earliest = no_time;
		for (auto it = awaited_.begin(); it != awaited_.end();) {
			look(it->first, it->second, goes_of(it->first));
			for (const auto &[from, a] : it->second)
				earliest = std::min(earliest, a.at);
			it = it->second.empty() ? awaited_.erase(it) : std::next(it);
		}
		since_.looked(earliest);
	}
	bool due(uint64_t now, uint64_t kept_for) const { return since_.due(now, kept_for); }
	std::set<Name> asked_of(const std::vector<Name> &names) const;
	template <class GoesOf> const Name *first_to_go(GoesOf &&goes_of) const
	{
		for (const auto &[n, by] : awaited_) {
			auto goes = goes_of(n);
			for (const auto &[from, w] : by)
				if (goes(from, w))
					return &n;
		}
		return nullptr;
	}
	// Node `from` wants no more of the names for which of(name) is true: its asks for them are dropped, gone(name)
	// being called for each first.
	template <class Of, class Gone> void drop(int32_t from, Of &&of, Gone &&gone)
	{
		for (auto it = awaited_.begin(); it != awaited_.end();) {
			const Name &n = it->first;
			if (const auto a = it->second.find(from); of(n) && a != it->second.end()) {
				gone(n);
				counts(n, from, a->second.stored, false);
				it->second.erase(a);
			}
			it = it->second.empty() ? awaited_.erase(it) : std::next(it);
		}
	}
	// Everything is dropped, gone(from, name) being called for each first: what the asks were for is over.
	template <class Gone> void clear(Gone &&gone)
	{
		for (const auto &[n, by] : awaited_)
			for (const auto &[from, a] : by)
				gone(from, n);
		*this = Give(most_);
	}

	// ---- memory budget of what a node holds for others (Node::held_most)
	// names_asked: the names an asker is given pieces of at once: for each of its next steps (steps_asked_ahead),
	// an input and the handoff's sum, and an all-reduce's part and its sum, each whole or as a slice. awaited_held:
	// a kept ask, its name by asker (awaited_) and its runs. left_held: an ask for what it is to make, once more by
	// its asker (left_).
	static constexpr uint64_t names_a_step = 4, names_asked = steps_asked_ahead * names_a_step, awaited_held = 160, left_held = 64;
	static uint64_t awaited_most(const Most &m) { return (m.stored + m.to_make) * awaited_held + m.to_make * left_held; }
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
	Most most_;
	std::map<Name, std::map<int32_t, Awaited>> awaited_;	// by name, then by asker
	size_t kept_[2] = {};	// [0] for what it is to make, [1] for what is in its storage (Awaited::stored)
	// The asks for what it is to make, once more by asker.
	struct ByAsker {
		using is_transparent = void;
		using Key = std::pair<int32_t, Name>;
		bool operator()(const Key &a, const Key &b) const { return a < b; }
		bool operator()(const Key &a, int32_t from) const { return a.first < from; }
		bool operator()(int32_t from, const Key &b) const { return from < b.first; }
	};
	std::set<std::pair<int32_t, Name>, ByAsker> left_;
	Earliest since_;	// when the kept asks were said: the earliest

	void counts(const Name &n, int32_t from, bool stored, bool more);	// an ask is kept (more), or is no more
	template <class Goes> void look(const Name &n, std::map<int32_t, Awaited> &by, Goes &&goes)
	{
		for (auto a = by.begin(); a != by.end();)
			if (goes(a->first, std::as_const(a->second))) {
				counts(n, a->first, a->second.stored, false);
				a = by.erase(a);
			} else
				++a;
	}
};

}	// namespace protocol
