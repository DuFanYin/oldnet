// What others ask of an endpoint and it does not hold yet: what it is to make or read for them (jobs), and their asks
// kept until it has what they asked. What goes of these by time alone is looked for when the earliest may have gone.
// It knows the names and who asked, not how a value is made nor whether it will be: who owns one says.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/values.h"
#include "protocol/transport/uplink.h"

namespace protocol {

// What it is to make for others, by name: the head's part of a stage before the last, the tables' rows of a step. Asked
// and not held, it is to be made; made, it is a value it holds (Values, kept while it is asked for) and this goes. (What
// it gives as its storage has it, of its logs, of the shards' weights and the tables: Reads)
struct Job {
	bool making = false;	// its rows are being read
	uint64_t used = 0;	// when it was last asked for
	int32_t from = -1;	// who asked, who holds what it is made of
};
// an ask for what is in its storage (stored), or else for what it lacks and makes (will_have), answered once it holds it
// (read or made), or dropped three poll periods after it was last said (Timing::asks_kept_for) or once it makes it no
// more: what the asker said last of the value, all of it (it asks for each run of pieces it lacks apart, in one
// datagram), and when. Of what is in its storage, it has its place in its class's line on the link up from when it was
// asked (Uplink::asked), and is given what is read only if it is said still (Timing::said_still): its asker says it as
// long as it goes by this node
struct Awaited {
	struct Run {
		uint32_t off = 0, len = 0;
	};
	std::vector<Run> runs;
	uint64_t at = 0;
	Class of = Class::step;	// what its asker wants it for (Ask::of)
	bool stored = false;
};
// What others ask of it. What goes of it by time alone (a job or a value made, a timeout after it was last
// asked for; an ask kept, three poll periods after it was last said) is looked for when the earliest of them may have gone, not each time: by a time none was used
// before, which is no later than the earliest and is that once all were looked at
struct Give {
	static constexpr uint64_t none = ~0ull;
	// The asks kept at most, of each of the two kinds, whoever and however many ask (Giving::answer says what becomes of
	// one more). Each kind has a room of its own: those for what it is to make come step after step without end, and in
	// one room they would keep out those for what it holds.
	//
	// For what is in its storage, as many as the pieces its link up sends in an ask's time: one more is said again by
	// then, and until then the link has enough to send, though none of them ask for more than a piece
	static size_t stored_most(const Terms &t, const Timing &times)
	{
		return std::max<size_t>(1, (size_t)(t.link.up_mbit * 1e6 / 8 * (double)times.ask_again(t.link) / 1e9 / piece_bytes));
	}
	// For what it is to make, what those who take its values ask for at once, were it the one node of its shard left:
	// the nodes of each other shard all pair with it then (Graph::counterpart), as many as a shard has (two at the
	// least: it may stand in for one). The stage's other shards ask for its part of each all-reduce of a step, or a
	// slice of it, and for the slice of the sum it adds, of the step they compute and of the next (Lane::needs); the
	// next stage's, for what it hands on and its part of the handoff, of the step they compute and of those they ask
	// ahead
	static size_t to_make_most(const Layout &layout, const Terms &t)
	{
		size_t rounds = 1;	// (the handoff's own, or the head's)
		for (const ModelShape::Stage &s : t.model.stages)
			rounds = std::max(rounds, s.allreduces.size() + 1);
		const size_t P = (size_t)layout.P, k = std::max<size_t>(2, ((size_t)layout.N + (size_t)layout.S - 1) / (size_t)std::max(layout.S, 1));
		return k * ((P - 1) * 2 * rounds * 2 + P * 2 * (1 + (size_t)steps_asked_ahead));
	}
	struct Most {
		size_t stored = 0, to_make = 0;
	};
	Give() = default;	// (none kept: of an owner that gives nothing)
	explicit Give(const Most &most) : most(most) {}
	Most most;
	std::map<Name, Job> jobs;
	uint64_t jobs_changed = 0;	// counts the changes of which jobs there are, whether each is being read, and for whom
	std::map<Name, std::map<int32_t, Awaited>> awaited;	// by asker
	size_t kept[2] = {};	// ... so many, those for what is in its storage (Awaited::stored) last
	// Those for what it is to make, once more by asker: what an asker says again all at once, as before (AsBefore), is
	// these of its, so many and of this digest of their names (name_digest: their xor)
	struct ByAsker {
		using is_transparent = void;
		using Key = std::pair<int32_t, Name>;
		bool operator()(const Key &a, const Key &b) const { return a < b; }
		bool operator()(const Key &a, int32_t from) const { return a.first < from; }
		bool operator()(int32_t from, const Key &b) const { return from < b.first; }
	};
	std::set<std::pair<int32_t, Name>, ByAsker> left;
	// an ask of `from` for n is kept (more), or is no more
	void counts(const Name &n, int32_t from, bool stored, bool more)
	{
		kept[stored] += more ? 1 : (size_t)-1;
		if (stored)
			return;
		if (more)
			left.emplace(from, n);
		else
			left.erase(std::pair<int32_t, Name>(from, n));
	}
	AsBefore as_before(int32_t from) const
	{
		AsBefore all;
		for (auto [l, end] = left.equal_range(from); l != end; ++l) {
			all.count++;
			all.digest ^= name_digest(l->second);
		}
		return all;
	}
	uint64_t used_since = 0;	// no job that waits to be made, and no value made, was last asked for before this (none: there is none)
	uint64_t kept_since = 0;	// no ask kept came before this
	// a job that waits to be made, or a value made, was last asked for at `at`
	void used(uint64_t at) { used_since = std::min(used_since, at); }
	// an ask is kept: of `from`, for a run of n's pieces, at `at`; beside the runs it asked in the same datagram, and in
	// place of what it asked before. None: there is no room for one more
	Awaited *keep(const Name &n, int32_t from, Awaited::Run run, uint64_t at, Class of, bool stored)
	{
		Awaited *w = nullptr;
		if (const auto by = awaited.find(n); by != awaited.end())
			if (const auto a = by->second.find(from); a != by->second.end())
				w = &a->second;
		if (!w || w->stored != stored) {
			if (kept[stored] >= (stored ? most.stored : most.to_make))
				return nullptr;
			if (w)
				counts(n, from, w->stored, false);
			else
				w = &awaited[n][from];
			w->stored = stored;
			counts(n, from, stored, true);
		}
		if (w->at != at)
			w->runs.clear();
		w->runs.push_back(run);
		w->at = at, w->of = of;
		kept_since = std::min(kept_since, at);
		return w;
	}
	static bool gone_by(uint64_t since, uint64_t now, uint64_t timeout) { return since <= now && now - since > timeout; }
	// What the asks kept were last looked at by, all of them: what says whether it is to have a value it lacks
	// (will_have)
	struct WillHave {
		int32_t shard;
		bool loaded, request;
		LaneRecord rec;
		uint64_t stored, placed;
		bool operator==(const WillHave &) const = default;
	};
	std::optional<WillHave> will_have;
	// what it was to make or read for others is made: a value its owner holds (v), while it is asked for
	void made(Values &v, const Name &n, std::vector<char> &&bytes, uint64_t at)
	{
		if (jobs.erase(n))
			jobs_changed++;
		v.put(n, std::move(bytes), Values::Kept::asked, at);
		used(at);
	}
	// ... or was not: it is read no more (at: when it was last asked for, if that is other than its job says)
	void not_made(Values &v, const Name &n, const uint64_t *at)
	{
		if (v.held(n)) {
			if (at)
				v.asked(n, *at);
			return;
		}
		Job &job = jobs[n];
		jobs_changed++;
		job.making = false;
		if (at)
			job.used = *at;
		used(job.used);
	}

	// ---- what a node holds for others at most, as its budget counts it (Node::held_most)
	// The names an asker is given pieces of at once: of the steps its own next steps are (steps_asked_ahead), an input and
	// the handoff's sum, and an all-reduce's part and its sum, each whole or a slice. And an ask kept: a name, by asker
	// (awaited), and its runs; and each of those for what it is to make once more, by its asker (left)
	static constexpr uint64_t names_a_step = 4, names_asked = steps_asked_ahead * names_a_step, awaited_held = 160, left_held = 64;
	static uint64_t awaited_most(const Most &m) { return (m.stored + m.to_make) * awaited_held + m.to_make * left_held; }
	// The values made for those that ask, held while they are asked for (Values::Kept::asked), of a lane's request: the
	// head's parts, a step's each; the tables' rows read for others, a step's of each stage that reads any (a step of
	// `tokens` tokens at most). Of the steps those that
	// ask are at: one of each shard of a stage asks this node (Graph::counterpart), for its next steps
	static uint64_t made_most(const Layout &layout, int tokens, const ValueBytes &b)
	{
		const uint64_t C = (uint64_t)std::max(tokens, 1), steps = (uint64_t)layout.P * steps_asked_ahead;
		return steps * (8 + value_held) + (uint64_t)layout.table_stages.size() * steps * (C * b.rows_for_others + value_held);
	}
};

}	// namespace protocol
