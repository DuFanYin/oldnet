// What others ask of an endpoint and it does not hold yet: what it is to make or read for them (jobs), and their asks
// kept until it has what they asked. What goes of these by time alone is looked for when the earliest may have gone.
// It knows the names and who asked, not how a value is made nor whether it will be: who owns one says.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/values.h"

namespace protocol {

// the ranges of shards' weights a node holds read for others at once (Give::ranges_most reckons them, and one more read
// as only one more copy: WeightsExchange::make): the others asked wait, each read as one of these is asked for no more
constexpr size_t ranges_read_most = 2;

// What it is to make or read for others, by name: the head's part of a stage before the last, the tables' rows, a
// checkpoint, a range of weights. Asked and not held, it is to be made; made, it is a value it holds (Values, kept
// while it is asked for) and this goes
struct Job {
	bool making = false;	// it is being read of its storage
	uint64_t used = 0;	// when it was last asked for
	int32_t from = -1;	// who asked, who holds what it is made of
	bool spare = false;	// only one more copy for all who asked (Giving::spare): read when no other waits
};
// an ask for what it lacks and makes (will_have), answered once it holds it (made or read), or dropped three poll
// periods after it was last said (Timing::asks_kept_for) or once it makes it no more: what the asker said last of the
// value, all of it (it asks for each run of pieces it lacks apart, in one datagram), and when
struct Awaited {
	struct Run {
		uint32_t off = 0, len = 0;
	};
	std::vector<Run> runs;
	uint64_t at = 0;
	uint64_t echo = 0;	// the asker's echo in the ask
	bool spare = false;	// what it asks is only one more copy for it (Giving::spare)
};
// What others ask of it. What goes of it by time alone (a job or a value made, a timeout after it was last
// asked for; an ask kept, three poll periods after it was last said) is looked for when the earliest of them may have gone, not each time: by a time none was used
// before, which is no later than the earliest and is that once all were looked at
struct Give {
	static constexpr uint64_t none = ~0ull;
	std::map<Name, Job> jobs;
	uint64_t jobs_changed = 0;	// counts the changes of which jobs there are, whether each is being read, and for whom
	std::map<Name, std::map<int32_t, Awaited>> awaited;	// by asker
	uint64_t used_since = 0;	// no job that waits to be made, and no value made, was last asked for before this (none: there is none)
	uint64_t kept_since = 0;	// no ask kept came before this
	// a job that waits to be made, or a value made, was last asked for at `at`
	void used(uint64_t at) { used_since = std::min(used_since, at); }
	// an ask is kept: of `from`, for a run of n's pieces, at `at` with this echo; beside the runs it asked in the same
	// datagram, and in place of what it asked before
	void keep(const Name &n, int32_t from, Awaited::Run run, uint64_t at, uint64_t echo, bool spare)
	{
		Awaited &w = awaited[n][from];
		if (w.at != at || w.echo != echo)
			w.runs.clear();
		w.runs.push_back(run);
		w.at = at, w.echo = echo, w.spare = spare;
		kept_since = std::min(kept_since, at);
	}
	static bool gone_by(uint64_t since, uint64_t now, uint64_t timeout) { return since <= now && now - since > timeout; }
	// What the asks kept were last looked at by, all of them: what says whether it is to have a value it lacks
	// (will_have)
	struct WillHave {
		int32_t shard;
		bool loaded, role, request;
		LaneRecord rec;
		Told told;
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
	// The asks kept (awaited), a name an asker waits for each. Who asks a node for what a step takes are its stage's
	// nodes and the next stage's; each waits, of the steps its own next steps are (steps_asked_ahead), for an input and
	// the handoff's sum and for an all-reduce's part and its sum, each whole or a slice. Who fills its log of this one's
	// (Lane::fill), of its stage, waits for what so many steps took, each its input, its rows, the handoff's sum, the
	// stage's all-reduces' and the head's; and who pulls a shard or a table, for the ranges on their way at once
	static constexpr uint64_t awaited_held = 128, names_a_step = 4, names_asked = steps_asked_ahead * names_a_step;
	static uint64_t awaited_most(const Layout &layout, const Terms &t)
	{
		size_t rounds = 0;
		for (const ModelShape::Stage &s : t.model.stages)
			rounds = std::max(rounds, s.allreduces.size());
		// a stage's nodes: its share of the layout's, and those sent to its shards since, one of each
		const uint64_t nodes = (uint64_t)((layout.N + layout.G - 1) / layout.G + layout.P), at_once = (uint64_t)t.link.givers_at_once();
		return nodes * ((uint64_t)t.lanes * (2 * names_asked + at_once * (rounds + 4)) + at_once + 1) * awaited_held;
	}
	// The values made for those that ask, held while they are asked for (Values::Kept::asked), of a lane's request: the
	// head's parts, a step's each; the tables' rows read for others, a step's of each stage that reads any (a step of
	// `tokens` tokens at most); a checkpoint read of its storage, of `checkpoint` bytes at most. Of the steps those that
	// ask are at: one of each shard of a stage asks this node (Graph::counterpart), for its next steps
	static uint64_t made_most(const Layout &layout, int tokens, const ValueBytes &b, uint64_t checkpoint)
	{
		const uint64_t C = (uint64_t)std::max(tokens, 1), steps = (uint64_t)layout.P * steps_asked_ahead;
		return steps * (8 + value_held) + (uint64_t)layout.table_stages.size() * steps * (C * b.rows_for_others + value_held) + checkpoint + value_held;
	}
	// ... and of the process: the ranges of shards' weights read for others, and the one read as one more copy
	static uint64_t ranges_most(const Terms &t) { return (ranges_read_most + 1) * (t.range_bytes + value_held); }
};

}	// namespace protocol
