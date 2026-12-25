// What others ask of an endpoint and it does not hold yet: what it is to make or read for them (jobs), and their asks
// kept until it has what they asked. What goes of these by time alone is looked for when the earliest may have gone.
// It knows the names and who asked, not how a value is made nor whether it will be: who owns one says.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>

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
// periods after it was last said (Timing::asks_kept_for) or once it makes it no more: the window asked and when
struct Awaited {
	uint32_t off = 0, len = 0;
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
	// an ask is kept: of `from`, for n
	void keep(const Name &n, int32_t from, const Awaited &w)
	{
		awaited[n][from] = w;
		kept_since = std::min(kept_since, w.at);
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
	// An ask kept, a name others asked of it and wait for, by asker (awaited); and the most such names an asker waits
	// for at once: a step's inputs and all-reduces' values, and a value it makes for it (the head's part, rows, a
	// checkpoint, weights). The asks kept of this many askers
	static constexpr uint64_t awaited_held = 96, awaited_names = 16;
	static uint64_t awaited_most(uint64_t askers) { return askers * awaited_names * awaited_held; }
	// The values made for those that ask, held while they are asked for (Values::Kept::asked), of a lane's request: the
	// head's parts, a step's each; the tables' rows read for others, a step's of each stage that reads any (a step of
	// `tokens` tokens at most); a checkpoint read of its storage, of `checkpoint` bytes at most
	static uint64_t made_most(const Layout &layout, const RequestTerms &t, int tokens, const ValueBytes &b, uint64_t checkpoint)
	{
		const uint64_t C = (uint64_t)std::max(tokens, 1), steps = (uint64_t)std::max(t.retention_steps + t.steps_in_flight, 1);
		return steps * (8 + value_held) + (uint64_t)layout.table_stages.size() * steps * (C * b.rows_for_others + value_held) + checkpoint + value_held;
	}
	// ... and of the process: the ranges of shards' weights read for others, and the one read as one more copy
	static uint64_t ranges_most(const Terms &t) { return (ranges_read_most + 1) * (t.range_bytes + value_held); }
};

}	// namespace protocol
