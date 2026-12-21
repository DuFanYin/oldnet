// A request's values at this node (ValueStore): the spec's values, from a value's coming or making here to its going.
// Of each value what is here whole (Value: its data, whether this node made it, when it had it, which copy of it
// this is); the tokens, for the whole request; and what is counted of them as they come and go (their bytes, what
// this node made, what the stages hand on, the values watched). What is exchanged of a value with the others is
// theirs: the answers about it the wait's (ValueAnswers), its pieces coming, their pulls, the node asked for it and
// when it last came delivery's (Receiving), the nodes promised it and where it went (Promises, Sent). The rules
// read the values and change them through the store, and send, log and count nothing here.
#pragma once
#include <algorithm>
#include <compare>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/msg.h"
#include "protocol/pieces.h"
#include "protocol/settings.h"
#include "protocol/value_roles.h"

namespace protocol {

// A value a node keeps: what it is, whether this node made it and when it had it, as it was kept (what came, what this
// node made); and which instance of it this is: each value kept, in place of another or anew, is an instance of its own, by
// which what is of it elsewhere is known to be of it (Sent)
struct Value {
	Bytes data;
	int32_t pos = 0, T = 0;		// the step's position and tokens
	bool final = false;
	bool again = false;		// a stage's input: the step's StepJob::again, handed on
	bool mine = false;		// made here (a sum: this node's partial sum of it was)
	uint64_t born = 0;		// when this node had it
	uint64_t instance = 0;		// which instance (given as it is kept: ValueStore::put)
};

// A token a node keeps, for the whole request
struct HeldToken {
	int32_t token = no_token;
	bool mine = false;		// made here
	uint64_t born = 0;		// when this node had it
	uint64_t made = 0;		// the attempt in which the last stage is known to have done the step
};

class ValueStore {
public:
	// how often a value went out or another was kept in its place: what was true of the values kept is true still while
	// this is unchanged
	uint64_t outs() const { return outs_; }
	// ---- what is here whole: the values, by step and of a step by name, each as long as Retain says (docs/protocol.md,
	// "Retain"), a sum standing for its partial sums; and the tokens, for the whole request

	// the values: how many; value n (nullptr: none); one it has
	size_t size() const { return count; }
	const Value *of(const ValueName &n) const
	{
		auto s = steps.find(n.step);
		if (s == steps.end())
			return nullptr;
		const Step &t = s->second;
		auto it = std::lower_bound(t.names.begin(), t.names.end(), n);
		return it != t.names.end() && *it == n ? t.values[(size_t)(it - t.names.begin())].get() : nullptr;
	}
	bool has(const ValueName &n) const { return of(n) != nullptr; }
	const Value &at(const ValueName &n) const	// one it has
	{
		const Value *v = of(n);
		if (!v)
			std::abort();
		return *v;
	}
	// each value, f(its name, it): by step, of a step by name
	template <class F> void each(F &&f) const
	{
		for (const auto &[i, t] : steps)
			for (size_t k = 0; k < t.names.size(); k++)
				f(t.names[k], *t.values[k]);
	}
	// of what stage `at` hands on (v_hidden), the value of the earliest step (nullptr: none)
	const ValueName *first_hidden(int32_t at) const
	{
		auto it = std::lower_bound(hidden.begin(), hidden.end(), ValueName{ v_hidden, 0, at, INT32_MIN });
		return it != hidden.end() && it->allreduce == 0 && it->at == at ? &*it : nullptr;
	}
	// the tokens, by the step that gives each
	const std::map<int32_t, HeldToken> &tokens() const { return ys; }
	const HeldToken *token(int32_t i) const
	{
		auto it = ys.find(i);
		return it == ys.end() ? nullptr : &it->second;
	}
	// the token of step i (no_token: none)
	int32_t token_of(int32_t i) const
	{
		auto it = ys.find(i);
		return it == ys.end() ? no_token : it->second.token;
	}
	// how many generated tokens it holds, in order from the first (M: the prompt's steps; none while they are not known):
	// what its record says (RequestStatus::tokens), read with every record (runs: one lookup, whatever the steps);
	// those tokens (a coordinator it starts has them: CoordinatorStart)
	int32_t tokens_held(int32_t M) const;
	std::vector<int32_t> tokens_in_order(int32_t M) const;
	// the bytes of the values it holds, and the least step of one (INT32_MAX: none): kept as values come and go (every
	// event asks them, and a walk over the values grows with what a node keeps: Node::measure)
	uint64_t bytes() const { return bytes_; }
	int32_t first_step() const { return steps.empty() ? INT32_MAX : steps.begin()->first; }
	// of the values it made and holds (a sum: every node of its adding stage makes it), but the head's partial sums and
	// sums, each kind and where it was made (made_on: a partial sum's shard, a sum's adding stage, what a stage hands on's
	// stage) with how many: kept as values come and go (the node's record says the stages they are of,
	// OwnRecord::retained_stages)
	const std::map<std::pair<uint8_t, int32_t>, size_t> &made_of() const { return made_of_; }
	static std::pair<uint8_t, int32_t> made_on(const ValueName &n)
	{
		return { n.kind, n.kind == v_sum ? ValueRoles::adding_stage_of(n.at, n.allreduce) : n.at };
	}
	// The values watched: those the step being computed gathers at an all-reduce and makes of them (StepComputation's
	// plan; all of one step and all-reduce, a name there more than once where one segment's output is the next one's
	// input), and of each whether it is kept and its bytes, kept as values come and go (counted_in, counted_out): the
	// gathering reads them on every value that comes. Watched in place of those watched before (none: nothing).
	void watch(std::vector<ValueName> &&names);
	bool watched_held(size_t k) const { return watched[k].held; }
	size_t watched_bytes(size_t k) const { return watched[k].bytes; }	// (kept)

	// The token of step `step` came, or this node made it (mine), known in attempt `made` to have been done by the last
	// stage (0: not known), in the request's attempt `attempt`: kept for the whole request. It is news when the last stage
	// is first known to have done the step in this attempt (it says how far the last stage is): then this node had it now.
	// wrong: another token for the step than the one kept (had). fresh: the step's token was not here.
	struct TokenIn {
		bool wrong = false;
		int32_t had = no_token;
		bool news = false;
		bool fresh = false;
	};
	TokenIn set_token(int32_t step, int32_t token, uint64_t made, bool mine, uint64_t attempt, uint64_t now);
	// Value n came whole in m (its bytes taken), now: kept, in place of one it had. A sum takes the place of the
	// partial sums of the other shards it stands for (on shard `shard`), which go (drop; what comes of them goes too,
	// told by the loop)
	void came(const ValueName &n, Msg &&m, uint64_t now, const ValueRoles &r, int32_t shard);
	// value n, in place of one it had: a copy of its own
	const Value &put(const ValueName &n, Value &&v);
	// value n, unless it has one: then that one stays (false)
	std::pair<const Value &, bool> try_put(const ValueName &n, Value &&v)
	{
		if (const Value *had = of(n))
			return { *had, false };
		return { put(n, std::move(v)), true };
	}
	// value n, which it has, taken out to be used: it goes
	Value take(const ValueName &n);
	// sum n, which it has, counts as made here from now (this node's partial sum of it is computed), unless it did
	void made_here(const ValueName &n, uint64_t now);

	// ---- the values' going (what comes of them goes with them: Receiving, told by the loop)

	// value n goes, if it has it
	void drop(const ValueName &n);
	// Retain: what goes, by the low watermark (PeerRecords::low_watermark) and the step this node works from
	// (done: its KV cache's, or with none the start's it takes; M: the prompt's steps) (value_store.cpp tells what)
	void drop_outside_retention(int32_t low_watermark, int32_t done, int32_t M, const ValueRoles &r, const Settings &set);
	// the head's values of no KV cache, by the last stage's steps alone (on a node of a stage before the last)
	void drop_head_values(int32_t last_stage_progress, int32_t M, const ValueRoles &r, const Settings &set);
	// every value goes (its tokens stay): a new attempt, or the request over
	void drop_values();
	// all-reduce `allreduce` of step `step` has its sum here: the other shards' partial sums of it go, and shard
	// `shard`'s own of every other all-reduce (its own of this one stays until the next has its sum); on a node of a
	// stage before the last (not last_stage), the partial sums of the head stay (of no step of its own), and shard
	// `shard`'s own of the handoff (the next stage's). Of what comes, its partial sums and sums
	void allreduce_done(int32_t step, uint32_t allreduce, int32_t shard, bool last_stage);
	// For the trace (Drop): f is told the values that go, those of each of came, take, drop, drop_outside_retention, drop_head_values and
	// allreduce_done at once (what drop_values drops is the request's new attempt or end, said as those; one put in
	// another's place is no drop)
	void tell_drops(std::function<void(const std::vector<ValueName> &)> f) { tell_drops_ = std::move(f); }

private:
	// a step's values: their names in order, and each value (where it was put, while it is kept)
	struct Step {
		std::vector<ValueName> names;
		std::vector<std::unique_ptr<Value>> values;
	};
	std::map<int32_t, Step> steps;		// by step: those with a value
	size_t count = 0;			// values
	std::map<int32_t, HeldToken> ys;	// every token, by the step that gives it
	std::map<int32_t, int32_t> runs;	// ys's runs of consecutive steps: the first step, and the one after the last
	uint64_t bytes_ = 0;			// of the values' data
	struct Watched {
		ValueName n;
		bool held = false;
		size_t bytes = 0;
	};
	std::vector<Watched> watched;		// watch
	std::vector<ValueName> hidden;		// the names of what the stages hand on (v_hidden), in name order: by
						// stage, then step (first_hidden: across the steps, which the values
						// are kept by)
	std::map<std::pair<uint8_t, int32_t>, size_t> made_of_;	// made_of
	uint64_t instances = 0;		// the instances kept so far (Value::instance)
	uint64_t outs_ = 0;		// (outs)
	// drop_outside_retention's last walk, by what it walked, and the least step of a value kept since (put): every
	// value it left would stay again while these are as they were and none kept since is of a step it walks (a value
	// made here since only stays longer: made_here)
	struct RetentionWalk {
		int32_t low_watermark = 0, done = 0, M = 0, shard = 0;
		bool operator==(const RetentionWalk &) const = default;
	};
	std::optional<RetentionWalk> walked;
	int32_t least_kept_since = INT32_MAX;

	Value &held(const ValueName &n) { return const_cast<Value &>(at(n)); }	// value n, which it has, to change
	// every value goes in and out through these, which count it (count, bytes_, made_of_), say it of the values
	// watched and keep hidden; one that goes out, not in another's place (gone), is told dropped in a change (Dropping)
	void counted_in(const ValueName &n, const Value &v);
	void counted_out(const ValueName &n, const Value &v, bool gone = true);
	std::function<void(const std::vector<ValueName> &)> tell_drops_;	// (tell_drops)
	std::vector<ValueName> dropping;	// ... the values gone in the change being made
	int changes = 0;			// ... the changes being made, one within another
	// a change that drops values: what goes in it, told at the end of the outermost
	struct Dropping {
		ValueStore &s;
		explicit Dropping(ValueStore &s) : s(s) { s.changes++; }
		~Dropping()
		{
			if (--s.changes == 0 && !s.dropping.empty()) {
				s.tell_drops_(s.dropping);
				s.dropping.clear();
			}
		}
	};
	// the values of the steps up to `last` (all: INT32_MAX) that f(name, value) says go, gone
	template <class F> void erase_where(F &&f, int32_t last = INT32_MAX)
	{
		for (auto s = steps.begin(); s != steps.end() && s->first <= last;) {
			Step &t = s->second;
			size_t kept = 0;
			for (size_t k = 0; k < t.names.size(); k++) {
				if (f(t.names[k], *t.values[k])) {
					counted_out(t.names[k], *t.values[k]);
					continue;
				}
				if (kept != k) {
					t.names[kept] = t.names[k];
					t.values[kept] = std::move(t.values[k]);
				}
				kept++;
			}
			t.names.resize(kept);
			t.values.resize(kept);
			s = kept ? std::next(s) : steps.erase(s);
		}
	}
};

}	// namespace protocol
