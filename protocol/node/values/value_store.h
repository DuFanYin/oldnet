// A request's values at this node (ValueStore): one owner of each value's life here, from the first that is known of it
// to its going. Of each value: what is here whole (Value: its data, whether this node made it, when it had it, where
// it went from this node), and what is exchanged of it with the others (ValueExchange: its pieces coming, what the
// nodes asked about it answered, the pull of its pieces, the node asked for it, when something of it last came, the
// nodes promised it). The rules read them and change them through the store, and send, log and count nothing here.
//
// The two are kept apart, each where the rules look for it: what is here whole by step, as values come and go and
// retention walks the steps it can reach (Retain); what is exchanged by name, few at a time, walked in the names' order (a
// value's kind first). A value goes from both at once (drop, and each drop_* below).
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

#include "protocol/completed_checkpoint.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/pieces.h"
#include "protocol/relay.h"
#include "protocol/settings.h"
#include "protocol/value_roles.h"

namespace protocol {

// Where a value went from this node: a node, or a stage by multicast
struct Destination {
	bool stage = false;
	int32_t to = 0;		// the node, or the stage
	static Destination node(int x) { return Destination{ false, x }; }
	static Destination multicast(int g) { return Destination{ true, g }; }
	auto operator<=>(const Destination &) const = default;
};

// Where a value a node keeps went from this node (ValueDestinations): getting there's, which the rules that send it
// (Pushing, PullServing) write through the store (record_sent, push_went, push_leaves, carry_pushes) and read. It is the
// kept value's: it goes with the value, and a value kept in place of another starts with none.
struct ValueDestinations {
	// when its push left this node's link up (as this node reckons; 0: not pushed)
	uint64_t out() const { return out_; }
	// it went to d and is in flight until it leaves this node's link up: not sent there again before
	bool in_flight(Destination d, uint64_t now) const
	{
		auto a = sent.find(d);
		return a != sent.end() && now < a->second;
	}
	// this node's push of it went to d (Pushing to the late)
	bool pushed_to(Destination d) const { return pushed.count(d) > 0; }

private:
	friend class ValueStore;
	uint64_t out_ = 0;
	std::map<Destination, uint64_t> sent;	// where it went, and when it leaves this node's link up
	std::set<Destination> pushed;		// ... of them, where it was pushed
};

// A value a node keeps: what it is, whether this node made it and when it had it, as it was kept (what came, what this
// node made); and where it went from this node (dest)
struct Value {
	std::vector<char> data;
	int32_t pos = 0, T = 0;		// the step's position and tokens
	bool final = false;
	bool again = false;		// a stage's input: the step's StepJob::again, handed on
	bool mine = false;		// made here (a sum: this node's partial sum of it was)
	uint64_t born = 0;		// when this node had it
	ValueDestinations destinations;
};

// A token a node keeps, for the whole request
struct HeldToken {
	int32_t token = no_token;
	bool mine = false;		// made here
	uint64_t born = 0;		// when this node had it
	uint64_t made = 0;		// the attempt in which the last stage is known to have done the step
};

enum class PullReply : uint8_t {	// of a node that did not give a value pulled from it, as it says itself
	none,			// it said nothing
	not_yet,		// it can still make it, or was never to make it
	passed,			// it makes such values and its KV cache is beyond that value (able to progress or not): not kept, and
				// not made again in this attempt
	no_hope,		// it makes such values and has no KV cache that can progress, not beyond that value
	has,			// it has it (name_have): its pieces are pulled from one node that has it
	in_flight,			// ... and it is in flight from it (name_in_flight)
};

// a value waited for, by the answers to this node's pulls in this wait: one at least came
struct MissingValue {
	std::map<int, PullReply> answers;	// who answered without it, and how
	// the nodes that said straight (not passed on by another node) that they have it and that none of it is in
	// flight from them (PullReply::has): what they pushed of it to this node came before their answer, or is missing
	// (PullTiming::sender_passed)
	std::set<int> said_has;
	uint64_t in_flight_until = 0;	// said to be in flight from a node (PullReply::in_flight): until when, by that node's link up, and
					// missing_timeout_ms (0: none said)
	// a node said it has it
	bool one_has() const
	{
		return std::any_of(answers.begin(), answers.end(), [](const auto &a) { return a.second == PullReply::has; });
	}
};

// a value whose pieces are pulled: from one node at a time (the first of NodeContext::ask_order), the node, when, the
// pieces missing then, whether it was pulled from that node once more (nothing of it had come), and the nodes pulled
// from before that gave none
struct PiecePull {
	int node = -1;
	uint64_t t = 0;
	int missing = 0;
	bool again = false;
	bool round = false;	// pulled by piece from every node that can have it, none of it coming since: asked about as
				// a value of which nothing came (Pulling::ask), its lost value judged alike
	std::set<int> tried;
};

// What is exchanged of a value with the others (ValueExchange), each part while it lasts: its pieces coming, from the
// first until it is whole or no longer taken; in the wait (ValueWait), the answers about it and, of a group (an
// all-reduce's partial sums as one, ValueRoles::group), the node asked for it; the pull of its pieces while they still
// come; of a group, when something of it last came, kept missing_timeout_ms; the nodes promised it until it is made. Gone when
// none is left.
struct ValueExchange {
	std::optional<IncomingValue> incoming;
	std::optional<MissingValue> answers;
	std::optional<PiecePull> pull;
	int asked_of = -1;			// the node asked for it in this wait (PullMode::ask; -1: none)
	std::optional<uint64_t> last_in;	// when something of it last came
	std::map<int, bool> promised;		// the nodes promised it, and whether each asked for it
	bool empty() const { return !incoming && !answers && !pull && asked_of < 0 && !last_in && promised.empty(); }
};

class ValueStore {
public:
	// ---- what is here whole: the values, by step and of a step by name, each as long as Retain says (docs/protocol.md,
	// "Retain"), a sum standing for its partial sums; and the tokens, for the whole request

	// the values: how many; value n (nullptr: none); one it has
	size_t size() const { return count_; }
	const Value *of(const ValueName &n) const
	{
		auto s = steps_.find(n.step);
		if (s == steps_.end())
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
		for (const auto &[i, t] : steps_)
			for (size_t k = 0; k < t.names.size(); k++)
				f(t.names[k], *t.values[k]);
	}
	// of what stage `at` hands on (v_hidden), the value of the earliest step (nullptr: none)
	const ValueName *first_hidden(int32_t at) const
	{
		auto it = std::lower_bound(hidden_.begin(), hidden_.end(), ValueName{ v_hidden, 0, at, INT32_MIN });
		return it != hidden_.end() && it->allreduce == 0 && it->at == at ? &*it : nullptr;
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
	// what its record says (RequestStatus::tokens); those tokens (a coordinator it starts has them: CoordinatorStart)
	int32_t tokens_held(int32_t M) const;
	std::vector<int32_t> tokens_in_order(int32_t M) const;
	// the bytes of the values it holds, and the least step of one (INT32_MAX: none): kept as values come and go (every
	// event asks them, and a walk over the values grows with what a node keeps: Node::measure)
	uint64_t bytes() const { return bytes_; }
	int32_t first_step() const { return steps_.empty() ? INT32_MAX : steps_.begin()->first; }
	// of the values it made and holds (a sum: every node of its stage makes it), but the head's partial sums and sums,
	// each kind and `at` (a stage's, or a partial sum's shard) with how many: kept as values come and go (the node's
	// record says the stages they are of, OwnRecord::retained_stages)
	const std::map<std::pair<uint8_t, int32_t>, size_t> &made_of() const { return made_of_; }
	// The values watched: those the step being computed gathers at an all-reduce and makes of them (StepComputation's
	// plan; all of one step and all-reduce, a name there more than once where one segment's output is the next one's
	// input), and of each whether it is kept and its bytes, kept as values come and go (counted_in, counted_out): the
	// gathering reads them on every value that comes. Watched in place of those watched before (none: nothing).
	void watch(std::vector<ValueName> &&names);
	bool watched_held(size_t k) const { return watched_[k].held; }
	size_t watched_bytes(size_t k) const { return watched_[k].bytes; }	// (kept)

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
	// partial sums of the other shards it stands for (on shard `shard`), which go, kept or coming (drop)
	void came(const ValueName &n, Msg &&m, uint64_t now, const ValueRoles &r, int32_t shard);
	// value n, in place of one it had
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

	// Where value n, which it has, went: to d, in flight until `until` (as this node reckons when it leaves its link up)
	void record_sent(const ValueName &n, Destination d, uint64_t until) { held(n).destinations.sent[d] = until; }
	// ... pushed there (ValueDestinations::pushed_to)
	void push_went(const ValueName &n, Destination d, uint64_t until);
	// ... its push leaves this node's link up at t (ValueDestinations::out)
	void push_leaves(const ValueName &n, uint64_t t) { held(n).destinations.out_ = t; }
	// Pushing to the late: sum n stands for this node's partial sum p (ValueRoles::stands_for), so where that was pushed,
	// and when it went out, the sum was too; unless the sum was pushed itself (or p is gone)
	void carry_pushes(const ValueName &n, const ValueName &p);

	// ---- what comes in pieces: the values it takes and the checkpoints and KV caches it is given, from the first
	// piece until it is whole or no longer taken. What came is the evidence that a piece is missing (IncomingValue::passed,
	// missing; with what came after it from its senders: PullTiming::sender_passed) and that a node has the value (its pieces
	// came from it: IncomingValue::from); a checkpoint's or a KV cache's pieces are asked a window at a time
	// (IncomingValue::BulkPull; BulkPulling::ask_pieces).

	// what came of value n in pieces (nullptr: none)
	const IncomingValue *incoming_of(const ValueName &n) const
	{
		const ValueExchange *e = exchange(n);
		return e && e->incoming ? &*e->incoming : nullptr;
	}
	bool incoming(const ValueName &n) const { return incoming_of(n) != nullptr; }
	// the values coming, in the names' order: each (name, what came of it)
	class Incoming;
	Incoming all_incoming() const;
	bool none_incoming() const;
	// A piece of value n, or of a checkpoint or a KV cache, came (m.h.part != 0), from from.src: put together with
	// those that came. A checkpoint's or a KV cache's pieces are of one node's copy: of another's they are not taken; the
	// first is its giver's burst, the rest asked the way it came. Its first piece said until when the rest would have
	// left its sender (in flight: until). Whole: m holds the whole value, and what came of it goes.
	struct PieceCame {
		enum class Outcome {
			other_copy,	// a checkpoint's or a KV cache's piece of another node's copy: not taken
			wrong,		// a piece that does not fit (IncomingValue::PieceOutcome::wrong)
			again,		// one it had
			added,		// one it lacked
			whole,		// its last missing one: m is the whole value
		} outcome;
		bool newly_missing = false;	// of a value (AGAIN, NEW): pieces it now knows missing, or its parity came with
						// pieces lost (they waited for it): pulled at once
		uint64_t trip = 0;		// of a checkpoint or a KV cache (NEW): the trip it times (IncomingValue::came)
	};
	PieceCame piece(const ValueName &n, Msg &m, const ReturnPath &from, uint64_t now, const Link &link);
	// what came of n in pieces goes (its pull stays, while the wait may pull it again: pieces_dropped)
	void drop_incoming(const ValueName &n);
	// its giver said the pieces of n asked wait on its link up until t (of n coming from src)
	void source_told(const ValueName &n, int src, uint64_t t);
	// up to k pieces of checkpoint or KV cache n to ask now (IncomingValue::ask)
	PullItem ask_pieces(const ValueName &n, int k, uint64_t now, int &asked_again) { return ex(n).incoming->ask(n, k, now, asked_again); }
	// nothing came of n for a while: every piece asked and not come is missing (IncomingValue::all_missing)
	void all_missing(const ValueName &n) { ex(n).incoming->all_missing(); }

	// ---- the promises: the nodes that asked about a value this node makes, before it made it, while in flight to it,
	// and whether they asked for it (PullMode::ask): told when it is made. So the node that asked learns of it when it is
	// made, without asking again and again. A promise lapses when the KV cache goes or passes the step without it; one
	// of no KV cache (the head's partial sum of a stage before the last), once the last stage has done the step
	// (drop_head_values).

	// the values promised, in the names' order: each (name, the nodes promised it and whether each asked for it)
	class Promised;
	Promised all_promised() const;
	// node x asked about value n (ask: for it), and this node promises it: the promises of its KV cache's steps up to
	// done lapse first (its KV cache passed them without them)
	void promise(const ValueName &n, int x, bool ask, int32_t done, const ValueRoles &r);
	// value n is made: who was promised it, and whether each asked for it; the promises of it go
	std::map<int, bool> take_promises(const ValueName &n);
	// the KV cache goes: the promises of what it would have made (all: every one; else those of no KV cache stay)
	void kv_cache_dropped(bool all, const ValueRoles &r);

	// ---- what the wait learned of each value (ValueWait: what it waits for, and since when)

	// the answers about value n (nullptr: none came)
	const MissingValue *missing(const ValueName &n) const
	{
		const ValueExchange *e = exchange(n);
		return e && e->answers ? &*e->answers : nullptr;
	}
	// how node x answered about value n (0: it did not)
	PullReply reply(const ValueName &n, int x) const;
	// a node said it has value n
	bool one_has(const ValueName &n) const
	{
		const MissingValue *m = missing(n);
		return m && m->one_has();
	}
	// node x said straight it has value n, none of it in flight from it
	bool said_has(const ValueName &n, int x) const
	{
		const MissingValue *m = missing(n);
		return m && m->said_has.count(x);
	}
	// a node said value n is in flight here, and its time has not passed
	bool said_in_flight(const ValueName &n, const NodeClock &clock) const
	{
		const MissingValue *m = missing(n);
		return m && m->in_flight_until && !clock.reached(m->in_flight_until);
	}
	// the pull of the pieces of value t (as pulled: ValueWait::pulled_as; nullptr: none)
	const PiecePull *piece_pull(const ValueName &t) const
	{
		const ValueExchange *e = exchange(t);
		return e && e->pull ? &*e->pull : nullptr;
	}
	// a value of group grp (ValueRoles::group) coming from node x answers this node's ask: x was asked for it (PullMode::ask)
	// or pulled its pieces
	bool answers_ask(const ValueName &grp, int x, const ValueRoles &r) const;
	// the node asked for value grp (an all-reduce's partial sums: their group) in this wait (-1: none)
	int asked_of(const ValueName &grp) const
	{
		const ValueExchange *e = exchange(grp);
		return e ? e->asked_of : -1;
	}
	// when something of group grp last came (none: not lately)
	std::optional<uint64_t> last_in(const ValueName &grp) const
	{
		const ValueExchange *e = exchange(grp);
		return e ? e->last_in : std::nullopt;
	}

	// a value of group grp (ValueRoles::group), or a piece of it, came now
	void came_of(const ValueName &grp, uint64_t now) { ex(grp).last_in = now; }
	// of the nodes asked about value grp, x is asked for it (PullMode::ask)
	void ask_for(const ValueName &grp, int x) { ex(grp).asked_of = x; }
	// node x answered about value n without it: a (until: how long it said n is in flight from it, of PullReply::in_flight;
	// straight: not passed on by another node). True when its answer changed
	bool answer(const ValueName &n, int x, PullReply a, bool straight, uint64_t until);
	// The last pull of value t's pieces (from PiecePull::node) has had its time, with `missing` of its pieces missing
	// now (INT32_MAX: none came) and came_from_it whether pieces came from that node: true when it is pulled from that
	// node once more (ValueWait's reasons)
	bool last_pull_over(const ValueName &t, int missing, bool came_from_it);
	// every node that can have value t was pulled from: from the first again, and asked about as of everyone
	void round_done(const ValueName &t);
	// value t's pieces are pulled from node x now, `missing` of them missing (again: from that node once more)
	void pulling_from(const ValueName &t, int x, bool again, int missing, uint64_t now);
	// value t was asked of node x, of those that hold it (BulkPulling::checkpoint_asked)
	void tried(const ValueName &t, int x) { pull_of(t).tried.insert(x); }
	// the pieces of value t that came went: its pull with them
	void pieces_dropped(const ValueName &t);
	// What the wait learned goes, as what it waits for changed (now): the answers and the node asked for each; the pulls
	// of what is not coming; when a value came, after missing_timeout_ms
	void wait_changed(uint64_t now, const Settings &set);

	// ---- the values' going, from both at once

	// value n goes: what is here of it and what came of it in pieces (its promises and the wait's stay)
	void drop(const ValueName &n);
	// Retain: what goes, by the lowest progress (lowest_progress) and the step this node works from
	// (done: its KV cache's, or with none the start's it takes; M: the prompt's steps) (value_store.cpp tells what);
	// what comes of the steps up to done goes too (a checkpoint stays: of no step of the node's)
	void drop_outside_retention(int32_t low_watermark, int32_t done, int32_t M, const ValueRoles &r, const Settings &set);
	// the head's values of no KV cache, by the last stage's steps alone (on a node of a stage before the last): kept,
	// coming, promised
	void drop_head_values(int32_t top, int32_t M, const ValueRoles &r, const Settings &set);
	// every value goes, kept or coming (its tokens stay, and the checkpoints coming: they go by themselves,
	// drop_checkpoints): a new attempt, or the request over
	void drop_values();
	// the checkpoints coming of the steps the request no longer keeps
	void drop_checkpoints(const CheckpointRetention &kept);
	// all-reduce `allreduce` of step `step` has its sum here: the other shards' partial sums of it go, and shard
	// `shard`'s own of every other all-reduce (its own of this one stays until the next has its sum); on a node of a
	// stage before the last (not last_stage), the partial sums of the head stay (of no step of its own). Of what comes,
	// its partial sums and sums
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
	std::map<int32_t, Step> steps_;		// by step: those with a value
	size_t count_ = 0;			// values
	std::map<int32_t, HeldToken> ys;	// every token, by the step that gives it
	uint64_t bytes_ = 0;			// of the values' data
	struct Watched {
		ValueName n;
		bool held = false;
		size_t bytes = 0;
	};
	std::vector<Watched> watched_;		// watch
	std::vector<ValueName> hidden_;		// the names of what the stages hand on (v_hidden), in name order: by
						// stage, then step (first_hidden: across the steps, which the values
						// are kept by)
	std::map<std::pair<uint8_t, int32_t>, size_t> made_of_;	// made_of
	std::map<ValueName, ValueExchange> exchanged_;	// by name: what is exchanged of each

	Value &held(const ValueName &n) { return const_cast<Value &>(at(n)); }	// value n, which it has, to change
	const ValueExchange *exchange(const ValueName &n) const
	{
		auto it = exchanged_.find(n);
		return it != exchanged_.end() ? &it->second : nullptr;
	}
	ValueExchange &ex(const ValueName &n) { return exchanged_[n]; }
	PiecePull &pull_of(const ValueName &t)
	{
		std::optional<PiecePull> &p = ex(t).pull;
		if (!p)
			p.emplace();
		return *p;
	}
	// the parts of the exchanged values that f(name, exchange) clears: a value none is left of goes
	template <class F> void clear_where(F &&f)
	{
		for (auto it = exchanged_.begin(); it != exchanged_.end();) {
			f(it->first, it->second);
			it = it->second.empty() ? exchanged_.erase(it) : std::next(it);
		}
	}
	// every value goes in and out through these, which count it (count_, bytes_, made_of_), say it of the values
	// watched and keep hidden_; one that goes out, not in another's place (gone), is told dropped in a change (Dropping)
	void counted_in(const ValueName &n, const Value &v);
	void counted_out(const ValueName &n, const Value &v, bool gone = true);
	std::function<void(const std::vector<ValueName> &)> tell_drops_;	// (tell_drops)
	std::vector<ValueName> dropping_;	// ... the values gone in the change being made
	int changes_ = 0;			// ... the changes being made, one within another
	// a change that drops values: what goes in it, told at the end of the outermost
	struct Dropping {
		ValueStore &s;
		explicit Dropping(ValueStore &s) : s(s) { s.changes_++; }
		~Dropping()
		{
			if (--s.changes_ == 0 && !s.dropping_.empty()) {
				s.tell_drops_(s.dropping_);
				s.dropping_.clear();
			}
		}
	};
	// the values of the steps up to `last` (all: INT32_MAX) that f(name, value) says go, gone
	template <class F> void erase_where(F &&f, int32_t last = INT32_MAX)
	{
		for (auto s = steps_.begin(); s != steps_.end() && s->first <= last;) {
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
			s = kept ? std::next(s) : steps_.erase(s);
		}
	}
};

// The values coming, in the names' order: each (name, what came of it), as a range of the exchanged values that have
// pieces coming
class ValueStore::Incoming {
public:
	using Map = std::map<ValueName, ValueExchange>;
	class iterator {
	public:
		iterator(Map::const_iterator it, Map::const_iterator end) : it(it), end(end) { skip(); }
		std::pair<const ValueName &, const IncomingValue &> operator*() const { return { it->first, *it->second.incoming }; }
		iterator &operator++()
		{
			++it;
			skip();
			return *this;
		}
		bool operator!=(const iterator &o) const { return it != o.it; }

	private:
		Map::const_iterator it, end;
		void skip()
		{
			while (it != end && !it->second.incoming)
				++it;
		}
	};
	explicit Incoming(const Map &m) : m(m) {}
	iterator begin() const { return iterator(m.begin(), m.end()); }
	iterator end() const { return iterator(m.end(), m.end()); }

private:
	const Map &m;
};
inline ValueStore::Incoming ValueStore::all_incoming() const
{
	return Incoming(exchanged_);
}
inline bool ValueStore::none_incoming() const
{
	return !(all_incoming().begin() != all_incoming().end());
}

// The values promised, in the names' order: each (name, the nodes promised it and whether each asked for it)
class ValueStore::Promised {
public:
	using Map = std::map<ValueName, ValueExchange>;
	class iterator {
	public:
		iterator(Map::const_iterator it, Map::const_iterator end) : it(it), end(end) { skip(); }
		std::pair<const ValueName &, const std::map<int, bool> &> operator*() const { return { it->first, it->second.promised }; }
		iterator &operator++()
		{
			++it;
			skip();
			return *this;
		}
		bool operator!=(const iterator &o) const { return it != o.it; }

	private:
		Map::const_iterator it, end;
		void skip()
		{
			while (it != end && it->second.promised.empty())
				++it;
		}
	};
	explicit Promised(const Map &m) : m(m) {}
	iterator begin() const { return iterator(m.begin(), m.end()); }
	iterator end() const { return iterator(m.end(), m.end()); }

private:
	const Map &m;
};
inline ValueStore::Promised ValueStore::all_promised() const
{
	return Promised(exchanged_);
}

}	// namespace protocol
