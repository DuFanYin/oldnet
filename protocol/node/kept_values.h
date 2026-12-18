// A request's values at this node as their giver: what it keeps of them (KeptValues: the values, the tokens, where each
// value went), the nodes it promised one it has yet to make (Promises), and those its pushes do not reach, which it
// pushes to as well for a while (LateReceivers). The rules that give (Pushing, PullServing) read them and send.
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <compare>
#include <cstdint>
#include <map>
#include <memory>
#include <cstdlib>
#include <set>
#include <utility>
#include <vector>

#include "protocol/msg.h"
#include "protocol/node/value_roles.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

// Where a value went from this node: a node, or a stage by multicast
struct Dest {
	bool stage = false;
	int32_t to = 0;		// the node, or the stage
	static Dest node(int x) { return Dest{ false, x }; }
	static Dest multicast(int g) { return Dest{ true, g }; }
	auto operator<=>(const Dest &) const = default;
};

// Where a value a node keeps went from this node (ValueDestinations): getting there's, which the rules that send it
// (Pushing, PullServing) write through KeptValues (gone_to, push_went, push_leaves, carry_pushes) and read. It is the
// kept value's: it goes with the value, and a value kept in place of another starts with none.
struct ValueDestinations {
	// when its push left this node's link up (as this node reckons; 0: not pushed)
	uint64_t out() const { return out_; }
	// it went to d and is on its way until it leaves this node's link up: not sent there again before
	bool on_its_way(Dest d, uint64_t now) const
	{
		auto a = sent.find(d);
		return a != sent.end() && now < a->second;
	}
	// this node's push of it went to d (Pushing to the late)
	bool pushed_to(Dest d) const { return pushed.count(d) > 0; }

private:
	friend class KeptValues;
	uint64_t out_ = 0;
	std::map<Dest, uint64_t> sent;	// where it went, and when it leaves this node's link up
	std::set<Dest> pushed;		// ... of them, where it was pushed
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
	ValueDestinations dest;
};

// A token a node keeps, for the whole request
struct KeptToken {
	int32_t token = NO_TOKEN;
	bool mine = false;		// made here
	uint64_t born = 0;		// when this node had it
	uint64_t made = 0;		// the attempt in which the last stage is known to have done the step
};

// What the node keeps (KeptValues): the request's values whole, by name (Value: a sum stands for its partial sums), and
// its tokens (KeptToken), each as long as Keep says (docs/protocol.md, "Keep"); of each value, where it went from this
// node, as the rules that send it say (gone_to, push_went, push_leaves, carry_pushes). What came of a value in pieces is
// IncomingValues' (value_wait.h).
//
// The values are kept by step, as they come and go: a step's names in order, and their values (each where it was put,
// while it is kept). A value is found by its step, then its name among the step's few; the values of the steps a trim
// can reach are all it walks.
class KeptValues {
public:
	// the values: how many; value n (nullptr: none); one it has
	size_t size() const { return count_; }
	const Value *of(const ValueName &n) const
	{
		auto s = steps_.find(n.step);
		if (s == steps_.end())
			return nullptr;
		const Step &t = s->second;
		auto it = std::lower_bound(t.names.begin(), t.names.end(), n);
		return it != t.names.end() && *it == n ? t.vals[(size_t)(it - t.names.begin())].get() : nullptr;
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
				f(t.names[k], *t.vals[k]);
	}
	// of what stage `at` hands on (V_HIDDEN), the value of the earliest step (nullptr: none)
	const ValueName *first_hidden(int32_t at) const
	{
		auto it = std::lower_bound(hidden_.begin(), hidden_.end(), ValueName{ V_HIDDEN, 0, at, INT32_MIN });
		return it != hidden_.end() && it->allreduce == 0 && it->at == at ? &*it : nullptr;
	}
	// the tokens, by the step that gives each
	const std::map<int32_t, KeptToken> &tokens() const { return ys; }
	const KeptToken *token(int32_t i) const
	{
		auto it = ys.find(i);
		return it == ys.end() ? nullptr : &it->second;
	}
	// the token of step i (NO_TOKEN: none)
	int32_t token_of(int32_t i) const
	{
		auto it = ys.find(i);
		return it == ys.end() ? NO_TOKEN : it->second.token;
	}

	// The token of step `step` came, or this node made it (mine), known in attempt `made` to have been done by the last
	// stage (0: not known), in the request's attempt `attempt`: kept for the whole request. It is news when the last stage
	// is first known to have done the step in this attempt (it says how far the last stage is): then this node had it now.
	// wrong: another token for the step than the one kept (had).
	struct TokenIn {
		bool wrong = false;
		int32_t had = NO_TOKEN;
		bool news = false;
	};
	TokenIn set_token(int32_t step, int32_t token, uint64_t made, bool mine, uint64_t attempt, uint64_t now);
	// Value n came whole in m (its bytes taken), now: kept, in place of one it had. A sum takes the place of the partial
	// sums of the other shards it stands for, which go: they are returned (on shard `shard`)
	std::vector<ValueName> came(const ValueName &n, Msg &&m, uint64_t now, const ValueRoles &r, int32_t shard);
	// value n, in place of one it had
	const Value &keep(const ValueName &n, Value &&v) { return put(n, std::move(v)); }
	// value n, unless it has one: then that one stays (false)
	std::pair<const Value &, bool> try_keep(const ValueName &n, Value &&v)
	{
		if (const Value *had = of(n))
			return { *had, false };
		return { put(n, std::move(v)), true };
	}
	// value n, which it has, taken out to be used: it goes
	Value take(const ValueName &n);
	void drop(const ValueName &n);
	// the bytes of the values it holds, and the least step of one (INT32_MAX: none): kept as values come and go (every
	// event asks them, and a walk over the values grows with what a node keeps: Node::measure)
	uint64_t bytes() const { return bytes_; }
	// of the values it made and holds (a sum: every node of its stage makes it), but the head's partial sums and sums,
	// each kind and `at` (a stage's, or a partial sum's shard) with how many: kept as values come and go (the node's
	// record says the stages they are of, OwnRecord::kept_stages)
	const std::map<std::pair<uint8_t, int32_t>, size_t> &made_of() const { return made_of_; }
	int32_t first_step() const { return steps_.empty() ? INT32_MAX : steps_.begin()->first; }
	// The values watched: those the step being computed gathers at an all-reduce and makes of them (StepComputation's
	// plan; all of one step and all-reduce, a name there more than once where one segment's output is the next one's
	// input), and of each whether it is kept and its bytes, kept as values come and go (counted_in, counted_out): the
	// gathering reads them on every value that comes. Watched in place of those watched before (none: nothing).
	void watch(std::vector<ValueName> &&names);
	bool watched_kept(size_t k) const { return watched_[k].kept; }
	size_t watched_bytes(size_t k) const { return watched_[k].bytes; }	// (kept)
	// sum n, which it has, counts as made here from now (this node's partial sum of it is computed), unless it did
	void made_here(const ValueName &n, uint64_t now);

	// Where value n, which it has, went: to d, on its way until `until` (as this node reckons when it leaves its link up)
	void gone_to(const ValueName &n, Dest d, uint64_t until) { kept(n).dest.sent[d] = until; }
	// ... pushed there (ValueDestinations::pushed_to)
	void push_went(const ValueName &n, Dest d, uint64_t until);
	// ... its push leaves this node's link up at t (ValueDestinations::out)
	void push_leaves(const ValueName &n, uint64_t t) { kept(n).dest.out_ = t; }
	// Pushing to the late: sum n stands for this node's partial sum p (ValueRoles::stands_for), so where that was pushed,
	// and when it went out, the sum was too; unless the sum was pushed itself (or p is gone)
	void carry_pushes(const ValueName &n, const ValueName &p);

	// Keep (the window): what goes, by the least of the shards' fronts (least_front) and the step this node works from
	// (done: its state's, or with none the start's it takes; M: the prompt's steps) (kept_values.cpp tells what)
	void trim(int32_t least_front, int32_t done, int32_t M, const ValueRoles &r, const Settings &set);
	// the head's values of no state, by the last stage's steps alone (on a node of a stage before the last)
	void trim_heads(int32_t top, int32_t M, const ValueRoles &r, const Settings &set);
	// every value goes (its tokens stay): a new attempt, or the request over
	void drop_values();
	// all-reduce `allreduce` of step `step` has its sum here: the other shards' partial sums of it go, and shard
	// `shard`'s own of every other all-reduce (its own of this one stays until the next has its sum); on a node of a
	// stage before the last (not last_stage), the partial sums of the head stay (of no step of its own)
	void allreduce_done(int32_t step, uint32_t allreduce, int32_t shard, bool last_stage);

private:
	friend struct ::ProtocolTest;
	// a step's values: their names in order, and each value (where it was put, while it is kept)
	struct Step {
		std::vector<ValueName> names;
		std::vector<std::unique_ptr<Value>> vals;
	};
	std::map<int32_t, Step> steps_;		// by step: those with a value
	size_t count_ = 0;			// values
	std::map<int32_t, KeptToken> ys;	// every token, by the step that gives it
	uint64_t bytes_ = 0;			// of the values' data
	struct Watched {
		ValueName n;
		bool kept = false;
		size_t bytes = 0;
	};
	std::vector<Watched> watched_;		// watch
	std::vector<ValueName> hidden_;		// the names of what the stages hand on (V_HIDDEN), in name order: by
						// stage, then step (first_hidden: across the steps, which the values
						// are kept by)
	std::map<std::pair<uint8_t, int32_t>, size_t> made_of_;	// made_of
	Value &kept(const ValueName &n) { return const_cast<Value &>(at(n)); }	// value n, which it has, to change
	// every value goes in and out through these, which count it (count_, bytes_, made_of_), say it of the values
	// watched and keep hidden_
	void counted_in(const ValueName &n, const Value &v);
	void counted_out(const ValueName &n, const Value &v);
	const Value &put(const ValueName &n, Value &&v);
	// the values of the steps up to `last` (all: INT32_MAX) that f(name, value) says go, gone
	template <class F> void erase_where(F &&f, int32_t last = INT32_MAX)
	{
		for (auto s = steps_.begin(); s != steps_.end() && s->first <= last;) {
			Step &t = s->second;
			size_t kept = 0;
			for (size_t k = 0; k < t.names.size(); k++) {
				if (f(t.names[k], *t.vals[k])) {
					counted_out(t.names[k], *t.vals[k]);
					continue;
				}
				if (kept != k) {
					t.names[kept] = t.names[k];
					t.vals[kept] = std::move(t.vals[k]);
				}
				kept++;
			}
			t.names.resize(kept);
			t.vals.resize(kept);
			s = kept ? std::next(s) : steps_.erase(s);
		}
	}
};

// The promises (Promises): the nodes that asked about a value this node makes, before it made it, while on its way to
// it, and whether they asked for it (WANT_ASK): told when it is made. So the node that asked learns of it when it is
// made, without asking again and again. A promise lapses when the state goes or passes the step without it; one of no
// state (the head's partial sum of a stage before the last), once the last stage has done the step (trim_heads).
class Promises {
public:
	// by value, the nodes promised it, and whether each asked for it
	const std::map<ValueName, std::map<int, bool>> &all() const { return promised; }

	// node x asked about value n (ask: for it), and this node promises it: the promises of its state's steps up to
	// done lapse first (its state passed them without them)
	void promise(const ValueName &n, int x, bool ask, int32_t done, const ValueRoles &r);
	// value n is made: who was promised it, and whether each asked for it; the promises of it go
	std::map<int, bool> take(const ValueName &n);
	// the state goes: the promises of what it would have made (all: every one; else those of no state stay)
	void state_dropped(bool all, const ValueRoles &r);
	// the last stage has done the steps up to top: the promises of no state of them go
	void trim_heads(int32_t top, const ValueRoles &r);

private:
	std::map<ValueName, std::map<int, bool>> promised;
};

// Pushing to the late (LateReceivers): the nodes and clients that waited for a value this node made long ago and had
// none of it (the pushes do not reach them), and until when this node pushes to them too (PullServing::late weighs the
// evidence).
class LateReceivers {
public:
	// of the takers, those it pushes to as late now
	std::vector<int> pushed_to(const std::vector<int> &takers, uint64_t now) const;

	// x is shown late now: pushed to until `until`; true when it was not pushed to as late now
	bool late(int x, uint64_t now, uint64_t until);
	// the request is over: pushing to the late ends
	void clear() { push_to.clear(); }

private:
	friend struct ::ProtocolTest;
	std::map<int, uint64_t> push_to;	// by node or client, until when
};

}	// namespace protocol
