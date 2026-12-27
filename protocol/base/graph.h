// A request's values as a graph: who makes a value, which shards may hold it, what a step takes and gives, and what a
// node holds or makes by its record. Computed from the layout, the group's terms and the request's steps alone: no
// time, and nothing heard about where a node is or what it holds.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"

namespace protocol {

// An all-reduce a step waits at: the parts of one stage's shards, summed. The step continues once it holds the sum, or
// every part to make the sum from.
struct Round {
	// the stage whose shards make the parts: the step's own; for the handoff, the stage before
	int stage = 0;
	uint8_t round = 0;
	Name sum;
	std::vector<Name> parts;	// one per shard of `stage`, in shard order
	// The head's only: the parts of the shards this shard gathers for (Layout::head_served); with its own argmax
	// they make its part.
	std::vector<Name> gathered;
	// Done in slices: Terms::allreduce_slices is set and slicing ends this all-reduce sooner on a node's uplink,
	// for the bytes of this step's tokens (Graph::in_slices). Never the head's.
	bool sliced = false;
	bool operator==(const Round &) const = default;
};

// A step's recipe: what a node on a shard takes for one step of a request, and what the step gives. This is the one
// definition: a node asks, computes and keeps by it, and so does whoever follows a request from outside.
//
// A node on shard q of stage g makes step i from the KV cache after step i - 1 and the step's input. At stage 0 the
// input is its tokens (the prompt's chunk, or the token of the step before); at a later stage it is the output of the
// stage before, H(g - 1, i), and with several shards per stage the sum of that stage's handoff, S(g - 1, handoff, i)
// (or its parts A(q', handoff, i), which this node's compute side adds). On a stage that reads tables, a node that
// holds none takes the step's rows R(g, i) from one that does.
//
// At each all-reduce j of its stage the node makes its part A(q, j, i) and takes the sum S(g, j, i), or every other
// shard's part. In slices, a node of rank r takes slice r of every other shard's part and makes slice r of the sum from
// them; it takes each other slice of the sum from the shard of that slice's rank (or from a node that holds the whole
// sum).
//
// A stage before the last ends its step with its part of the handoff. The last stage, at a step that gives a token,
// ends with the head's all-reduce: the part of each of its shards is its own argmax and those of the shards it gathers
// for (Layout::head_served), which make theirs from the head's input H(G - 1, i), at any time, with no KV cache.
struct Recipe {
	// The step's input when it comes from another node: the token of the step before, or the output of the stage
	// before (nullopt: the prompt's tokens, which the request has).
	std::optional<Name> input;
	// its table rows, from a node that holds the tables (nullopt: it reads its own, or its stage reads none)
	std::optional<Name> rows;
	// in the order the step waits at them: the handoff of the stage before, its own, the head's
	std::vector<Round> rounds;
	// besides its parts and the sums: its stage's output, its part of the handoff, the token
	std::vector<Name> gives;
	bool operator==(const Recipe &) const = default;
};

// Whether the log of shard q's stage, on a node on q, records a value named n. For a step of the stage it records what
// the step takes from others (the output of the stage before, the sum of that stage's handoff, the table rows it does
// not read itself) and what it makes or comes to hold (the sum of each of its all-reduces, the head's included; its
// stage's output; shard q's own part of its handoff). Not recorded: the request and the tokens (the request's own, kept
// apart); a part of any other all-reduce (useless once its sum is held, and the log has the sum); a slice (the log has
// the sum whole).
bool logged(const Layout &layout, int32_t q, const Name &n);
// The values of recipe r, a step's on shard q, that the log records (logged).
std::vector<Name> logged_of(const Layout &layout, int32_t q, const Recipe &r);

// Where a value is made: on a stage, by every node of it alike (a stage's output, a token, a sum); by the nodes of one
// shard (a part); or by the nodes of the stage's shard of one rank (a slice of a sum). stage -1: no step makes it (the
// request, weights, tables, table rows).
struct MadeOn {
	int stage = -1;
	int32_t shard = -1;	// -1: any shard of the stage
	int rank = -1;		// -1: any rank
};

// The step a node works from: its KV cache's step; EMPTY when it holds no KV cache, since it will start from the empty
// one.
inline int32_t works_from(const LaneRecord &r) { return r.cache != NONE ? r.cache : EMPTY; }

// A value's candidates: the groups of nodes that may hold it, by the layout alone. Which nodes are in those groups now,
// and the order they are tried in, is Placement's.
struct Candidates {
	// The nodes on shards [from, to), shard by shard: those whose home it is, then its guests; with `left`, then
	// those that left the shard and still hold values made there.
	struct Shards {
		int32_t from = 0, to = 0;
		bool left = false;
		bool has(int32_t q) const { return q >= from && q < to; }
		bool operator==(const Shards &) const = default;
	};
	Shards made = {}, taken = {};	// the shards that make the value, then those that take it as a step's input
	// a shard whose weights they store: by the layout, then the nodes on it, then those storing it besides
	int32_t weights = -1;
	int32_t tables = -1;	// a stage whose tables they store, by the layout
	int32_t also = -1;	// one more endpoint, after all of them: the requester
	bool operator==(const Candidates &) const = default;
};

class Graph {
public:
	// Throws std::invalid_argument unless the terms' model shape has exactly one entry per stage of the layout.
	Graph(const Layout &l, const Terms &t);
	const Layout &layout;
	const Terms terms;
	const ModelShape::Stage &shape(int g) const { return terms.model.stages[(size_t)g]; }
	// The size in bytes of a whole stored value, a shard's weights or a stage's tables (n names any range of it),
	// and how many ranges it has.
	uint64_t stored_bytes(const Name &n) const { return n.kind == Kind::weights ? shape(layout.stage(n.at)).shard_bytes : shape(n.at).tables_bytes; }
	int32_t ranges(const Name &n) const { return terms.ranges_of(stored_bytes(n)); }

	int LAST() const { return layout.G - 1; }
	std::vector<int32_t> shards_of(int g) const
	{
		std::vector<int32_t> out;
		for (int k = 0; k < layout.P; k++)
			out.push_back(g * layout.P + k);
		return out;
	}
	// Whether stage g ends its steps with a handoff: every stage before the last does, when a stage has several
	// shards.
	bool hands_off(int g) const { return g < layout.G - 1 && layout.P > 1; }
	// The stage that sums the parts stage g makes for all-reduce j: g itself; for the handoff, g + 1.
	int adding_stage(int g, uint8_t j) const { return j == handoff_round ? g + 1 : g; }
	// The stage whose parts a step at stage g sums at all-reduce j: g itself; for the handoff, g - 1.
	int added_stage(int g, uint8_t j) const { return j == handoff_round ? g - 1 : g; }

	// The recipe of step i of a request on shard q, for `node` (by its storage report it holds the tables its stage
	// reads, or takes their rows). Its all-reduces: the handoff of the stage before, those of q's stage in the
	// model's shape (ModelShape::Stage::allreduces), and the head's.
	Recipe recipe(const RequestId &request, const RequestSteps &steps, int32_t q, int32_t node, const OffLayout &storage, int32_t i) const;
	MadeOn made_on(const Name &n) const;
	// Whether n is made on demand, whatever step its maker is at: table rows, and the head's part of a shard of a
	// stage before the last. (What a storage holds, a shard's weights and a stage's tables, no node makes: holds.)
	bool made_when_asked(const Name &n) const
	{
		return n.kind == Kind::rows || (n.kind == Kind::part && n.round == head_round && layout.stage(n.at) != LAST());
	}
	// Whether a and b are made at the same point of a step by the nodes of one stage: parts (or their slices) of
	// one all-reduce; a part of the handoff and the stage's output; slices of one sum. Also any two head parts of
	// one step, whatever their stages: each is made on demand, from the same input. So once one of them has
	// arrived, the others have been made too.
	bool made_together(const Name &a, const Name &b) const;
	// Whether n is the last stage's output of a step: the head's input, from which each shard's part of the head's
	// all-reduce is made.
	bool head_input(const Name &n) const { return n.kind == Kind::handed && n.at == LAST(); }
	// The stages whose every node logs n alike once it is past n's step: the one that makes it (a sum: that adds it)
	// and, of a stage's output, the next, which takes it (-1: none does). nullopt: n is neither a stage's output nor a
	// sum. (A slice of a sum: as the sum.)
	struct Alike {
		int made = -1, taken = -1;
	};
	std::optional<Alike> logged_alike(const Name &n) const
	{
		if (n.kind == Kind::sum)
			return Alike{ adding_stage(n.at, n.round), -1 };
		return n.kind == Kind::handed ? std::optional(Alike{ n.at, n.at + 1 < layout.G ? n.at + 1 : -1 }) : std::nullopt;
	}
	// Whether n, a value of a step of stage g, is one the step takes from others, or adds from their parts, and that
	// every node of the stage takes and logs alike: the output of the stage before, or a sum.
	static bool taken_alike(const Name &n, int g) { return n.kind == Kind::sum || (n.kind == Kind::handed && n.at == g - 1); }
	// Whether a node that makes both makes a before b: both belong to one request and are made on one stage at a
	// point of a step (neither on demand), and a is of an earlier step than b, or of the same step and earlier in
	// it. A step's order: it sums the handoff of the stage before; then, all-reduce by all-reduce, it makes its
	// part and then the sum; then its stage's output together with its part of the handoff; on the last stage the
	// head's input, its part of the head's all-reduce, the head's sum, the token. A node sends these to one asker
	// in that order (Uplink: one line per class), so once b has arrived, a left before it.
	bool made_before(const Name &a, const Name &b) const;
	bool makes_on(const MadeOn &m, int32_t q) const
	{
		return m.stage >= 0 && q >= 0 && layout.stage(q) == m.stage && (m.shard < 0 || q == m.shard) && (m.rank < 0 || layout.rank(q) == m.rank);
	}

	// Whether all-reduce j of a stage is done in slices (never the head's): when slicing ends it sooner on an
	// uplink of this profile. whole: the bytes of a part; own: its own bytes. Every node must judge by the same
	// profile: two that judged differently would ask each other for values the other has no name for.
	bool in_slices(const Link &profile, uint8_t j, size_t whole, size_t own) const
	{
		return j != head_round && device::allreduce_in_slices(profile.up_mbit, (double)profile.trip_ns / 1e6, layout.P, whole, own, j == handoff_round);
	}

	// The slice named n, cut from the whole value. Of a part: slice r of its added bytes, after its own bytes if
	// its shard has rank r. Of a sum: rank r's own bytes, then slice r of the added bytes (the form join_slices
	// takes). The whole is laid out by the model's bytes per token for that all-reduce; how many tokens it has
	// follows from its size. nullopt: n is not a slice, or the whole's size is not a multiple of a token's bytes.
	// Whoever gives a slice of a whole it holds, in memory or in a log, cuts it here.
	std::optional<std::vector<char>> cut(const Name &n, const std::vector<char> &whole) const;

	// Whether a node at stage g takes its steps' table rows from another node: the stage reads tables and the node,
	// by its storage report, holds none of them.
	bool takes_rows(int node, const OffLayout &storage, int g) const { return layout.reads_tables(g) && !layout.holds_tables(node, storage, g); }

	// Whether n names a value of this layout: its stage, shard and slice are the layout's; its all-reduce is one
	// the model has at that stage; its range is one of the stored value's; its step is not negative; and every
	// field its kind does not use is as in every name of that kind, so that a value has exactly one name. No node
	// of the group says any other name: a datagram that carries one is dropped (Node::message).
	bool of_layout(const Name &n) const;
	// The nodes that may hold n. First those on the shard, or the stage, that makes it, and those that left it and
	// still hold what they made there. After them those that take it unchanged as input of their own steps and hold
	// it while they keep the step: for a stage's output, the next stage's nodes; for a token, stage 0's. For a
	// shard's weights: the nodes whose storage holds them, and those on the shard. For a request itself, every node:
	// each that heard of it has it. For it and its tokens, also the requester. (A part is taken only to be summed: whoever took it holds the sum, and the sum is asked
	// of the nodes of the stage that sums it.)
	Candidates candidates(const Name &n) const;
	// The nodes whose storage may hold stage g's log: those on its shards, and those that left one and still hold
	// what they made there.
	Candidates asked_of_stage(int g) const { return of_shards(g * layout.P, (g + 1) * layout.P); }
	// The shard whose nodes make n for an asker on `shard`, every node of it alike; for a value the whole stage
	// makes, the stage's shard of the asker's rank. -1: none, for a value in a storage, and for a whole sum, which
	// any node of the stage that holds it gives.
	int32_t made_for(const Name &n, int32_t shard) const;

	// Whether node `node` holds n, by its record r and by what it reports of itself (s). It holds what the log of
	// the stage it is on records through r.log_to (logged): its shard's parts of the handoff through log_to.parts,
	// the rest through log_to.shared; and every slice of those (cut from the whole when asked for). Table rows are
	// excepted: their storers read them when asked. It holds the request by r.prompt and the tokens below r.tokens.
	// And it holds every range of the weights and the tables in its storage, by its storage report: the layout's,
	// unless it says other (a shard it holds besides; one of the layout's it lacks). That is a fact it says of
	// itself, as its log is: a range is asked of it as of any node that holds a value, and read when asked for.
	//
	// A step the node computed is in that log, and both numbers of log_to are past it, because its KV cache was
	// built from the first step on. The answer never says more than the node holds. It says less where the node
	// holds a value its record does not show: one of the step it is computing (whoever takes it asked before it was
	// made); a part it took from another node; the logs of the stages it left, whose shards its roster entry names
	// (it is asked for those in its turn: asked_of_stage).
	bool holds(int32_t node, const Self &s, const LaneRecord &r, const Name &n) const;
	// The stage whose log a node's record speaks of: that of the shard it reports being on, whatever else it
	// reports of itself (-1: it is on none). Every reader of LaneRecord::log_to must take it as this stage's.
	int logs_stage(const Self &s) const { return s.shard >= 0 && s.shard < layout.S ? layout.stage(s.shard) : -1; }
	// Whether node `from` makes n, by its record. Either it can compute (can_progress) and n is of a step after the
	// one it works from, made on the stage or shard it is on (a slice of a sum: on the shard of that rank). Or it
	// makes n on demand: the head's part of its own shard, and table rows, of the tables its storage holds. A node
	// that neither holds nor makes n has nothing of it to give as things stand.
	bool makes(int32_t from, const Self &s, const LaneRecord &r, const Name &n) const;
	// ... and makes it soon: on demand, or n is of a step at most steps_asked_ahead past the one it works from.
	// Those are the steps whose inputs the node that takes n asks for ahead, so in a pipeline that flows, what is
	// asked of its maker is made soon. A node far from n's step (replaying its log, or lagging) makes it too, but
	// later.
	bool makes_soon(int32_t from, const Self &s, const LaneRecord &r, const Name &n) const;
	// Whether n is a value of a step on shard q, as its recipe has it: the output of the stage before and of its
	// own stage, its table rows, the sums it makes and their parts, its own part of the handoff. False when q is
	// not a shard.
	bool of_step(const Name &n, int32_t q) const;
	// ... and, of those, one the step gives: its stage's output, the sums it makes, its own part of the handoff.
	bool given_by_step(const Name &n, int32_t q) const;
	// Whether a step value that a node on `shard` holds stays in its memory. cache: the step of its KV cache;
	// holds(name): whether the node holds that value.
	//
	// Memory is only for the steps the KV cache passes next: the one being computed and those the node asks ahead
	// for (steps_asked_ahead). What such a step takes or makes on this shard (of_step) stays until the step is
	// done. What is asked for after that is in the stage's log from the moment it was held (logged) and is read
	// from there, for the node's own replay or for whoever asks. Within those steps a slice of a sum stays only
	// until the node holds the sum (it cuts slices from the sum), and so does another shard's part.
	//
	// A request, a token, weights and tables are not step values: always true.
	template <class Holds> bool kept(const Name &n, int32_t shard, int32_t cache, Holds &&holds) const
	{
		if (in_header(n) || in_storage(n))
			return true;
		if (cache == NONE || n.step <= cache || n.step > cache + steps_asked_ahead || !of_step(n, shard))
			return false;
		if (n.kind == Kind::sum && n.slice >= 0)
			return !holds(sum_name(n.request, n.at, n.round, n.step));
		if (n.kind == Kind::part && n.at != shard)
			return !holds(sum_name(n.request, layout.stage(n.at), n.round, n.step));
		return true;
	}
	// A node can compute: it is on a shard and has that shard's weights loaded. This holds however far behind the
	// others it is: what its next steps take is in its own log or in theirs. A node that cannot is counted on for
	// no value.
	bool can_progress(const Self &s) const { return s.shard >= 0 && s.loaded; }

private:
	Candidates of_shards(int32_t from, int32_t to) const	// empty when `from` is not a shard
	{
		return from >= 0 && from < layout.S ? Candidates{ .made = { from, to, true } } : Candidates{};
	}
};

}	// namespace protocol
