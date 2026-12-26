// A request's values as a graph (the world's facts: the layout, the request's steps, and who is on which shard as far
// as its owner's roster has it; no settings, no time, nothing heard of what a node holds): who makes a value, who may
// hold it, what a step takes, and what a node holds or makes by its record.
//
// A node on shard q, stage g, makes step i from the KV cache after step i - 1 and the step's input: at stage 0 its
// tokens (the prompt's chunk, or the token of the step before), else what stage g - 1 hands on, H(g - 1, i), and with
// several shards a stage the handoff's sum S(g - 1, handoff, i) (or its parts A(q', handoff, i), which this node's
// compute side adds). On a stage that reads tables a node that holds none takes the step's rows R(g, i) of one that
// does. At each of its stage's all-reduces j it makes its part A(q, j, i) and takes the sum S(g, j, i), or every other
// shard's part; in slices, of rank r, slice r of every other shard's part, from which it makes the sum's slice r, and
// the sum's other slices, each of the shards of its rank (or of a node that holds the sum). A stage before the last ends its step with its part of the handoff; the last stage, at a step that
// gives a token, with the head's all-reduce: each of its shards' part is its own best and those of the shards it is the
// partner of (Layout::head_served), which make theirs of the head's input H(G - 1, i), at any time, with no KV cache.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"

namespace protocol {

// An all-reduce a step waits at: the parts of a stage's shards, added. The step goes on with the sum, held or made of
// every part
struct Round {
	int stage = 0;			// the stage whose shards' parts they are: its own; the handoff's, the stage before
	uint8_t round = 0;
	Name sum;
	std::vector<Name> parts;	// every shard's, in shard order
	std::vector<Name> gathered;	// the head's: the parts of the shards its shard is the partner of (Layout::head_served),
					// which with its own best make its part
};

// A step's recipe: what a node on a shard takes for a step of a request, and what the step gives. Written here once: a
// node asks for, computes with and keeps by it, and so does whoever follows a request from outside
struct Recipe {
	std::optional<Name> input;	// what it begins with, of another: the token of the step before, or what the stage before
					// hands on (none: the prompt's tokens, which are the request's)
	std::optional<Name> rows;	// its rows of the tables, of a node that holds them (none: it reads its own, or none)
	std::vector<Round> rounds;	// in the order it waits at them: the handoff's of the stage before, its own, the head's
	std::vector<Name> gives;	// besides its parts and the sums: what its stage hands on, its part of the handoff, the token
};

// Whether the log of the stage of shard q, a node's on q, holds a value of this name: of a step of the stage, what it
// takes of others (what the stage before hands on, the sum of that stage's handoff, the tables' rows it does not read
// itself) and what it makes or comes to have (the sum of each of its all-reduces, the head's too; what it hands on;
// its own part of its handoff). Not the request nor a token (the request's own, apart), a part of any other all-reduce
// (for nothing once its sum is held, which the log has), a slice (of a sum the log has whole)
bool logged(const Layout &layout, int32_t q, const Name &n);
// ... and of a step's recipe on shard q, the values its log holds: what the step takes, waits for and gives, as above
std::vector<Name> logged_of(const Layout &layout, int32_t q, const Recipe &r);

// Where a value is made: on a stage, by every node of it alike (what it hands on, a token, a sum), by those of one
// shard (a part), or by those of the shard of a rank (a sum's slice). stage -1: no step makes it (the request, a shard's
// weights, the tables' rows)
struct MadeOn {
	int stage = -1;
	int32_t shard = -1;	// (-1: any of the stage)
	int rank = -1;		// (-1: any)
};

// The step a node works from: its KV cache's, if it holds one; else the empty one's, which it will begin with
inline int32_t works_from(const LaneRecord &r) { return r.cache != NONE ? r.cache : EMPTY; }

// some steps, one after another: from..to (none: to before from)
struct Steps {
	int32_t from = 0, to = -1;
	static constexpr Steps all() { return { INT32_MIN, INT32_MAX }; }
	bool has(int32_t i) const { return from <= i && i <= to; }
	void add(int32_t first, int32_t last)	// and these
	{
		if (last < first)
			return;
		*this = to < from ? Steps{ first, last } : Steps{ std::min(from, first), std::max(to, last) };
	}
};

// A name's candidates: one of the graph's tables, and at most one node besides (a token's requester, after the table's)
struct Candidates {
	const std::vector<int32_t> *table = nullptr;
	int32_t also = -1;

	size_t size() const { return (table ? table->size() : 0) + (also >= 0 ? 1 : 0); }
	int32_t operator[](size_t k) const { return table && k < table->size() ? (*table)[k] : also; }
	struct Iterator {
		const Candidates *of;
		size_t k;
		int32_t operator*() const { return (*of)[k]; }
		Iterator &operator++()
		{
			k++;
			return *this;
		}
		bool operator!=(const Iterator &o) const { return k != o.k; }
	};
	Iterator begin() const { return { this, 0 }; }
	Iterator end() const { return { this, size() }; }
	std::vector<int32_t> list() const
	{
		std::vector<int32_t> out;
		for (int32_t x : *this)
			out.push_back(x);
		return out;
	}
};

class Graph {
public:
	// of a layout and the group's terms, whose model's shape is of that layout (a stage each: else it throws)
	Graph(const Layout &l, const Terms &t);
	const Layout &layout;
	const Terms terms;
	const ModelShape::Stage &shape(int g) const { return terms.model.stages[(size_t)g]; }	// the model's, of stage g
	// how many bytes what a storage holds is, whole (in_storage: a shard's weights, a stage's tables), and its ranges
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
	// stage g hands off: a stage before the last, of several shards a stage
	bool hands_off(int g) const { return g < layout.G - 1 && layout.P > 1; }
	// the stage that adds all-reduce j's parts of stage g: the handoff's, the next one
	int adding_stage(int g, uint8_t j) const { return j == handoff_round ? g + 1 : g; }
	// ... and the stage whose parts a step of stage g adds at all-reduce j
	int added_stage(int g, uint8_t j) const { return j == handoff_round ? g - 1 : g; }

	// the recipe of step i of a request on shard q, for `node` (which holds the tables its stage reads, as it says of
	// its storage, or takes their rows): its all-reduces are the stage before's handoff, those a step of q's stage waits
	// at as the model on the layout has them (ModelShape::Stage::allreduces), and the head's
	Recipe recipe(const RequestId &request, const RequestSteps &steps, int32_t q, int32_t node, const OffLayout &storage, int32_t i) const;
	MadeOn made_on(const Name &n) const;
	// a value made when it is asked for, whatever step its maker is at: the tables' rows, what a storage holds (a
	// shard's weights, a stage's tables), the head's part of a shard of a stage before the last
	bool made_when_asked(const Name &n) const
	{
		return n.kind == Kind::rows || in_storage(n) || (n.kind == Kind::part && n.round == head_round && layout.stage(n.at) != LAST());
	}
	// Two values are made at one point of a step by the nodes of one stage: parts (or their slices) of one all-reduce;
	// a part of the handoff and what the stage hands on; slices of one sum. Or they are the head's parts of a step, of
	// whichever stages: each made as it is asked for, of the one input. One of them come, the others were made too
	bool made_together(const Name &a, const Name &b) const;
	// a node on shard q makes what is made there
	bool makes_on(const MadeOn &m, int32_t q) const
	{
		return m.stage >= 0 && q >= 0 && layout.stage(q) == m.stage && (m.shard < 0 || q == m.shard) && (m.rank < 0 || layout.rank(q) == m.rank);
	}

	// All-reduce j (not the head's) of a stage goes in slices: where they end it sooner on a link up, by the link's
	// profile, which every node goes by alike (whole: the bytes of a part; own: of what a shard adds). Two nodes that
	// judged this differently would ask each other for values the other has no name for
	bool in_slices(const Link &profile, uint8_t j, size_t whole, size_t own) const
	{
		return j != head_round && device::allreduce_in_slices(profile.up_mbit, (double)profile.trip_ns / 1e6, layout.P, whole, own, j == handoff_round);
	}

	// A slice of a part or of a sum, cut of the whole value: of a part, slice r of what it adds, its own bytes first if
	// its shard is of rank r; of a sum, the own bytes of rank r and slice r of what is added (join_slices). By the
	// model's bytes a token of that all-reduce, the tokens as many as the whole is of (none: n is no slice, or the
	// whole is of no such size). Whoever gives a slice of a whole it holds, in its memory or in a log, cuts it here
	std::optional<std::vector<char>> cut(const Name &n, const std::vector<char> &whole) const;

	// what a node of stage g that holds no tables of it (as it says of its storage) takes of another for step i (none:
	// it reads its own, or none)
	bool takes_rows(int node, const OffLayout &storage, int g) const { return layout.reads_tables(g) && !layout.holds_tables(node, storage, g); }

	// Where node x is and what it holds that the layout does not tell, as it said itself (its entry in a roster,
	// protocol/evidence/roster.h), in place of what it said before. The shard it is on (its home: on no other; -1: on
	// none, it holds the coordinator's role): a node on a shard not its home is a guest of it, on the shard's list
	// after those whose home it is, and on its home's all the same (on says which of the two it is on). The shards it left and holds a request's values of: what is made on one is asked of it
	// after the nodes on it (candidates), for one that left a shard has no place on its list. The shards whose weights
	// its storage holds besides those the layout has it hold: asked for them with the layout's storers, wherever it is
	// since; it may hold the last copy. The tables below are made of the layout and of this: those of the shards it
	// says otherwise of than before, as it says so, and no other (the return: whether any)
	// since; it may hold the last copy. The return: whether its tables are other for it than before
	bool said(int32_t x, int32_t shard, const std::vector<int32_t> &left, const std::vector<int32_t> &stored);
	// counts the times its tables of who is where and what they hold came to be other: what is made of them (whom a
	// value is asked of) is made anew past it, and not as an entry changes and they do not
	uint64_t changes() const { return changes_; }
	// the shard node x is a guest of (-1: none); and whether shard q's list (nodes_on) has it: by its home, or as a guest
	int32_t guest_on(int32_t x) const { return layout.is_node(x) ? std::max(guest_on_[(size_t)x], -1) : -1; }
	// ... and whether q is the shard it is on, by what it said: the one it is a guest of, or its home while it said
	// neither another nor none
	bool on(int32_t x, int32_t q) const
	{
		return layout.is_node(x) && q >= 0 && (guest_on_[(size_t)x] >= 0 ? guest_on_[(size_t)x] == q : guest_on_[(size_t)x] == -1 && layout.home(x) == q);
	}
	bool listed_on(int32_t x, int32_t q) const { return layout.is_node(x) && q >= 0 && (layout.home(x) == q || guest_on_[(size_t)x] == q); }
	// ... and a stage's (nodes_of_stage)
	bool listed_of(int32_t x, int g) const
	{
		return layout.is_node(x) && g >= 0 && (layout.stage(layout.home(x)) == g || (guest_on_[(size_t)x] >= 0 && layout.stage(guest_on_[(size_t)x]) == g));
	}
	// The shards on whose lists of candidates node x is: the one it is listed on by its home, the one it is a guest of,
	// those it left and holds what it made of. A part is asked of the nodes of its shard, a sum of those of the shards of
	// the stage that adds it (candidates)
	template <class F> void each_shard_of(int32_t x, F &&f) const
	{
		if (!layout.is_node(x))
			return;
		const int32_t home = layout.home(x), guest = guest_on(x);
		f(home);
		if (guest >= 0 && guest != home)
			f(guest);
		for (int32_t q : left_of_[(size_t)x])
			if (q != home && q != guest)
				f(q);
	}
	// n is a name of this layout's values: its stage, shard, slice and node the layout's, its all-reduce one the model
	// has on that stage and its range one of that shard's weights (the model's shape), its step none before the first,
	// and what a name of its kind has none of as in every such name, so that a value has one name. What a datagram names otherwise no node of the group says (Node::message)
	bool of_layout(const Name &n) const;
	// The nodes that may hold a value by the layout and by what each said of where it is (said): those on the shard, or
	// the stage, that makes it, and those that left it and hold what they made there; after them those that take it as
	// it is for their own steps, and hold it while they keep the step (of what a stage hands on, the next stage's
	// nodes; of a token, stage 0's); of a shard's weights, those whose storage holds them and those on the shard; the
	// requester of a request and its tokens. (A part is taken to be added: who took it holds the sum,
	// which is asked of the nodes of the stage that adds it.) A node of a shard comes level with another of it by what
	// that one took for the step: when those that made a step's input are gone, the nodes that took it are all that
	// hold it. Each node once on a table
	Candidates candidates(const Name &n) const;
	const std::vector<int32_t> &nodes_on(int32_t q) const { return q >= 0 && q < layout.S ? on_[(size_t)q] : none_; }
	const std::vector<int32_t> &nodes_of_stage(int g) const { return g >= 0 && g < layout.G ? of_stage_[(size_t)g] : none_; }
	// ... and after them those that left a shard of the stage and hold what they made there: the nodes whose storage
	// may hold the stage's log, each once
	const std::vector<int32_t> &asked_of_stage(int g) const { return g >= 0 && g < layout.G ? asked_of_stage_[(size_t)g] : none_; }
	// The node an asker takes a value of, of the nodes that make it alike: the one at its own place among them. What a
	// stage hands on every node of it makes and every node of the next takes; a part, every node of its shard, for the
	// nodes of the other shards (a slice: of the shard of its rank); a sum's slice, every node of the shard of its rank,
	// for the stage's others. All have it soonest when no node's link up carries it twice while another's carries it to
	// none, so each asker takes it of another: the k-th node on its shard, of the k-th node on the shard that makes it
	// (what a stage hands on, a token: the shard of the asker's own rank). What a storage holds is of no such node: its
	// ranges are asked each of another of those that hold it and answer, in turn (Sources::pick, Asking::ask).
	//
	// The pairing is among the nodes that are there, as the asker takes them to be: there(x, q) says whether node x on
	// the list of shard q is on it now. A node
	// gone, moved to another shard or holding the role has no place in it, so that those left are paired one to one
	// again, and not each with whichever it finds while another's link up carries nothing. A shard's order is its
	// list's: those whose home it is by their ids, then its guests by theirs (the asker's place is the one that order
	// gives it, whether its own tables list it there or not: Roster::put). Every asker that takes the same nodes to be
	// there works out the same pairing with no word between them; where they differ a value is asked of another node
	// than the best, and comes all the same. -1: none (a value any one node holds, or one it makes itself)
	template <class There> int32_t counterpart(const Name &n, int32_t shard, int32_t asker, There &&there) const;
	// ... every node on a shard's list taken to be there: the pairing the layout gives while no node said otherwise
	int32_t counterpart(const Name &n, int32_t shard, int32_t asker) const
	{
		return counterpart(n, shard, asker, [](int32_t, int32_t) { return true; });
	}
	// the shard whose nodes make n for an asker on `shard`, each node of it alike (-1: none: a value in a storage; a sum
	// whole, which any node of the stage that holds it gives)
	int32_t made_for(const Name &n, int32_t shard) const;

	// what a node holds by its record r (s: what it says of itself): what the log of the stage it is on holds through
	// r.log_to (logged; its shard's parts of the handoff through the one of its two numbers, the rest through the other),
	// and each slice of that (cut of the whole when asked for: cut), but the tables' rows, which their storers read when
	// asked; and what it made so far of the step it computes. A step it computed is in that log, both its numbers past
	// it, for its KV cache came from the first step on (Lane::next). Never more than it holds; less when it holds a value
	// its record does not show (a part it took of another; its logs of the stages it left, whose shards its entry in the
	// roster names: it is asked for them in its turn, Graph::asked_of_stage)
	bool holds(const Self &s, const LaneRecord &r, const Name &n) const;
	// ... or makes it, by its record: it can go on by computing (can_progress), and the value is of a step after the one
	// it works from, of the stage or shard it is on (a sum's slice: of the shard of its rank); what it makes on demand: the
	// head's part of its shard, the tables' rows, a shard's weights.
	// Neither holding nor making it, it has nothing to give of it as it stands
	bool makes(int32_t from, const Self &s, const LaneRecord &r, const Name &n) const;
	// ... and soon: on demand; or of a step no more than steps_asked_ahead past the one it works from, the steps whose
	// inputs the node that takes it asks for, so that in a pipeline that flows what is asked of its maker is made soon.
	// One far from the value's step (it replays its log, or lags) makes it, but later
	bool makes_soon(int32_t from, const Self &s, const LaneRecord &r, const Name &n) const;
	// The steps whose parts and sums a node holds, makes or makes soon otherwise by record b than by record a, all else
	// said of it the same (holds, makes, makes_soon, as they read a record): those between the two logs' ends, those past
	// the step one works from and no more than steps_asked_ahead past the other's, and the step each computes if it, its
	// all-reduce or its handoff is another. Never fewer than differ
	Steps steps_other(const LaneRecord &a, const LaneRecord &b) const;
	// n is of a step on shard q, as its recipe has it: what the step begins with and what its stage hands on, its rows,
	// the sums it adds and their parts, its own part of the handoff (q -1: on no shard: none)
	bool of_step(const Name &n, int32_t q) const;
	// ... and of those what the step gives: what its stage hands on, the sums it adds, its own part of the handoff
	bool given_by_step(const Name &n, int32_t q) const;
	// A step's value a node on `shard` holds stays in its memory (cache: its KV cache's step; holds(name): whether it
	// holds a value): of the steps its KV cache is next to pass, the one it computes and those it asks others ahead for
	// (steps_asked_ahead), what the step takes or makes there (of_step), until it is done. Memory is for those steps
	// alone: what a step takes and makes that is asked for once it is done is in its stage's log from when it came to
	// be held (logged), and is read of there, by the node itself (Lane::read_log) or for who asks (LogsExchange). Of
	// those steps, a sum's slice stays until it holds the sum (it cuts it of the sum), and so does another shard's part
	template <class Holds> bool kept(const Name &n, int32_t shard, int32_t cache, Holds &&holds) const
	{
		if (n.kind != Kind::handed && n.kind != Kind::rows && n.kind != Kind::sum && n.kind != Kind::part)
			return true;
		if (cache == NONE || n.step <= cache || n.step > cache + steps_asked_ahead || !of_step(n, shard))
			return false;
		if (n.kind == Kind::sum && n.slice >= 0)
			return !holds(sum_name(n.request, n.at, n.round, n.step));
		if (n.kind == Kind::part && n.at != shard)
			return !holds(sum_name(n.request, layout.stage(n.at), n.round, n.step));
		return true;
	}
	// A node can go on by computing: it is on a shard whose weights it has loaded. However far behind the others it is:
	// what its next steps take is in its own log or in theirs. Of one that cannot no value is counted on
	bool can_progress(const Self &s) const { return !s.role && s.shard >= 0 && s.loaded; }

	// What its tables keep at most, as a node's budget counts it (Node::held_most). Of each node: the shard it is a
	// guest of (said), its place on its shard's list, its stage's and those with its shard's weights, each list and that
	// with those that left after it (six numbers), and the lists'
	// heads, a shard's two for a node at least; its entry among the guests of a shard, off its home; and the shards it
	// left and those it stores besides, a list's head each, and one shard of each, with its entry among those of the
	// shard. (A node that says more of them than one keeps more: the budget counts what a node moved once says)
	static constexpr uint64_t node_held = 3 * 48 + 6 * 4 + 2 * 24 + 2 * (24 + 4);
	static uint64_t held_most(const Layout &l) { return (uint64_t)l.N * node_held; }

private:
	// by shard: the nodes on it not by their home; those that left it and hold what they made there; those whose
	// storage holds its weights besides the layout's
	std::map<int32_t, std::set<int32_t>> guests_, left_, stored_;
	std::vector<int32_t> guest_on_;				// by node: the shard it is a guest of (-1: none, it is on its home; -2: none, it is on no shard)
	std::vector<std::vector<int32_t>> left_of_, stored_of_;	// by node: the shards it left; those it stores besides (ascending)
	uint64_t changes_ = 0;
	// by shard: the nodes on it; those storing it, by the layout, on it, or besides
	std::vector<std::vector<int32_t>> on_, with_weights_;
	std::vector<std::vector<int32_t>> of_stage_, with_tables_;	// by stage: the nodes on its shards; those holding its tables
	std::vector<std::vector<int32_t>> asked_on_, asked_of_stage_;	// the nodes on a shard, on a stage's, and after them those that left it
	std::vector<int32_t> asked_token_;	// the last stage's, as asked_of_stage_ has them, then stage 0's
	std::vector<std::vector<int32_t>> asked_handed_;	// by stage: its own, as asked_of_stage_ has them, then the next stage's
	const std::vector<int32_t> none_;
	void list(int32_t q);	// shard q's tables, and its stage's, anew
};

template <class There> int32_t Graph::counterpart(const Name &n, int32_t shard, int32_t asker, There &&there) const
{
	const int32_t q = made_for(n, shard);
	if (q < 0 || q == shard)
		return -1;
	// the asker's place among those there on its shard: a guest's after each whose home the shard is; among those
	// whose home it is, and among the guests, by its id
	const bool guest = layout.home(asker) != shard;
	size_t place = 0, makers = 0;
	for (int32_t x : nodes_on(shard))
		if (x != asker && (layout.home(x) == shard ? guest || x < asker : guest && x < asker) && there(x, shard))
			place++;
	for (int32_t x : nodes_on(q))
		if (there(x, q))
			makers++;
	if (makers == 0)
		return -1;
	place %= makers;
	for (int32_t x : nodes_on(q))
		if (there(x, q) && place-- == 0)
			return x == asker ? -1 : x;	// (its home's list has it while it is on another shard)
	return -1;
}

}	// namespace protocol
