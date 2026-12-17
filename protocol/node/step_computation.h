// A request's steps as this node computes them: what the steps are (RequestShape), the request's state its shard's
// compute side holds, after the last step done (ShardState), the step being computed and its all-reduces
// (StepComputation), and, on a stage before the last, the head's rows it computes for the last stage (HeadRows). The
// core (node_compute.cpp) begins, gathers and ends steps by them.
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/kept_values.h"
#include "protocol/node/value_roles.h"
#include "protocol/node/value_wait.h"
#include "protocol/request_steps.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

// What the request is (RequestShape): its prompt and how many tokens it generates, cut into steps (the prompt's in
// chunks: RequestSteps), and how many steps its prompt takes and its last step (M, last). The two are part of the
// request: the same for every node and for the whole request. A node learns them once, from the request or from a node
// that knows them (in a value handed on, in a snapshot); a sender that does not know them takes nothing away, and two
// who know must agree.
class RequestShape {
public:
	bool has_request() const { return has_req; }
	bool too_long() const { return too_long_; }	// its request came, too long for Settings::n_ctx: not taken
	const Request &request() const { return req; }
	const std::vector<int32_t> &prompt() const { return req.prompt; }
	int32_t M() const { return M_; }	// the prompt's steps (-1: not known)
	int32_t last() const { return last_; }	// the last step (-1: not known)
	// step i's position and tokens, and whether the head runs in it (a token comes of it): of the request's steps,
	// known with the request
	int32_t pos(int32_t i) const { return steps.pos(i); }
	int32_t T(int32_t i) const { return steps.T(i); }
	bool final(int32_t i) const { return steps.final(i); }

	// what a shape heard (M and last) is to the one known: learned now, the same (or nothing to learn: M < 1), or
	// not the same (WRONG: said by the caller)
	enum class Fit : uint8_t { NEW, SAME, WRONG };
	Fit shape_in(int32_t M, int32_t last);
	// The request came (its requester's, a client's, or a node's), to be taken if it fits in n_ctx positions (0: any).
	// The first time, its steps are cut and its shape learned (fit: of the request's own, M and last); again, only the
	// tokens its sender has are of it (Request::tokens). Those tokens are handed back (tokens): set by the caller, from
	// step M - 1 on. The request kept has none (they are the node's: KeptValues)
	struct Taken {
		bool fits = true;		// else not taken ...
		bool first_too_long = false;	// ... the first time it came too long (said then)
		Fit fit = Fit::SAME;
		int32_t M = -1, last = -1;	// the request's own, the first time
		std::vector<int32_t> tokens;
	};
	Taken take(Request &&r, int n_ctx);

private:
	bool has_req = false;
	bool too_long_ = false;
	Request req;
	RequestSteps steps;
	int32_t M_ = -1, last_ = -1;
};

// The request's state on the compute side, as this node has it (ShardState): whether it holds one, the last step done
// and the position after it, its version (a new one each time it is forgotten: what the compute side gives back of an
// older one is not taken); and catching up: the node took a whole state, and has not yet begun a step whose input it
// did not pull whole (docs/protocol.md, "Catching up").
class ShardState {
public:
	bool held() const { return held_; }
	int32_t done() const { return done_; }		// the last step done (-1: the empty state)
	int32_t n_past() const { return n_past_; }	// the position after it
	uint32_t version() const { return version_; }
	// catching up (catching_up, pushers.h): it took a state, and has not begun a step since whose input it did not
	// pull whole; caught_up: it has, and its record has not said so yet (the next record it tells its neighbours does)
	bool catching_up() const { return catching; }
	bool caught_up() const { return caught; }

	// usable: the node ready (`ready`), the state held, and not at a dead end
	bool usable(bool ready, const ValueWait &wait) const { return ready && held_ && !wait.stuck(); }
	// its next step's values are older than what the nodes that made them keep, by what this node knows: its next step
	// before the kept line `line` (kept_from)
	bool behind(int32_t line) const { return held_ && done_ + 1 < line; }

	void hold_empty() { held_ = true; }	// the empty state (what forget leaves)
	// forgotten: a new version of the state, which holds nothing
	void forget()
	{
		held_ = false;
		done_ = -1;
		n_past_ = 0;
		version_++;
	}
	// a whole state taken in its place (state transfer, a checkpoint), after step `step`, at position n_past
	void taken(int32_t step, int32_t n_past)
	{
		held_ = true;
		done_ = step;
		n_past_ = n_past;
	}
	// it begins to catch up (it took a state): true if it was not catching up already
	bool catch_up_begins();
	// step `step` done, the position after it n_past
	void step_done(int32_t step, int32_t n_past)
	{
		done_ = step;
		n_past_ = n_past;
	}
	// step i begins: caught up, if it was catching up, once its input came without a pull of it whole (an input pulled
	// whole shows that its push did not come, not that this node is behind: a cut from the pusher makes a node pull
	// every input whole, level with the others or ahead)
	void step_begins(int32_t i)
	{
		if (catching && pulled != i)
			caught = true;
	}
	// step i's input was pulled whole
	void pulled_whole(int32_t i) { pulled = std::max(pulled, i); }
	void catch_up_ends()
	{
		catching = caught = false;
		pulled = NO_STATE;
	}

	// The snapshot of it being taken by the compute side, for a checkpoint or for a whole state asked for: one at a time,
	// between two steps; the request goes on once it is in, or has come to nothing (the state went). Forgetting the state
	// does not end it: what the compute side gives back of it does.
	bool snapshot_pending() const { return snapshot_; }
	void snapshot_begins() { snapshot_ = true; }
	void snapshot_ends() { snapshot_ = false; }

private:
	friend struct ::ProtocolTest;
	bool held_ = false;
	int32_t done_ = -1;
	int32_t n_past_ = 0;
	uint32_t version_ = 0;
	bool catching = false, caught = false;
	int32_t pulled = NO_STATE;	// the last step whose input it pulled whole
	bool snapshot_ = false;
};

// What an all-reduce puts on its busiest node (a pusher), whole or in slices: its link's bytes each way, each piece with
// its header; the datagrams its core takes in and sends; its rounds (whole one, in slices two: the slices' sums after
// the slices)
struct AllreduceLoad {
	double up = 0, down = 0;	// bytes
	double in = 0, out = 0;		// datagrams
	int rounds = 1;
};

// An all-reduce of partial sums of `bytes` bytes on this layout, link and settings, the first `own` of each a node's
// own (Node::partial_out): what it puts on its busiest node, whole or in slices; how long it takes that node (ms);
// whether it goes in slices
AllreduceLoad allreduce_load(const Layout &lay, const Link &link, const Settings &set, size_t bytes, bool slices, size_t own = 0);
double allreduce_ms(const Layout &lay, const Link &link, const Settings &set, size_t bytes, bool slices, size_t own = 0);
bool allreduce_in_slices(const Layout &lay, const Link &link, const Settings &set, size_t bytes, size_t own = 0);

// A segment of an all-reduce's plan (AllreducePlan): what it is made of and what it makes. Whole: the stage's partial sums,
// in the order they are added -> the sum (ADD). In slices: this node's rank's slice of each shard's partial sum -> that
// slice of the sum (ADD_SLICE); the slices of the sum -> the sum whole (SLICES). The head's, on a node of the last stage
// that is the partner of shards of other stages: first its rows' best and those shards' -> its partial sum (BESTS). The
// compute side adds the partial sums and their slices and gives back what it added (Node::sum_out); the bests and the
// slices of the sum the protocol puts together.
struct AllreduceSegment {
	enum How : uint8_t { BESTS, ADD, ADD_SLICE, SLICES };
	explicit AllreduceSegment(How h) : how(h) {}
	How how;
	std::vector<ValueName> in;		// in the order they are added or put together
	std::vector<size_t> bytes;	// each one's, of this all-reduce
	int mine = -1;			// the one of `in` this node makes (-1: none): not waited for
	std::optional<ValueName> out;	// what it makes, kept (SLICES: none, the sum whole goes to the compute side)
	size_t at = 0;			// where its `in`, then its `out`, are among the values watched (AllreducePlan::watched)
	bool adds() const { return how == ADD || how == ADD_SLICE; }	// the compute side does
	// input k is kept, and its bytes (then); all its inputs are; its output is (KeptValues::watched_kept)
	bool kept_in(const KeptValues &kept, size_t k) const { return kept.watched_kept(at + k); }
	size_t bytes_in(const KeptValues &kept, size_t k) const { return kept.watched_bytes(at + k); }
	bool all_in(const KeptValues &kept) const
	{
		for (size_t k = 0; k < in.size(); k++)
			if (!kept.watched_kept(at + k))
				return false;
		return true;
	}
	bool made(const KeptValues &kept) const { return out && kept.watched_kept(at + in.size()); }
};

// An all-reduce of the step being computed, as a node gathers it (StepComputation::plan): segments, each of what the
// ones before it made
struct AllreducePlan {
	std::vector<AllreduceSegment> segments;
	bool token = false;	// the head's: the step's token stands for the sum
	// the first segment whose output is not kept, nor that of any segment after it (segments.size(): the sum is)
	size_t first_not_made(const KeptValues &kept) const;
	// the values it gathers and makes, as the kept values watch them (KeptValues::watch): of each segment its `in`,
	// then its `out` (AllreduceSegment::at)
	std::vector<ValueName> watched() const;
};

// The step being computed (StepComputation): which step, of what position and tokens, and how far its all-reduces are
// (the one whose partial sums are waited for, the one the compute side adds, how many have their sum; this node's
// partial sum of it: its bytes, its own first ones, whether in slices; the head's rows' best on a partner); how the
// node gathers the all-reduce being computed (AllreducePlan); what the step, or the next, waits for; the values it
// makes.
class StepComputation {
public:
	bool on() const { return on_; }
	int32_t step() const { return step_; }
	int32_t pos() const { return pos_; }	// the position it starts at
	int32_t T() const { return T_; }	// its tokens
	bool final() const { return final_; }
	bool again() const { return again_; }
	const std::vector<int32_t> &tokens() const { return tokens_; }
	// step i is being computed
	bool computing(int32_t i) const { return on_ && step_ == i; }
	// its all-reduces: the one whose partial sums are waited for (-1: none), the one whose partial sums (or their
	// slice) the compute side is adding (-1: none), how many have their sum (the next one's number)
	int allreduce() const { return allreduce_; }
	int adding() const { return adding_; }
	int allreduces_done() const { return allreduces_done_; }
	// of the all-reduce waited for: this node's partial sum of it, its bytes; of them, its own first ones, not added
	// (Node::partial_out); whether in slices (allreduce_in_slices)
	size_t bytes() const { return bytes_; }
	size_t own() const { return own_; }
	bool sliced() const { return sliced_; }
	// the head's, on a partner (Layout::head_from): the best of its rows, before its partial sum is made of it and the
	// best of the shards it is the partner of
	const std::vector<char> &head_rows() const { return head_rows_; }

	// The all-reduce being computed (allreduce() >= 0), as this node gathers it, of its shape: the partial sums whole or
	// in slices, and on a partner the head's partial sum put together first. Made where its shape is set
	// (allreduce_out, head_partial_out), and what it gathers and makes watched by the values kept (KeptValues::watch)
	// from then until the all-reduce has its sum or the step ends: the shape changes only there, and a node's shard and
	// layout, which it is of too, only with its state forgotten (the step ends).
	const AllreducePlan &plan() const { return plan_; }
	// step i's input is here, as Node::advance takes it: on stage 0 a chunk of the prompt (the request known) or the
	// token of step i - 1 kept; on the others what the stage before hands on of step i, kept until the step takes it
	// (being computed, the step has it)
	bool has_input(int32_t i, const RequestShape &shape, const KeptValues &kept, const Layout &lay, int32_t shard) const;
	// What the step being computed waits for at its all-reduce, into out (NodeRequest::wanted; the next step's input,
	// when none is being computed, is the request's: NodeRequest::next_input_missing)
	void missing(const KeptValues &kept, std::vector<ValueName> &out) const;
	// the steps in flight at step i (M: the prompt's steps) on a layout of G stages: stage 0 starts it once the last
	// stage has done step i - this many
	static int in_flight_at(int32_t i, int32_t M, const Settings &set, int G)
	{
		return i < M ? set.chunks_in_flight_for(G) : set.steps_in_flight;
	}
	// This node (on shard `shard`) makes such values and its state is beyond the point where it made this one: a step
	// done; within the step being computed, an all-reduce that has its sum.
	bool beyond(const ValueName &n, const ShardState &state, const ValueRoles &r, int32_t shard) const;
	// A value of this node's making in the step being computed, made now
	Value value_made(std::vector<char> &&d, uint64_t now) const;
	// What the step being computed hands on (a stage's to the next, the last stage's input to the head): the prompt's
	// steps and the last step, the step's tokens, then the bytes
	Value value_handed_on(const std::vector<char> &hidden, const RequestShape &shape, uint64_t now) const;
	// The bytes of shard q's partial sum of the head: of a shard of the last stage, its rows' best and those of the
	// shards whose partner it is; of any other, its rows' best
	static size_t head_partial_bytes(int32_t q, const Layout &lay) { return 8 * (1 + lay.head_served(q).size()); }

	// step j.step begins (kept: the values kept, which watch nothing then)
	void begin(const StepJob &j, KeptValues &kept);
	// the compute side gives this node's partial sum of all-reduce `allreduce`, of `bytes` bytes, the first `own` its own,
	// in slices or not: its plan made, for this node on shard `shard` of layout lay (roles r), and watched by `kept`
	void allreduce_out(int allreduce, size_t bytes, size_t own, bool sliced, const Layout &lay, int32_t shard, const ValueRoles &r,
			   KeptValues &kept);
	// ... on a partner, of the head's: the best of its rows; its partial sum is of `bytes` bytes, all its own
	void head_partial_out(int allreduce, std::vector<char> &&rows, size_t bytes, const Layout &lay, int32_t shard, const ValueRoles &r,
			      KeptValues &kept);
	// the compute side adds all-reduce `allreduce`'s partial sums (or their slice) now
	void adding_begins(int allreduce) { adding_ = allreduce; }
	// ... and gave back what it added
	void added(int allreduce)
	{
		if (adding_ == allreduce)
			adding_ = -1;
	}
	// all-reduce `allreduce` has its sum
	void allreduce_done(int allreduce, KeptValues &kept);
	// the step is no more computed: done, or its state forgotten
	void ends(KeptValues &kept)
	{
		on_ = false;
		allreduces_done_ = 0;
		no_allreduce(kept);
	}

private:
	friend struct ::ProtocolTest;
	AllreducePlan make_plan(const Layout &lay, int32_t shard, const ValueRoles &r) const;
	void planned(const Layout &lay, int32_t shard, const ValueRoles &r, KeptValues &kept);	// made, watched
	void no_allreduce(KeptValues &kept);	// none being computed: no plan, nothing watched
	AllreducePlan plan_;
	bool on_ = false;
	int32_t step_ = -1, pos_ = 0, T_ = 0;
	bool final_ = false, again_ = false;
	std::vector<int32_t> tokens_;
	int allreduce_ = -1;
	int adding_ = -1;
	size_t bytes_ = 0;
	size_t own_ = 0;
	bool sliced_ = false;
	int allreduces_done_ = 0;
	std::vector<char> head_rows_;
};

// The head's rows on a node of a stage before the last (HeadRows, HEAD_ALLREDUCE): the step whose head's input its
// shard's rows of the head are being computed on (ComputeSide::head), one at a time; its best token is this node's
// partial sum of the head. Of no state: whatever this node holds of the request, a step of it computed or not.
class HeadRows {
public:
	int32_t step() const { return step_; }	// NO_STATE: none
	// What it takes and waits for reads the request's promises, the values kept and the last stage's step too:
	// NodeRequest::takes_head_input, NodeRequest::head_input_missing

	// its rows of the head of step i are computed now
	void begin(int32_t i) { step_ = i; }
	// ... no more: made, or forgotten with the state
	void ends() { step_ = NO_STATE; }

private:
	int32_t step_ = NO_STATE;
};

}	// namespace protocol
