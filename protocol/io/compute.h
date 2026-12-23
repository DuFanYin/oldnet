// What the protocol asks of a node's compute side, and what the compute side answers. The simulation (simulator/) gives
// every node a made-up one, the runtime (runtime/) a real one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// A request's run on a node, from its admission into a lane until it is over there (Node::Run), as the protocol names it to
// the compute side and the storage. No two runs of a process have one number, and what comes back carries it: an answer
// that comes after its run is over is no other's
struct RunId {
	uint32_t no = 0;
	uint64_t turn = 0;		// its place among the node's runs, the earlier admitted first (step_claim)
	RequestId request;
};

// a step for the compute side
struct StepJob {
	RunId run;
	uint32_t kv_cache_version = 0;		// of the request's KV cache here: what comes back carries it
	int32_t step = 0;
	int32_t pos = 0;		// the position the step starts at: the KV cache's
	int T = 0;			// its tokens
	std::vector<int32_t> tokens;
	std::vector<char> hidden;	// what the stage before hands on (none for stage 0)
	bool final = true;		// the head runs (a prompt's last chunk, a generated token's step)
	bool again = false;		// the request's next step is of as many tokens: the compute side may keep what it builds
	std::vector<int32_t> next;	// a prompt's chunk followed by another: the next chunk's tokens if the node
					// has them, so the compute side may read its table rows ahead
	// on a stage that reads tables this node does not hold (Layout::holds_tables): the step's rows of them, R(g, i), had
	// of a node that holds them; else none (the compute side reads its storage's)
	std::vector<char> rows;
};

// what a step gave at its end (what its stage hands on was given as it was made: Node::hidden_out)
struct StepResult {
	bool has_token = false;		// the last stage, a step whose head runs: the step's token
	int32_t token = no_token;
};

// What the protocol gives a step waiting at an all-reduce (ComputeSide::allreduce_in), the sum made as protocol/base/reduce.h says:
// the same bits on every node, whatever its KV cache
struct AllreduceInput {
	enum class Kind : uint8_t {
		sum,		// the sum, from a node that has it (put together of its slices, when the partial sums go in
				// slices: join_slices): the step goes on with it
		partials,	// the stage's partial sums, in rank order and of one size (this node's own among them; the
				// head's: bests, argmax_of), which the compute side adds, goes on with and gives back
				// (Node::sum_out)
		slice,		// slice `slice` of the stage's partial sums (slice_of), in rank order and of one size but the
				// slice's own rank's, its own bytes before it, which the compute side adds as it adds
				// Kind::partials (that node's own bytes, then the slices added) and gives back
				// (Node::sum_out); the step waits on for the sum
	} what = Kind::sum;
	uint32_t slice = 0;				// Kind::slice's
	std::vector<char> sum;				// Kind::sum's
	std::vector<std::vector<char>> parts;		// Kind::partials's, Kind::slice's
	static AllreduceInput of_sum(std::vector<char> &&s)
	{
		AllreduceInput in;
		in.sum = std::move(s);
		return in;
	}
	static AllreduceInput of_partials(std::vector<std::vector<char>> &&p)
	{
		AllreduceInput in;
		in.what = Kind::partials;
		in.parts = std::move(p);
		return in;
	}
	static AllreduceInput of_slice(uint32_t slice, std::vector<std::vector<char>> &&p)
	{
		AllreduceInput in;
		in.what = Kind::slice;
		in.slice = slice;
		in.parts = std::move(p);
		return in;
	}
};

// What the protocol asks of the compute side. A node's runs, one a lane at most (Settings::requests_at_once), are
// independent of each other: a step waiting at an all-reduce does not hold up another run's step (the model's yielding).
//
// Its answers come later, as calls into the protocol, each with the load epoch and (for a run) the run's number and the
// state version it was asked in; the protocol drops those of an older load epoch or KV cache version, or of a run over, so the
// compute side may answer late, or answer work that has been replaced. Between load() and the
// loaded() of its load epoch the protocol asks for no step, snapshot or restore. When the compute side
// cannot do what it was asked (the blob it is given is not a KV cache of its shard, a step fails), it
// says so with Node::kv_cache_lost: the protocol takes it that the run's KV cache is gone.
struct ComputeSide {
	virtual ~ComputeSide() = default;
	// one step; then Node::partial_out at each all-reduce (saying which of its bytes are its own, not
	// added), Node::done at its end. On a stage that takes a handoff (handoff_round, protocol/base/names.h), first
	// Node::partial_out of the handoff with nothing of its own: the step waits for its sum. On a stage before the
	// last, what it hands on (Node::hidden_out) as soon as it is made: with a handoff, before its partial sum of the
	// handoff, which is not waited for (the step ends). At the last stage, of a step whose head runs: the head's input
	// (Node::hidden_out) before the head's all-reduce, whose partial sum is the best token of the shard's rows of the
	// head and its logit (head_round)
	virtual void compute(StepJob &&j) = 0;
	// The head's rows of this node's shard on the head's input of step `step` (what the last stage hands on, H(G - 1,
	// step), after its tokens): their best token and its logit, 8 bytes, as a node of the last stage gives its own at
	// the head's all-reduce; then RunExchange::head_made. Of no KV cache: asked of a node of any other stage, whatever
	// it holds of the request, a step of it being computed or not
	virtual void head(const RunId &run, int32_t step, std::vector<char> &&input) = 0;
	// What the protocol has of the all-reduce the step waits at (AllreduceInput); what is not of that run's KV cache
	// version, step and all-reduce, or comes once the step has what ends its wait, is dropped
	virtual void allreduce_in(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&in) = 0;
	// A run's work is of two owners, as its answers' tickets say: of its KV cache (a step, an all-reduce's input, a
	// snapshot, a restore), or of the run alone (the head's rows, of no KV cache). Its KV cache goes, and what was asked
	// of it with it, answered no more; the head's rows asked before are made and answered all the same
	virtual void drop_kv_cache(uint32_t run_no) = 0;
	// ... the run is over: all that was asked of it goes
	virtual void run_over(uint32_t run_no) = 0;
	virtual void snapshot(const RunId &run, uint32_t kv_cache_version) = 0;	// asked between steps; then Node::snapshot_ready
	// a KV cache put in place, of n_past positions: the one before goes, and its step being computed with it
	virtual void restore(const RunId &run, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob) = 0;
	// load shard, which this node's storage holds, as load epoch `load_epoch`: every KV cache goes, and all that was
	// asked before, the head's rows too (they are of the weights loaded then), answered no more; then Node::loaded,
	// once: done, or failed (the storage does not hold the shard after all, or its read failed: it is pulled again)
	virtual void load(int shard, uint32_t load_epoch) = 0;
};

// The order in which the steps ready on a node take its CPU, one at a time: the smaller claim first, fewer tokens
// first, then the run admitted first, so a stage's nodes compute the same request's stretch at once. No run waits for
// ever: a step of one token takes a node's CPU for one stage's stretch of it, so runs fewer than the stages leave it free
// most of the time, and a prompt's steps wait only for those of requests admitted before.
inline uint64_t run_turn(uint32_t epoch, int lane) { return (uint64_t)epoch << 8 | (uint8_t)lane; }
inline uint64_t step_claim(int T, const RunId &run) { return (uint64_t)(uint32_t)T << 40 | run.turn; }

// What a piece of work the node hands its compute side is of, which the answer carries back: the load epoch its shard's
// weights are loaded in, the run, the version of the run's KV cache and the step. An answer whose ticket is of the
// node's state no more (the weights loaded anew, the run over, that KV cache let go of, the step replaced) is not
// taken, and that is judged in one place (Node::lane_of): the compute side may answer late, or answer work that has
// been replaced
struct Ticket {
	uint32_t load_epoch = 0;
	uint32_t run = 0;		// RunId::no (0: of no run)
	uint32_t kv_cache = 0;		// the version of the run's KV cache (0: of none)
	int32_t step = NONE;		// (NONE: of no step)
};

// the compute side answers: one of a node's inputs (Node::input)
struct Computed {
	enum class What : uint8_t { partial, sum, hidden, done, head, kv_cache_lost, snapshot, loaded } what = What::done;
	Ticket of;
	uint32_t allreduce = 0;		// partial, sum
	std::vector<char> bytes;	// a partial sum; a sum; what the stage hands on; the head's best; a snapshot
	size_t own = 0;			// partial: how many of its bytes are its own, not added
	StepResult result;		// done
	int32_t n_past = 0;		// snapshot: the positions it is of
	bool ok = true;			// loaded

	static Computed partial(const Ticket &of, uint32_t allreduce, std::vector<char> &&bytes, size_t own = 0)
	{
		Computed c{ What::partial, of };
		c.allreduce = allreduce, c.bytes = std::move(bytes), c.own = own;
		return c;
	}
	static Computed sum(const Ticket &of, uint32_t allreduce, std::vector<char> &&bytes)
	{
		Computed c{ What::sum, of };
		c.allreduce = allreduce, c.bytes = std::move(bytes);
		return c;
	}
	static Computed hidden(const Ticket &of, std::vector<char> &&bytes)
	{
		Computed c{ What::hidden, of };
		c.bytes = std::move(bytes);
		return c;
	}
	static Computed done(const Ticket &of, StepResult &&result)
	{
		Computed c{ What::done, of };
		c.result = std::move(result);
		return c;
	}
	static Computed head(const Ticket &of, std::vector<char> &&best)
	{
		Computed c{ What::head, of };
		c.bytes = std::move(best);
		return c;
	}
	static Computed kv_cache_lost(const Ticket &of) { return Computed{ What::kv_cache_lost, of }; }
	static Computed snapshot(const Ticket &of, int32_t n_past, std::vector<char> &&blob)
	{
		Computed c{ What::snapshot, of };
		c.n_past = n_past, c.bytes = std::move(blob);
		return c;
	}
	static Computed loaded(uint32_t load_epoch, bool ok)
	{
		Computed c{ What::loaded, Ticket{ load_epoch } };
		c.ok = ok;
		return c;
	}

private:
	Computed(What what, const Ticket &of) : what(what), of(of) {}
};

}	// namespace protocol
