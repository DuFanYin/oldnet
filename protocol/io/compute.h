// What the protocol asks of a node's compute side and what the compute side answers. The simulator gives every node a
// made-up one, the runtime a real one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// Names one run of a request on a node to the compute side and the storage. `no` is unique within the process and every
// answer carries it, so an answer that arrives after its run is over is never taken for another run's.
struct RunId {
	uint32_t no = 0;
	RequestId request;
};

// One step, as handed to the compute side.
struct StepJob {
	RunId run;
	uint32_t kv_cache_version = 0;		// version of the run's KV cache; the answers carry it
	int32_t step = 0;
	int32_t pos = 0;		// KV cache position the step starts at
	int T = 0;			// number of tokens
	std::vector<int32_t> tokens;
	std::vector<char> hidden;	// the previous stage's output (empty at stage 0)
	bool final = true;		// the head runs (a prompt's last chunk, or a generated token's step)
	bool again = false;		// the next step has as many tokens: the compute side may keep what it builds
	// a prompt chunk followed by another: the next chunk's tokens if the node has them, so that the compute side
	// may read its table rows ahead
	std::vector<int32_t> next;
	// R(g, i), obtained from a node that holds the tables, when the stage reads tables this node's storage lacks;
	// else empty (the compute side reads its own storage)
	std::vector<char> rows;
};

// A step's result at its end. The stage output was delivered earlier, as soon as it was computed.
struct StepResult {
	bool has_token = false;		// last stage, a step whose head runs: `token` is the step's token
	int32_t token = no_token;
};

// What the protocol gives a step that waits at an all-reduce. The sum is formed as protocol/base/reduce.h says and has
// the same bits on every node, whatever its KV cache.
struct AllreduceInput {
	enum class Kind : uint8_t {
		// the whole sum, received from a node that has it or joined from its slices: the step continues with it
		sum,
		// the stage's partial sums in rank order, equal in size, this node's own among them (the head's: argmax
		// entries): the compute side sums them, continues with the sum and returns it (Computed::sum)
		partials,
		// slice `slice` of each of the stage's partial sums, in rank order and equal in size, except that the
		// one of rank `slice` has its own bytes first: the compute side sums them as it sums partials and
		// returns the summed slice (Computed::sum); the step keeps waiting for the whole sum
		slice,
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

// The compute side works on one run at a time: its steps, and head rows computed for other nodes, which a step waiting
// at an all-reduce must not hold up.
//
// Its answers arrive later as Computed inputs, each with a Ticket. The protocol ignores an answer whose ticket is
// stale, so the compute side may answer late, or answer work that has been replaced. Between load() and the `loaded`
// answer of the same load epoch the protocol asks for no step. A step that cannot be computed is answered with
// kv_cache_lost: the protocol then takes the run's KV cache as gone.
struct ComputeSide {
	virtual ~ComputeSide() = default;
	// Computes one step. Its answers, in this order:
	// - a stage that receives a handoff first answers `partial` for handoff_round, with no bytes: the step
	//   waits for the handoff's sum;
	// - `partial` at each all-reduce (own: how many leading bytes are the shard's own, not added);
	// - before the last stage, `hidden` (the stage output) as soon as it is computed; on a stage that hands
	//   off, that is before its `partial` for handoff_round, whose sum the step does not wait for;
	// - at the last stage, on a step whose head runs, `hidden` (the head's input) before the head's
	//   all-reduce (head_round), where the partial sum is the argmax entry of the shard's rows of the head;
	// - `done` at the end.
	virtual void compute(StepJob &&j) = 0;
	// Applies this shard's rows of the head to the head's input of step `step` (the hidden state in H(G - 1, step),
	// after its tokens) and answers `head` with the argmax entry, 8 bytes, as a last-stage node makes its own at
	// the head's all-reduce. It uses no KV cache: it is asked of nodes at other stages, whatever they hold of the
	// request and whether or not a step is being computed.
	virtual void head(const RunId &run, int32_t step, std::vector<char> &&input) = 0;
	// The input for the all-reduce the step waits at. Ignored unless it matches the run's KV cache version, step
	// and all-reduce, and once the step has what ends its wait.
	virtual void allreduce_in(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&in) = 0;
	// Drops the run's KV cache and the work that belongs to it (a step, an all-reduce's input), which is answered
	// no more. Work from head() belongs to the run alone, not to a KV cache: it is still done and answered.
	virtual void drop_kv_cache(uint32_t run_no) = 0;
	// The run is over: all its work is dropped, head() work too.
	virtual void run_over(uint32_t run_no) = 0;
	// Loads `shard`, which this node's storage holds, as load epoch `load_epoch`. Every KV cache and all earlier
	// work is dropped and answered no more, head() work included (it used the weights loaded before). Answers
	// `loaded` exactly once: ok, or failed (the storage does not hold the shard after all, or could not read it;
	// the node then fetches it again).
	virtual void load(int shard, uint32_t load_epoch) = 0;
};

// Scheduling priority of the ready work on a node's CPU, one job at a time, lowest first: fewer tokens first, so head
// rows for a step never wait behind a prompt chunk.
inline uint64_t step_claim(int T) { return (uint64_t)(uint32_t)T; }

// What a piece of compute work belongs to; its answer carries the ticket back. An answer whose ticket no longer matches
// the node's state (weights loaded anew, run over, KV cache dropped, step replaced) is ignored.
struct Ticket {
	uint32_t load_epoch = 0;
	uint32_t run = 0;		// RunId::no (0: no run)
	uint32_t kv_cache = 0;		// version of the run's KV cache (0: none)
	int32_t step = NONE;		// NONE: no step
};

// An answer of the compute side: one of a node's inputs.
struct Computed {
	enum class What : uint8_t { partial, sum, hidden, done, head, kv_cache_lost, loaded } what = What::done;
	Ticket of;
	uint32_t allreduce = 0;		// partial, sum
	std::vector<char> bytes;	// a partial sum; a sum; the stage output; the head's argmax entry
	size_t own = 0;			// partial: how many leading bytes are the shard's own, not added
	StepResult result;		// done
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
