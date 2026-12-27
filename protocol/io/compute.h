// What the protocol asks of a node's compute side, and the answers. The simulator has a fake one, the runtime a real
// one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// Names one run of a request on a node. A run lasts from when the lane is given the request until it is given another.
// Dropping the KV cache does not begin a new one. `number` is unique within the process. Every answer carries it, so an
// answer that arrives after its run is over is never taken for another run's.
struct RunId {
	uint32_t number = 0;
	RequestId request;
};

// One step to compute.
struct StepJob {
	RunId run;
	uint32_t kv_cache_version = 0;  // the answers carry it
	int32_t step = 0;
	int32_t first_position = 0;  // KV cache position of its first token
	int token_count = 0;
	std::vector<int32_t> tokens;
	std::vector<char> hidden_state;   // the previous stage's (empty at stage 0)
	bool yields_token = true;         // the head runs
	bool next_has_same_size = false;  // the compute side may keep what it builds for the next step
	// the tokens of the prompt's next chunk, if there is one and the node has them; the compute side may read their
	// table rows ahead
	std::vector<int32_t> next_tokens;
	// the step's table rows, from another node; empty if the stage reads none, or if this node's storage has the
	// tables
	std::vector<char> table_rows;
};

// A step's result at its end. The stage output was delivered earlier, as soon as it was computed.
struct StepResult {
	bool has_token = false;  // only at the last stage, on a step whose head runs
	int32_t token = no_token;
};

// What the protocol gives a step that waits at an all-reduce. The sum is formed as protocol/base/reduce.h says and has
// the same bits on every node.
struct AllreduceInput {
	enum class Kind : uint8_t {
		// The whole sum. The step continues with it.
		sum,
		// The stage's partial sums in rank order, equal in size, this node's own among them (for the head:
		// argmax entries). The compute side sums them, continues with the sum and returns it
		// (ComputeAnswer::sum).
		partial_sums,
		// Slice `slice` of each of the stage's partial sums, in rank order and equal in size, except that the
		// one of rank `slice` has its own bytes first. The compute side sums them and returns the summed slice
		// (ComputeAnswer::sum). The step keeps waiting for the whole sum.
		slice,
	} kind = Kind::sum;
	uint32_t slice = 0;                           // for Kind::slice
	std::vector<char> sum;                        // for Kind::sum
	std::vector<std::vector<char>> partial_sums;  // for Kind::partial_sums and Kind::slice

	static AllreduceInput from_sum(std::vector<char> &&sum)
	{
		return { .kind = Kind::sum, .slice = 0, .sum = std::move(sum), .partial_sums = {} };
	}
	static AllreduceInput from_partial_sums(std::vector<std::vector<char>> &&partial_sums)
	{
		return { .kind = Kind::partial_sums, .slice = 0, .sum = {}, .partial_sums = std::move(partial_sums) };
	}
	static AllreduceInput from_slice(uint32_t slice, std::vector<std::vector<char>> &&slices)
	{
		return { .kind = Kind::slice, .slice = slice, .sum = {}, .partial_sums = std::move(slices) };
	}
};

// The compute side works on one run at a time: its steps, and the head for other nodes' steps. While a step waits at an
// all-reduce, the head must still be computed: another stage waits for it.
//
// Answers arrive later as ComputeAnswer inputs, each with a Ticket. The protocol ignores an answer whose ticket is
// stale, so an answer may come late or belong to work that was replaced. Between load_shard() and the `loaded` answer
// of the same load epoch the protocol asks for no step. A step that cannot be computed is answered with
// `kv_cache_lost`: the protocol then drops the run's KV cache.
struct ComputeSide {
	virtual ~ComputeSide() = default;
	// Computes one step. Its answers, in this order:
	// - on a stage that receives a handoff: `partial_sum` for handoff_allreduce, with no bytes. The step waits for
	//   the handoff's sum;
	// - at each all-reduce: `partial_sum`;
	// - before the last stage: `stage_output`, as soon as it is computed. On a stage that hands off this comes
	//   before the `partial_sum` for its own handoff, whose sum the step does not wait for;
	// - at the last stage, if the head runs: `stage_output`, which is the head's input, then `partial_sum` for
	//   head_allreduce, the best entry of this shard's rows of the head;
	// - `done`.
	virtual void compute_step(StepJob &&job) = 0;
	// Computes this shard's rows of the head for a node of the last stage. hidden_state: the hidden state of the
	// last stage's output of `step`, without the tokens before it. Answers `head_partial_sum` with the best entry,
	// 8 bytes. It uses no KV cache: nodes at other stages are asked for it, whatever they hold of the request and
	// whether or not a step is being computed.
	virtual void compute_head(const RunId &run, int32_t step, std::vector<char> &&hidden_state) = 0;
	// The input for the all-reduce the step waits at. Ignored if it does not match the run's KV cache version, step
	// and all-reduce, or if the step's wait has already ended.
	virtual void give_allreduce_input(uint32_t run_number, uint32_t kv_cache_version, int32_t step,
		uint32_t allreduce, AllreduceInput &&input) = 0;
	// Drops the run's KV cache and the work that belongs to it: a step, an all-reduce's input. None of it is
	// answered any more. compute_head() work belongs to the run and not to a KV cache: it is still done and
	// answered.
	virtual void drop_kv_cache(uint32_t run_number) = 0;
	// The run is over: all its work is dropped, compute_head() work too.
	virtual void end_run(uint32_t run_number) = 0;
	// Loads `shard`, which this node's storage holds, as load epoch `load_epoch`. Every KV cache and all earlier
	// work is dropped and not answered, compute_head() work too: it used the old weights. Answers `loaded` exactly
	// once. Not ok: the storage does not hold the shard after all or could not read it, and the node fetches it
	// again.
	virtual void load_shard(int shard, uint32_t load_epoch) = 0;
};

// The order of the ready work on a node's CPU, one job at a time, lowest first. Fewer tokens go first, so the head that
// another node's step waits for is never behind a prompt chunk.
inline uint64_t cpu_turn_order(int token_count) { return (uint64_t)(uint32_t)token_count; }

// What a piece of compute work belongs to. Its answer carries the ticket back. The node ignores the answer if the
// ticket no longer matches its state: weights loaded anew, run over, KV cache dropped, step replaced.
struct Ticket {
	uint32_t load_epoch = 0;
	uint32_t run_number = 0;        // RunId::number (0: no run)
	uint32_t kv_cache_version = 0;  // version of the run's KV cache (0: none)
	int32_t step = no_step;
};

// An answer of the compute side: one of a node's inputs.
struct ComputeAnswer {
	enum class Kind : uint8_t {
		partial_sum,
		sum,
		stage_output,
		done,
		head_partial_sum,
		kv_cache_lost,
		loaded
	} kind = Kind::done;
	Ticket ticket;
	uint32_t allreduce = 0;   // partial_sum, sum: which all-reduce
	std::vector<char> bytes;  // the partial sum, sum, stage output or head entry
	StepResult result;        // done
	bool ok = true;           // loaded

	static ComputeAnswer partial_sum(const Ticket &ticket, uint32_t allreduce, std::vector<char> &&bytes)
	{
		ComputeAnswer answer{ Kind::partial_sum, ticket };
		answer.allreduce = allreduce;
		answer.bytes = std::move(bytes);
		return answer;
	}
	static ComputeAnswer sum(const Ticket &ticket, uint32_t allreduce, std::vector<char> &&bytes)
	{
		ComputeAnswer answer{ Kind::sum, ticket };
		answer.allreduce = allreduce;
		answer.bytes = std::move(bytes);
		return answer;
	}
	static ComputeAnswer stage_output(const Ticket &ticket, std::vector<char> &&bytes)
	{
		ComputeAnswer answer{ Kind::stage_output, ticket };
		answer.bytes = std::move(bytes);
		return answer;
	}
	static ComputeAnswer done(const Ticket &ticket, StepResult &&result)
	{
		ComputeAnswer answer{ Kind::done, ticket };
		answer.result = std::move(result);
		return answer;
	}
	static ComputeAnswer head_partial_sum(const Ticket &ticket, std::vector<char> &&entry)
	{
		ComputeAnswer answer{ Kind::head_partial_sum, ticket };
		answer.bytes = std::move(entry);
		return answer;
	}
	static ComputeAnswer kv_cache_lost(const Ticket &ticket)
	{
		return ComputeAnswer{ Kind::kv_cache_lost, ticket };
	}
	static ComputeAnswer loaded(uint32_t load_epoch, bool ok)
	{
		ComputeAnswer answer{ Kind::loaded, Ticket{ load_epoch } };
		answer.ok = ok;
		return answer;
	}

private:
	ComputeAnswer(Kind kind, const Ticket &ticket)
		: kind(kind),
		  ticket(ticket)
	{
	}
};

}  // namespace protocol
