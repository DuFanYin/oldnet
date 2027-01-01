// What the protocol asks of a node's compute side, and the answers. The simulator has a fake one, the runtime a real
// one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// Names one run of a request on a node. A run lasts from when the lane is given the request until it is given another;
// dropping the KV cache does not begin another run. `number` is unique within the process, so an answer that comes
// after its run is over is never taken for another run's.
struct RunId {
	uint32_t number = 0;
	RequestId request;
};

// One step to compute.
struct StepJob {
	RunId run;
	uint32_t kv_cache_version = 0;  // goes into the answers' tickets
	int32_t step = 0;
	int32_t first_position = 0;  // KV cache position of its first token
	int token_count = 0;
	std::vector<int32_t> tokens;
	std::vector<char> hidden_state;   // the previous stage's (empty at stage 0)
	bool yields_token = true;         // the head runs
	bool next_has_same_size = false;  // the compute side may keep what it builds for the next step
	// the tokens of the prompt's next chunk, if there is one, the node has them, and the compute side reads table
	// rows itself; it may read their rows ahead
	std::vector<int32_t> next_tokens;
	// The step's table rows, from another node. Empty if the stage reads none, or if the compute side reads them
	// itself, which it does if the storage had the tables when the shard was loaded.
	std::vector<char> table_rows;
};

// A step's result at its end. The stage output was answered before it.
struct StepResult {
	bool has_token = false;  // only at the last stage, on a step whose head runs
	int32_t token = no_token;
};

// What the protocol gives a step that waits at an all-reduce: one of these.
// The whole sum. The step continues with it.
struct WholeSum {
	std::vector<char> sum;
};
// The stage's partial sums in rank order, this node's own among them. They are equal in size, except the head's, which
// are argmax entries. The compute side sums them (protocol/base/reduce.h), continues with the sum and answers it
// (SumComputed).
struct PartialSums {
	std::vector<std::vector<char>> partial_sums;
};
using AllreduceInput = std::variant<WholeSum, PartialSums>;

// The compute side works on one run at a time: its steps, and the head for other nodes' steps. While a step waits at an
// all-reduce, the head must still be computed, because another stage waits for it.
//
// Answers arrive later as ComputeAnswer inputs, each with a Ticket. An answer may come late or belong to work that was
// replaced; its ticket is then stale, and the protocol ignores it. Between load_shard() and the ShardLoaded answer of
// the same load epoch the protocol asks for no step. A step that cannot be computed is answered with KvCacheLost: the
// protocol then drops the run's KV cache.
struct ComputeSide {
	virtual ~ComputeSide() = default;
	// Computes one step. Its answers, in this order:
	// - on a stage that receives a handoff: PartialSumComputed for handoff_allreduce, with no bytes. The step waits
	//   for the handoff's sum;
	// - at each all-reduce: PartialSumComputed;
	// - before the last stage: StageOutputComputed, as soon as it is computed. On a stage that hands off this comes
	//   before the PartialSumComputed for its own handoff, whose sum the step does not wait for;
	// - at the last stage, if the head runs: StageOutputComputed, which is the head's input, then, unless the
	//   layout has a single shard, PartialSumComputed for head_allreduce, the best entry of this shard's rows of
	//   the head;
	// - StepDone.
	//
	// The partial sums that the step is given at an all-reduce are answered with SumComputed in between
	// (AllreduceInput).
	virtual void compute_step(StepJob &&job) = 0;
	// Computes this shard's rows of the head for a node of the last stage. hidden_state: the hidden state of the
	// last stage's output of `step`, without the tokens before it. Answers HeadPartialSumComputed with the best
	// entry, 8 bytes. It uses no KV cache: nodes at other stages are asked for it, whatever they hold of the
	// request and whether or not a step is being computed.
	virtual void compute_head(const RunId &run, int32_t step, std::vector<char> &&hidden_state) = 0;
	// The input for the all-reduce the step waits at: the step goes on with it. Ignored if it does not match the
	// run's KV cache version, step and all-reduce, or if the step's wait has already ended.
	virtual void give_allreduce_input(uint32_t run_number, uint32_t kv_cache_version, int32_t step,
		uint8_t allreduce, AllreduceInput &&input) = 0;
	// Sums slice `slice` of the partial sums of an all-reduce of the step, for the other nodes of the stage, and
	// answers SliceSumComputed. slices: that slice of each partial sum, in rank order and equal in size, except
	// that the one of rank `slice` has its own bytes first. It is no input of the step, which waits for the whole
	// sum as before, and it is summed whether the step still waits or not.
	virtual void add_slices(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce,
		int slice, std::vector<std::vector<char>> &&slices) = 0;
	// Drops the run's KV cache and the work that belongs to it: a step, an all-reduce's input, slices to sum. An
	// answer of that work that still comes has a stale ticket. compute_head() work belongs to the run and not to a
	// KV cache: it is still done and answered.
	virtual void drop_kv_cache(uint32_t run_number) = 0;
	// The run is over: all its work is dropped, compute_head() work too.
	virtual void end_run(uint32_t run_number) = 0;
	// Loads `shard`, which this node's storage holds, as load epoch `load_epoch`. Every KV cache and all earlier
	// work is dropped, compute_head() work too, because it used other weights. Answers ShardLoaded once. Not ok:
	// the storage does not hold the shard after all or could not read it.
	virtual void load_shard(int32_t shard, uint32_t load_epoch) = 0;
	// The load under way is of a shard that is not wanted any more. It stops, and is not answered.
	virtual void drop_load() = 0;
	// Saves the run's KV cache, as it is after the last step answered StepDone, as this snapshot (its range 0) in
	// the node's storage, filled up to `bytes`; the state is copied before a later step changes it. Answers
	// SnapshotSaved once the storage holds it whole. One is saved at a time: nothing is saved, and there is no
	// answer, while an earlier one is not whole, if the KV cache is dropped first, or if the state does not fit.
	virtual void save_kv_cache(uint32_t run_number, const ValueName &snapshot, uint64_t bytes) = 0;
	// Makes the run's KV cache the one of the snapshot in this node's storage. The protocol asks for no step until
	// the answer KvCacheLoaded. Not ok: the snapshot could not be read, and the KV cache is as it was.
	// kv_cache_version: of the run's present KV cache. It stays the same, and goes into the answer's ticket.
	virtual void load_kv_cache(const RunId &run, uint32_t kv_cache_version, const ValueName &snapshot) = 0;
};

// The order of the ready work on a node's CPU, one job at a time, lowest first. Fewer tokens go first, so the head that
// another node's step waits for is never behind a prompt chunk.
inline uint64_t cpu_turn_order(int token_count) { return static_cast<uint64_t>(static_cast<uint32_t>(token_count)); }

// What a piece of compute work belongs to. Its answer carries the ticket back, and the node ignores the answer if the
// ticket does not match its state: weights loaded since, run over, KV cache dropped, step replaced.
struct Ticket {
	uint32_t load_epoch = 0;
	uint32_t run_number = 0;        // RunId::number (0: no run)
	uint32_t kv_cache_version = 0;  // version of the run's KV cache (0: none)
	int32_t step = no_step;
};

// An answer of the compute side: one of a node's inputs. It is one of these.
// A step's partial sum of an all-reduce. The step waits there.
struct PartialSumComputed {
	Ticket ticket;
	uint8_t allreduce = 0;
	std::vector<char> bytes;
};
// The sum of an all-reduce, added up from the partial sums that the step was given.
struct SumComputed {
	Ticket ticket;
	uint8_t allreduce = 0;
	std::vector<char> bytes;
};
// A slice of the sum of an all-reduce (ComputeSide::add_slices).
struct SliceSumComputed {
	Ticket ticket;
	uint8_t allreduce = 0;
	int slice = 0;
	std::vector<char> bytes;
};
struct StageOutputComputed {
	Ticket ticket;
	std::vector<char> hidden_state;
};
// The step has ended.
struct StepDone {
	Ticket ticket;
	StepResult result;
};
// The head's entry computed for other nodes (ComputeSide::compute_head).
struct HeadPartialSumComputed {
	Ticket ticket;
	std::vector<char> entry;
};
// The compute side lost the KV cache.
struct KvCacheLost {
	Ticket ticket;
};
// A load has ended. ok: the weights are loaded.
struct ShardLoaded {
	uint32_t load_epoch = 0;
	bool ok = true;
};
// save_kv_cache is done: the storage holds the snapshot whole. No ticket: the name says what it is.
struct SnapshotSaved {
	ValueName snapshot;
	uint64_t bytes = 0;
};
// load_kv_cache is done. The ticket's step is the snapshot's.
struct KvCacheLoaded {
	Ticket ticket;
	ValueName snapshot;
	bool ok = true;
};
using ComputeAnswer = std::variant<PartialSumComputed, SumComputed, SliceSumComputed, StageOutputComputed, StepDone,
	HeadPartialSumComputed, KvCacheLost, ShardLoaded, SnapshotSaved, KvCacheLoaded>;

}  // namespace protocol
