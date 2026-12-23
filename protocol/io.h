// What the protocol asks of its surroundings (node.h): the network (NodeNetwork), the compute side (ComputeSide) and the
// node's storage (NodeStorage), and what goes between them and the protocol.
// The simulation (simulator/) gives every node made-up ones, the runtime (runtime/) real ones; what gives them needs no
// more of the protocol than this.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "protocol/names.h"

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

// ---- What drives a node (Node::input): one input at a time, each with the device's time. A datagram came (Arrived); it
// is time (Due); its compute side answers (Computed); its storage answers (Stored). Nothing else comes in.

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

struct Arrived {
	int from = -1;
	std::vector<char> bytes;	// a datagram's
};

// it is time: the node's tick (at least every Node::tick_ns), or its link up is to be given more (Node::link_free_at)
struct Due {
	enum class Of : uint8_t { tick, link } of = Of::tick;
};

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

struct Stored {
	enum class What : uint8_t { checkpoint_read, checkpoint_written, shard_read, shard_written, rows_read } what = What::checkpoint_written;
	CheckpointId checkpoint;	// checkpoint_read, checkpoint_written
	int shard = -1, range = -1;	// shard_read, shard_written
	uint32_t run = 0;		// rows_read: the run (RunId::no), the stage and the step
	int stage = -1;
	int32_t step = NONE;
	bool ok = true;			// the reads: whether it could be read
	std::vector<char> data;		// ... and its bytes

	static Stored checkpoint_read(const CheckpointId &c, bool ok, std::vector<char> &&data)
	{
		Stored s{ What::checkpoint_read };
		s.checkpoint = c, s.ok = ok, s.data = std::move(data);
		return s;
	}
	static Stored checkpoint_written(const CheckpointId &c)
	{
		Stored s{ What::checkpoint_written };
		s.checkpoint = c;
		return s;
	}
	static Stored shard_read(int shard, int range, bool ok, std::vector<char> &&data)
	{
		Stored s{ What::shard_read };
		s.shard = shard, s.range = range, s.ok = ok, s.data = std::move(data);
		return s;
	}
	static Stored shard_written(int shard, int range)
	{
		Stored s{ What::shard_written };
		s.shard = shard, s.range = range;
		return s;
	}
	static Stored rows_read(uint32_t run, int stage, int32_t step, bool ok, std::vector<char> &&data)
	{
		Stored s{ What::rows_read };
		s.run = run, s.stage = stage, s.step = step, s.ok = ok, s.data = std::move(data);
		return s;
	}

private:
	explicit Stored(What what) : what(what) {}
};

// What the protocol asks of the network: datagrams (UDP), each its bytes; they may be lost, doubled, late. The endpoints
// are the nodes (0 .. N - 1) and the requesters (Layout::is_requester).
struct NodeNetwork {
	virtual ~NodeNetwork() = default;
	virtual void send(int to, std::vector<char> &&bytes) = 0;
	virtual void log(const std::string &line) = 0;
};

// What the protocol gives a step waiting at an all-reduce (ComputeSide::allreduce_in), the sum made as protocol/reduce.h says:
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

// An all-reduce's partial sums, bytes a token: a node's own first (its share of a value put together), then what is
// added word by word (Node::partial_out)
struct AllreduceBytes {
	size_t own = 0, added = 0;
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
	// added), Node::done at its end. On a stage that takes a handoff (handoff_round, protocol/names.h), first
	// Node::partial_out of the handoff with nothing of its own: the step waits for its sum. On a stage before the
	// last, what it hands on (Node::hidden_out) as soon as it is made: with a handoff, before its partial sum of the
	// handoff, which is not waited for (the step ends). At the last stage, of a step whose head runs: the head's input
	// (Node::hidden_out) before the head's all-reduce, whose partial sum is the best token of the shard's rows of the
	// head and its logit (head_round)
	virtual void compute(StepJob &&j) = 0;
	// The head's rows of this node's shard on the head's input of step `step` (what the last stage hands on, H(G - 1,
	// step), after its tokens): their best token and its logit, 8 bytes, as a node of the last stage gives its own at
	// the head's all-reduce; then Node::head_made. Of no KV cache: asked of a node of any other stage, whatever
	// it holds of the request, a step of it being computed or not
	virtual void head(const RunId &run, int32_t step, std::vector<char> &&input) = 0;
	// What the protocol has of the all-reduce the step waits at (AllreduceInput); what is not of that run's KV cache
	// version, step and all-reduce, or comes once the step has what ends its wait, is dropped
	virtual void allreduce_in(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&in) = 0;
	virtual void forget(uint32_t run_no) = 0;		// its KV cache goes, and its step being computed
	virtual void snapshot(const RunId &run, uint32_t kv_cache_version) = 0;	// asked between steps; then Node::snapshot_ready
	// a KV cache put in place, of n_past positions: the one before goes, and its step being computed with it
	virtual void restore(const RunId &run, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob) = 0;
	// load shard, which this node's storage holds, as load epoch `load_epoch`: every KV cache goes; then Node::loaded.
	// A failed loaded may also come after one that said it was done: the shard cannot be computed here (a shard of a
	// stage that reads tables whose rows none of the nodes that hold them gives: Layout::holds_tables), as if it had not
	// loaded
	virtual void load(int shard, uint32_t load_epoch) = 0;
	// the bytes of shard's weights as a storage holds them (the model's, known before any shard loads): what a node
	// pulls of the nodes that hold it, in ranges (W(q, r)), when its own storage does not
	virtual uint64_t shard_bytes(int shard) const = 0;
	// how many tokens before a step's its rows of the tables stage g reads are of (the PLE table's n-grams'; 0: none): the
	// model's, known before any shard loads (the node that reads the rows works out which tokens they are of)
	virtual int rows_history(int g) const = 0;
	// The all-reduces of a step on stage g but the head's, by number: their partial sums' bytes a token, the model's,
	// the same on every node and for the whole run, known before any shard loads
	virtual const std::vector<AllreduceBytes> &allreduce_bytes(int g) const = 0;
	// ... of stage g's handoff (handoff_round), which stage g + 1 adds: the model's as well (none: g hands off none)
	virtual AllreduceBytes handoff_bytes(int g) const = 0;
};

// The order in which the steps ready on a node take its CPU, one at a time: the smaller claim first, fewer tokens
// first, then the run admitted first, so a stage's nodes compute the same request's stretch at once. No run waits for
// ever: a step of one token takes a node's CPU for one stage's stretch of it, so runs fewer than the stages leave it free
// most of the time, and a prompt's steps wait only for those of requests admitted before.
inline uint64_t run_turn(uint32_t epoch, int lane) { return (uint64_t)epoch << 8 | (uint8_t)lane; }
inline uint64_t step_claim(int T, const RunId &run) { return (uint64_t)(uint32_t)T << 40 | run.turn; }

// What the protocol asks of the node's storage: the checkpoints of requests' KV caches (docs/protocol.md, "Checkpoints"),
// the shards' weights ("Shards"), and the tables' rows a node holds read for others ("Tables"). They outlive the process. The defaults keep nothing.
// A storage that writes them later takes one while no more than checkpoints_unwritten_max bytes would wait to be
// written: a checkpoint step's, one of each shard the node stores (store), of the largest checkpoint (checkpoint_most),
// for each lane.
inline size_t checkpoints_unwritten_max(int lanes, int store, size_t checkpoint_most)
{
	return (size_t)(lanes > 1 ? lanes : 1) * (size_t)(store > 1 ? store : 1) * checkpoint_most;
}
struct NodeStorage {
	virtual ~NodeStorage() = default;
	// takes the checkpoint; false: not kept (the protocol does not say it holds it). A storage may write it
	// later: a read has it meanwhile
	virtual bool checkpoint_put(const CheckpointId &, std::vector<char> &&) { return false; }
	// whether it would take a checkpoint of `bytes`, put after those waiting to be written and `coming` bytes of others
	// put before it (the copies coming to the node), as checkpoint_put takes one: none waits nor comes, or all of
	// them within its cap; one that writes at once has room
	virtual bool checkpoint_room(size_t /*incoming*/, size_t /*bytes*/) const { return false; }
	// reads a checkpoint off the node's loop, so that a slow storage holds up no message and no step; the
	// node is told by Node::checkpoint_read_done, later (never from within this call), whether it
	// could be read, and its bytes. start: this node starts from it, a step waits for it (else another node does,
	// or a copy: device/storage.h, StorageTier); asked again with start, one being read goes as such
	virtual void checkpoint_read(const CheckpointId &, bool /*start*/) {}
	virtual void checkpoint_drop(const CheckpointId &) {}
	// (a checkpoint put is written: the node is told by Node::checkpoint_written, later, never from
	// within checkpoint_put; one dropped or put again before it is written is not told of)
	// the node's life learnt of the others' echoes, greater than its storage had (it was wiped): kept for its next start,
	// which takes the one after it
	virtual void incarnation_put(uint32_t) {}
	// A shard's weights, in ranges (W(q, r): `bytes` of them from `offset`), read off the node's loop for the
	// nodes that pull them (the node is told by Node::shard_read_done, later, whether it could be, and its bytes), and
	// written as they are pulled into it (told by Node::shard_written, later); once every range of shard q is written,
	// shard_stored: the storage holds q from then on, and outlives the process with it
	virtual void shard_read(int /*q*/, int /*r*/, uint64_t /*offset*/, size_t /*bytes*/) {}
	virtual void shard_write(int /*q*/, int /*r*/, uint64_t /*offset*/, std::vector<char> &&) {}
	virtual void shard_stored(int /*q*/) {}
	// The rows of the tables stage g reads (R(g, step) of a run's request), of the last T of these tokens (those before
	// them: their history, ComputeSide::rows_history), read off the node's loop for a node that asked them (the node is
	// told by Node::rows_read_done, later, whether they could be, and their bytes); a storage that holds no such tables
	// reads none
	virtual void rows_read(uint32_t /*run_no*/, int /*g*/, int32_t /*step*/, int /*T*/, std::vector<int32_t> && /*tokens*/) {}
};

// a checkpoint the storage holds when the process starts, with when it was put there
struct StoredCheckpoint {
	CheckpointId id;
	uint64_t t = 0;
};

}	// namespace protocol
