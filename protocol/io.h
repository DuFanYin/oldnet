// What the protocol asks of its surroundings (node.h): the network (NodeNetwork), the compute side (ComputeSide), the
// node's storage (NodeStorage) and its device's coordinators (CoordinatorRoleHost), and what goes between them and the protocol.
// The simulation (simulator/) gives every node made-up ones, the runtime (runtime/) real ones; what gives them needs no
// more of the protocol than this.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "protocol/msg.h"
#include "protocol/pieces.h"

namespace protocol {

// a step for the compute side
struct StepJob {
	uint32_t request_id = 0;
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
	// on a stage that reads tables this node does not hold (Layout::holds_tables): the step's rows of them, v_rows, had
	// of a node that holds them; else none (the compute side reads its storage's)
	std::vector<char> rows;
};

// what a step gave at its end (what its stage hands on was given as it was made: Node::hidden_out)
struct StepResult {
	bool has_token = false;		// the last stage, a step whose head runs: the step's token
	int32_t token = no_token;
};

// What the protocol asks of the network. The endpoints are the nodes, the coordinators their devices hold and the
// requesters (Layout::is_node). Nothing sent is sure to arrive: the protocol pulls again whatever it lacks (Pull).
struct NodeNetwork {
	virtual ~NodeNetwork() = default;
	// A datagram (UDP): it may be lost, doubled, late. Every message is one (a value larger goes in pieces: pieces.h);
	// what is lost, whoever needs it asks for again. A process sends through its link up (Uplink), which calls these.
	virtual void datagram(int to, Msg &&m) = 0;
	// several datagrams one after another (a value's pieces, made): each as datagram sends it, which is what this
	// does unless the NodeNetwork takes them together (the simulation does)
	virtual void datagrams_to(int to, std::vector<Msg> &&ms)
	{
		for (Msg &m : ms)
			datagram(to, std::move(m));
	}
	// a value's datagrams described (PieceRun: its bytes read in place), to node `to`: made (PieceRun::msgs) and sent as
	// datagrams_to sends them, unless the NodeNetwork sends them as they are (the runtime does) or takes them together
	// (the simulation does)
	virtual void pieces_to(int to, const PieceRun &r) { datagrams_to(to, r.msgs()); }
	// Node::woken is to be called at time t (or later), for datagrams that wait for the node's link up or a decision
	// that waits for that time. Without it they go, and are taken, at the node's ticks alone.
	virtual void wake_at(uint64_t /*t*/) {}
	virtual void log(const std::string &line) = 0;
	// The trace: one line for each transition of the protocol's state, to check a run against the specification.
	// Nothing is decided by it, and nothing is made for it unless tracing() says so.
	virtual bool tracing() const { return false; }
	virtual void trace(const std::string & /*line*/) {}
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

// What the protocol asks of the compute side. Requests are independent of each other: a step
// waiting at an all-reduce does not hold up another request's step (the model's yielding).
//
// Its answers come later, as calls into the protocol, each with the load epoch and (for a request) the
// state version it was asked in; the protocol drops those of an older load epoch or KV cache version, so the
// compute side may answer late, or answer work that has been replaced. Between load() and the
// loaded() of its load epoch the protocol asks for no step, snapshot or restore. When the compute side
// cannot do what it was asked (the blob it is given is not a KV cache of its shard, a step fails), it
// says so with Node::kv_cache_lost: the protocol takes it that the request's KV cache is gone.
struct ComputeSide {
	virtual ~ComputeSide() = default;
	// one step; then Node::partial_out at each all-reduce (saying which of its bytes are its own, not
	// added), Node::done at its end. On a stage that takes a handoff (handoff_allreduce, protocol/msg.h), first
	// Node::partial_out of the handoff with nothing of its own: the step waits for its sum. On a stage before the
	// last, what it hands on (Node::hidden_out) as soon as it is made: with a handoff, before its partial sum of the
	// handoff, which is not waited for (the step ends). At the last stage, of a step whose head runs: the head's input
	// (Node::hidden_out) before the head's all-reduce, whose partial sum is the best token of the shard's rows of the
	// head and its logit (head_allreduce)
	virtual void compute(StepJob &&j) = 0;
	// The head's rows of this node's shard on the head's input of step `step` (the last stage's, after its tokens:
	// v_hidden of stage G - 1): their best token and its logit, 8 bytes, as a node of the last stage gives its own at
	// the head's all-reduce; then Node::head_made. Of no KV cache: asked of a node of any other stage, whatever
	// it holds of the request, a step of it being computed or not
	virtual void head(uint32_t request_id, int32_t step, std::vector<char> &&input) = 0;
	// What the protocol has of the all-reduce the step waits at (AllreduceInput); what is not of that request's KV cache
	// version, step and all-reduce, or comes once the step has what ends its wait, is dropped
	virtual void allreduce_in(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&in) = 0;
	virtual void forget(uint32_t request_id) = 0;		// its KV cache goes, and its step being computed
	virtual void snapshot(uint32_t request_id, uint32_t kv_cache_version) = 0;	// asked between steps; then Node::snapshot_ready
	virtual void restore(uint32_t request_id, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob) = 0;
	// load shard, which this node's storage holds, as load epoch `load_epoch`: every KV cache goes; then Node::loaded.
	// A failed loaded may also come after one that said it was done: the shard cannot be computed here (a shard of a
	// stage that reads tables whose rows none of the nodes that hold them gives: Layout::holds_tables), as if it had not
	// loaded
	virtual void load(int shard, uint32_t load_epoch) = 0;
	// the bytes of shard's weights as a storage holds them (the model's, known before any shard loads): what a node
	// pulls of the nodes that hold it, in ranges (v_shard), when its own storage does not
	virtual uint64_t shard_bytes(int shard) const = 0;
	// how many tokens before a step's its rows of the tables stage g reads are of (the PLE table's n-grams'; 0: none): the
	// model's, known before any shard loads (RowsAsk carries them)
	virtual int rows_history(int g) const = 0;
	// The all-reduces of a step on stage g but the head's, by number: their partial sums' bytes a token, the model's,
	// the same on every node and for the whole run, known before any shard loads. With them every node tells alike
	// how an all-reduce goes (whole or in slices: AllreduceForms::sliced), the nodes computing the step and those
	// waiting for its values with no KV cache. One not among them goes whole
	virtual const std::vector<AllreduceBytes> &allreduce_bytes(int g) const = 0;
	// ... of stage g's handoff (handoff_allreduce), which stage g + 1 adds: the model's as well (none: g hands off none)
	virtual AllreduceBytes handoff_bytes(int g) const = 0;
};

// The order in which the steps ready on a node take its CPU, one at a time: the smaller claim first, fewer tokens
// first, then the lower request number, so a stage's nodes compute the same request's stretch at once.
inline uint64_t step_claim(int T, uint32_t request_id)
{
	return (uint64_t)(uint32_t)T << 32 | request_id;
}

// What the protocol asks of the node's storage: the checkpoints of requests' KV caches (docs/protocol.md, "Checkpoints"),
// the shards' weights ("Shards"), and the tables' rows a node holds read for others ("Tables"). They outlive the process. The defaults keep nothing.
// A storage that writes them later takes one while no more than checkpoints_unwritten_max bytes would wait to be
// written: a checkpoint step's, one of each shard the node stores (store), of the largest checkpoint (checkpoint_most).
inline size_t checkpoints_unwritten_max(int store, size_t checkpoint_most)
{
	return (size_t)(store > 1 ? store : 1) * checkpoint_most;
}
// A node keeps the bytes of at most this many of its checkpoints for its copies at once
// (CheckpointReplication::copy_begins).
constexpr int checkpoints_given_most = 2;
// A node reads at most this many steps' rows of the tables for others at once (TableRowsGiving): one read as the one
// before goes out; one more is told to ask another node, so that what it holds for them is the same however many ask
constexpr int rows_reads_most = 2;
struct NodeStorage {
	virtual ~NodeStorage() = default;
	// takes the checkpoint; false: not kept (the protocol does not say it holds it). A storage may write it
	// later: a read has it meanwhile
	virtual bool checkpoint_put(uint32_t, int /*shard*/, int32_t /*step*/, std::vector<char> &&) { return false; }
	// whether it would take a checkpoint of `bytes`, put after those waiting to be written and `coming` bytes of others
	// put before it (the copies coming to the node), as checkpoint_put takes one: none waits nor comes, or all of
	// them within its cap; one that writes at once has room
	virtual bool checkpoint_room(size_t /*incoming*/, size_t /*bytes*/) const { return false; }
	// reads a checkpoint off the node's loop, so that a slow storage holds up no message and no step; the
	// node is told by Node::checkpoint_read_done, later (never from within this call), whether it
	// could be read, and its bytes. start: this node starts from it, a step waits for it (else another node does,
	// or a copy: device/storage.h, StorageTier); asked again with start, one being read goes as such
	virtual void checkpoint_read(uint32_t, int /*shard*/, int32_t /*step*/, bool /*start*/) {}
	virtual void checkpoint_drop(uint32_t, int, int32_t) {}
	// (a checkpoint put is written: the node is told by Node::checkpoint_written, later, never from
	// within checkpoint_put; one dropped or put again before it is written is not told of)
	// the node's incarnation, greater than its storage had (it was wiped): kept for its next start
	virtual void incarnation_put(uint32_t) {}
	// A shard's weights, in ranges (v_shard W(q, r): `bytes` of them from `offset`), read off the node's loop for the
	// nodes that pull them (the node is told by Node::shard_read_done, later, whether it could be, and its bytes), and
	// written as they are pulled into it (told by Node::shard_written, later); once every range of shard q is written,
	// shard_stored: the storage holds q from then on, and outlives the process with it
	virtual void shard_read(int /*q*/, int /*r*/, uint64_t /*offset*/, size_t /*bytes*/) {}
	virtual void shard_write(int /*q*/, int /*r*/, uint64_t /*offset*/, std::vector<char> &&) {}
	virtual void shard_stored(int /*q*/) {}
	// The rows of the tables stage g reads (v_rows W(g, step) of a request), of the last T of these tokens (those before
	// them: their history, ComputeSide::rows_history), read off the node's loop for a node that asked them (the node is
	// told by Node::rows_read_done, later, whether they could be, and their bytes); a storage that holds no such tables
	// reads none
	virtual void rows_read(uint32_t /*request_id*/, int /*g*/, int32_t /*step*/, int /*T*/, std::vector<int32_t> && /*tokens*/) {}
};

// a checkpoint the storage holds when the process starts, with when it was put there
struct StoredCheckpoint {
	uint32_t request_id = 0;
	int32_t shard = -1, step = -1;
	uint64_t t = 0;
};

// A request's coordinator as a node that takes the role over starts it (protocol/succession.h): what it rebuilds from the
// node, which every node holds: the request with the tokens the node has, the attempt, and the completed checkpoint as
// the coordinator's polls told it
struct CoordinatorStart {
	uint32_t request_id = 0;
	Request request;
	uint64_t attempt = 0;
	int32_t completed_checkpoint = -1;
};

// What the node asks of its device beyond its own part: to hold a request's coordinator (the node has left its shard), and
// to hold it no more (it steps down for one before it in the order). A coordinator that ends by itself (it has every
// token, and every node has heard so: Coordinator::told_done) the device ends, and tells the node (Node::coordinator_ended).
struct CoordinatorRoleHost {
	virtual ~CoordinatorRoleHost() = default;
	// at time t, the time of the node's event
	virtual void coordinator_begins(uint64_t t, CoordinatorStart &&s) = 0;
	virtual void coordinator_ends(uint64_t t, uint32_t request_id) = 0;
};

}	// namespace protocol
