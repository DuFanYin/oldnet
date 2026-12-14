// What the protocol asks of its surroundings (node.h): the network (Net), the compute side (Compute) and the
// node's storage (Store), and what goes between them and the protocol. The simulation (simulator/) gives every
// node made-up ones, the runtime (runtime/) real ones; what gives them needs no more of the protocol than this.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "protocol/msg.h"

// a step for the compute side
struct Job {
	uint32_t req_id = 0;
	uint32_t state_version = 0;		// of the request's state here: what comes back carries it
	int32_t step = 0;
	int32_t pos = 0;		// the position the step starts at: the state's
	int T = 0;			// its tokens
	std::vector<int32_t> tokens;
	std::vector<char> hidden;	// from the stage before (none for stage 0)
	bool final = true;		// the head runs (a prompt's last chunk, a generated token's step)
	bool again = false;		// the request's next step is of as many tokens (a prompt's chunk followed
					// by one of its length, a generated token's step but the last): what the
					// compute side builds for this step it may keep, to run it again
	std::vector<int32_t> next;	// a prompt's chunk followed by another: the next chunk's tokens if the node
					// has them (stage 0 from the request, another stage once that chunk's input
					// is here), so the compute side may read its table rows ahead, behind this
					// step's compute
};

// what a step gave
struct Done {
	std::vector<char> hidden;	// for the next stage (the last stage: none)
	bool has_token = false;		// the last stage, a step whose head runs: the step's token
	int32_t token = NO_TOKEN;
};

// What the protocol asks of the network. Endpoints 0 .. N - 1 are nodes, the others clients. Nothing
// sent is sure to arrive: the protocol pulls again whatever it lacks (R4).
struct Net {
	virtual ~Net() = default;
	// in order per peer, and not lost while the connection to it lasts (TCP); what it holds when
	// the connection breaks is lost (a connect that fails, a peer that restarts, a path broken for
	// longer than the connection's timeout)
	virtual void send(int to, Msg &&m) = 0;
	virtual void datagram(int to, Msg &&m) = 0;	// may be lost, doubled, late (UDP)
	// to the nodes on the shards of stage g (UDP; its group): a stage's partial sums to the stage, the head's to the
	// last stage, the head's input to the other stages
	virtual void multicast(Msg &&m, int g) = 0;
	// several datagrams one after another (a value's pieces): each as datagram or multicast sends it, which is
	// what these do unless the Net takes them together (the simulation does)
	virtual void datagrams_to(int to, std::vector<Msg> &&ms)
	{
		for (Msg &m : ms)
			datagram(to, std::move(m));
	}
	virtual void multicasts(std::vector<Msg> &&ms, int g)
	{
		for (Msg &m : ms)
			multicast(std::move(m), g);
	}
	// NodeProtocol::woken is to be called at time t (or later): a node has datagrams that go only when its link up is
	// free, as it reckons (a checkpoint's pieces: they wait behind everything else it sends), or a decision that
	// waits for that time (NodeProtocol::reached). Without it they go, and are taken, at the node's ticks alone.
	virtual void wake_at(uint64_t /*t*/) {}
	virtual void log(const std::string &line) = 0;
};

// What the protocol asks of the compute side. Requests are independent of each other: a step
// waiting at an all-reduce does not hold up another request's step (the model's yielding).
//
// Its answers come later, as calls into the protocol, each with the load epoch and (for a request) the
// state version it was asked in; the protocol drops those of an older load epoch or state version, so the
// compute side may answer late, or answer work that has been replaced. Between load() and the
// loaded() of its load epoch the protocol asks for no step, snapshot or restore. When the compute side
// cannot do what it was asked (the blob it is given is not a state of its shard, a step fails), it
// says so with NodeProtocol::lost: the protocol takes it that the request's state is gone.
struct Compute {
	virtual ~Compute() = default;
	// one step; then NodeProtocol::partial_out at each all-reduce (saying which of its bytes are its own, not
	// added), NodeProtocol::done at its end. At the last stage, of a step whose head runs: the head's input
	// (NodeProtocol::hidden_out) before the head's all-reduce, whose partial sum is the best token of the shard's
	// rows of the head and its logit (HEAD_ALLREDUCE, protocol/msg.h)
	virtual void compute(Job &&j) = 0;
	// The head's rows of this node's shard on the head's input of step `step` (the last stage's, after its tokens:
	// V_HIDDEN of stage G - 1): their best token and its logit, 8 bytes, as a node of the last stage gives its own at
	// the head's all-reduce; then NodeProtocol::head_made. Of no state: asked of a node of any other stage, whatever
	// it holds of the request, a step of it being computed or not
	virtual void head(uint32_t req_id, int32_t step, std::vector<char> &&input) = 0;
	// The all-reduce the step waits at: the stage's partial sums, in rank order and of one size (this node's own
	// among them), which the compute side adds (their own bytes in rank order, then the rest added; the same bits
	// on every node, whatever its state), goes on with and gives back (NodeProtocol::sum_made); or their sum,
	// from a node that has it (put together of its slices, when the partial sums go in slices)
	virtual void add(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials) = 0;
	virtual void sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum) = 0;
	// Slice `slice` of the partial sums of the all-reduce the step waits at (msg.h, slice_of), in rank order and of
	// one size but the slice's own rank's, its own bytes before it, which the compute side adds as add does (that
	// node's own bytes, then the slices added) and gives back (NodeProtocol::slice_made); the step waits on for the
	// sum (sum_in)
	virtual void add_slice(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, uint32_t slice,
			       std::vector<std::vector<char>> &&slices) = 0;
	virtual void forget(uint32_t req_id) = 0;		// its state goes, and its step being computed
	virtual void snapshot(uint32_t req_id, uint32_t state_version) = 0;	// asked between steps; then NodeProtocol::snapshot_ready
	virtual void restore(uint32_t req_id, uint32_t state_version, int32_t n_past, std::vector<char> &&blob) = 0;
	// load shard (from >= 0: fetched from that node's storage into this one's, and read as it comes; once all of it
	// came, NodeProtocol::stored) as load epoch `load_epoch`: every state goes; then NodeProtocol::loaded. A failed
	// loaded may also come after one that said it was done: the shard cannot be computed here (a shard of a stage
	// that reads tables whose rows none of the nodes that hold them gives: Layout::holds_tables), as if it had not
	// loaded
	virtual void load(int shard, int from, uint32_t load_epoch) = 0;
};

// The order in which the steps ready on a node take its CPU, one at a time: the smaller claim first. Fewer tokens
// first (a decode step before a prompt's chunk, whose stretches between all-reduces are as many times as long),
// then the lower request number. Every node of a stage holds the same requests' steps and orders them alike, so
// its nodes compute the same request's stretch at once and its all-reduces are not kept waiting by a node busy
// with another request. The runtime's CPU (Turns) and the simulation's (Simulation::schedule) both go by it.
inline uint64_t step_claim(int T, uint32_t req_id)
{
	return (uint64_t)(uint32_t)T << 32 | req_id;
}

// What the protocol asks of the node's storage beyond the shards: the checkpoints of requests' states
// (C1, docs/protocol.md). They outlive the process. The defaults keep nothing.
// A storage that writes them later takes one while no more than checkpoints_unwritten_max bytes would wait to
// be written (the runtime's DiskStore, the simulation's): a storage slower than the checkpoints come keeps
// fewer copies, not more memory.
//
// That is a checkpoint step's: one of each shard the node stores (C1: its own shard's, and the others' pushed to
// it), store of the layout's largest checkpoint, checkpoint_most (one when it stores none). A node that has come
// to store more shards (up to store_cap) keeps fewer copies while its storage is behind. The runtime takes
// checkpoint_most from the model (runtime/budget.h), the simulation from its states' size.
inline size_t checkpoints_unwritten_max(int store, size_t checkpoint_most)
{
	return (size_t)(store > 1 ? store : 1) * checkpoint_most;
}
struct Store {
	virtual ~Store() = default;
	// takes the checkpoint; false: not kept (the protocol does not say it holds it). A storage may write it
	// later: a read has it meanwhile
	virtual bool checkpoint_put(uint32_t, int /*shard*/, int32_t /*step*/, std::vector<char> &&) { return false; }
	// reads a checkpoint off the node's loop, so that a slow storage holds up no message and no step; the
	// node is told by NodeProtocol::checkpoint_read_done, later (never from within this call), whether it
	// could be read, and its bytes
	virtual void checkpoint_read(uint32_t, int /*shard*/, int32_t /*step*/) {}
	virtual void checkpoint_drop(uint32_t, int, int32_t) {}
	// (a checkpoint put is written: the node is told by NodeProtocol::checkpoint_written, later, never from
	// within checkpoint_put; one dropped or put again before it is written is not told of)
	// the node's incarnation, greater than its storage had (it was wiped): kept for its next start
	virtual void incarnation_kept(uint32_t) {}
};

// a checkpoint the storage holds when the process starts, with when it was put there
struct CheckpointHeld {
	uint32_t req_id = 0;
	int32_t shard = -1, step = -1;
	uint64_t t = 0;
};

struct Io : Net, Compute, Store {};
