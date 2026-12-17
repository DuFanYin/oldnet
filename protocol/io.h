// What the protocol asks of its surroundings (node.h): the network (NodeNetwork), the compute side (ComputeSide), the
// node's storage (NodeStorage) and its device's clients (ClientRoleHost), and what goes between them and the protocol.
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
struct StepResult {
	std::vector<char> hidden;	// for the next stage (the last stage: none)
	bool has_token = false;		// the last stage, a step whose head runs: the step's token
	int32_t token = NO_TOKEN;
};

// What the protocol asks of the network. The endpoints are the nodes, the clients their devices hold and the
// requesters (Layout::is_node). Nothing sent is sure to arrive: the protocol pulls again whatever it lacks (Pull).
struct NodeNetwork {
	virtual ~NodeNetwork() = default;
	// in order per peer, and not lost while the connection to it lasts (TCP); what it holds when
	// the connection breaks is lost (a connect that fails, a peer that restarts, a path broken for
	// longer than the connection's timeout)
	virtual void send(int to, Msg &&m) = 0;
	virtual void datagram(int to, Msg &&m) = 0;	// may be lost, doubled, late (UDP)
	// to the nodes on the shards of stage g (UDP; its group): a stage's partial sums to the stage, the head's to the
	// last stage, the head's input to the other stages
	virtual void multicast(Msg &&m, int g) = 0;
	// several datagrams one after another (a value's pieces): each as datagram or multicast sends it, which is
	// what these do unless the NodeNetwork takes them together (the simulation does)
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
	// a value's datagrams described (PieceRun: its bytes read in place), to node `to` or to stage g's group: made
	// (PieceRun::msgs) and sent as datagrams_to and multicasts send them, unless the NodeNetwork sends them as they
	// are (the runtime does)
	virtual void pieces_to(int to, const PieceRun &r) { datagrams_to(to, r.msgs()); }
	virtual void pieces_multicast(const PieceRun &r, int g) { multicasts(r.msgs(), g); }
	// Node::woken is to be called at time t (or later): a node has datagrams that go only when its link up is
	// free, as it reckons (a checkpoint's pieces: they wait behind everything else it sends), or a decision that
	// waits for that time (NodeClock::reached). Without it they go, and are taken, at the node's ticks alone.
	virtual void wake_at(uint64_t /*t*/) {}
	virtual void log(const std::string &line) = 0;
	// The trace: one line for each transition of the protocol's state (where a node is, a request's life on it, its
	// state, a dead end, the client's role, a client's decisions), for whoever follows a run step by step and checks
	// it against the specification. Nothing is decided by it, and nothing is made for it unless tracing() says so.
	virtual bool tracing() const { return false; }
	virtual void trace(const std::string & /*line*/) {}
};

// What the protocol gives a step waiting at an all-reduce (ComputeSide::allreduce_in), the sum made as base/reduce.h says:
// the same bits on every node, whatever its state
struct AllreduceInput {
	enum Kind : uint8_t {
		SUM,		// the sum, from a node that has it (put together of its slices, when the partial sums go in
				// slices: join_slices): the step goes on with it
		PARTIALS,	// the stage's partial sums, in rank order and of one size (this node's own among them; the
				// head's: bests, best_of), which the compute side adds, goes on with and gives back
				// (Node::sum_out)
		SLICE,		// slice `slice` of the stage's partial sums (slice_of), in rank order and of one size but the
				// slice's own rank's, its own bytes before it, which the compute side adds as it adds
				// PARTIALS (that node's own bytes, then the slices added) and gives back
				// (Node::sum_out); the step waits on for the sum
	} what = SUM;
	uint32_t slice = 0;				// SLICE's
	std::vector<char> sum;				// SUM's
	std::vector<std::vector<char>> parts;		// PARTIALS's, SLICE's
	static AllreduceInput of_sum(std::vector<char> &&s)
	{
		AllreduceInput in;
		in.sum = std::move(s);
		return in;
	}
	static AllreduceInput of_partials(std::vector<std::vector<char>> &&p)
	{
		AllreduceInput in;
		in.what = PARTIALS;
		in.parts = std::move(p);
		return in;
	}
	static AllreduceInput of_slice(uint32_t slice, std::vector<std::vector<char>> &&p)
	{
		AllreduceInput in;
		in.what = SLICE;
		in.slice = slice;
		in.parts = std::move(p);
		return in;
	}
};

// What the protocol asks of the compute side. Requests are independent of each other: a step
// waiting at an all-reduce does not hold up another request's step (the model's yielding).
//
// Its answers come later, as calls into the protocol, each with the load epoch and (for a request) the
// state version it was asked in; the protocol drops those of an older load epoch or state version, so the
// compute side may answer late, or answer work that has been replaced. Between load() and the
// loaded() of its load epoch the protocol asks for no step, snapshot or restore. When the compute side
// cannot do what it was asked (the blob it is given is not a state of its shard, a step fails), it
// says so with Node::lost: the protocol takes it that the request's state is gone.
struct ComputeSide {
	virtual ~ComputeSide() = default;
	// one step; then Node::partial_out at each all-reduce (saying which of its bytes are its own, not
	// added), Node::done at its end. At the last stage, of a step whose head runs: the head's input
	// (Node::hidden_out) before the head's all-reduce, whose partial sum is the best token of the shard's
	// rows of the head and its logit (HEAD_ALLREDUCE, protocol/msg.h)
	virtual void compute(StepJob &&j) = 0;
	// The head's rows of this node's shard on the head's input of step `step` (the last stage's, after its tokens:
	// V_HIDDEN of stage G - 1): their best token and its logit, 8 bytes, as a node of the last stage gives its own at
	// the head's all-reduce; then Node::head_made. Of no state: asked of a node of any other stage, whatever
	// it holds of the request, a step of it being computed or not
	virtual void head(uint32_t req_id, int32_t step, std::vector<char> &&input) = 0;
	// What the protocol has of the all-reduce the step waits at (AllreduceInput); what is not of that request's state
	// version, step and all-reduce, or comes once the step has what ends its wait, is dropped
	virtual void allreduce_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, AllreduceInput &&in) = 0;
	virtual void forget(uint32_t req_id) = 0;		// its state goes, and its step being computed
	virtual void snapshot(uint32_t req_id, uint32_t state_version) = 0;	// asked between steps; then Node::snapshot_ready
	virtual void restore(uint32_t req_id, uint32_t state_version, int32_t n_past, std::vector<char> &&blob) = 0;
	// load shard (from >= 0: fetched from that node's storage into this one's, and read as it comes; once all of it
	// came, Node::stored) as load epoch `load_epoch`: every state goes; then Node::loaded. A failed
	// loaded may also come after one that said it was done: the shard cannot be computed here (a shard of a stage
	// that reads tables whose rows none of the nodes that hold them gives: Layout::holds_tables), as if it had not
	// loaded
	virtual void load(int shard, int from, uint32_t load_epoch) = 0;
};

// The order in which the steps ready on a node take its CPU, one at a time: the smaller claim first. Fewer tokens
// first (a decode step before a prompt's chunk, whose stretches between all-reduces are as many times as long),
// then the lower request number. Every node of a stage holds the same requests' steps and orders them alike, so
// its nodes compute the same request's stretch at once and its all-reduces are not kept waiting by a node busy
// with another request. The runtime's CPU (CpuTurns) and the simulation's (FakeCompute::schedule) both go by it.
inline uint64_t step_claim(int T, uint32_t req_id)
{
	return (uint64_t)(uint32_t)T << 32 | req_id;
}

// What the protocol asks of the node's storage beyond the shards: the checkpoints of requests' states
// (docs/protocol.md, "Checkpoints"). They outlive the process. The defaults keep nothing.
// A storage that writes them later takes one while no more than checkpoints_unwritten_max bytes would wait to
// be written (the runtime's DiskStorage, the simulation's): a storage slower than the checkpoints come keeps
// fewer copies, not more memory.
//
// That is a checkpoint step's: one of each shard the node stores (Take and keep: its own shard's, and the others'
// pushed to it), store of the layout's largest checkpoint, checkpoint_most (one when it stores none). A node that has
// come to store more shards (up to store_cap) keeps fewer copies while its storage is behind. The runtime takes
// checkpoint_most from the model (runtime/node/budget.h), the simulation from its states' size.
inline size_t checkpoints_unwritten_max(int store, size_t checkpoint_most)
{
	return (size_t)(store > 1 ? store : 1) * checkpoint_most;
}
// The cap holds the copies coming to a node too: a storer takes a copy pushed to it only if its storage has room for it
// after what waits and the copies coming (NodeStorage::checkpoint_room), so a link slower than the checkpoints come
// also keeps fewer copies, not more memory. And a pusher keeps the bytes of at most this many of its checkpoints for
// its copies at once (Checkpointing::copy_begins): the newest's round, and the one before for a storer still taking it.
constexpr int CHECKPOINTS_GIVEN_MOST = 2;
struct NodeStorage {
	virtual ~NodeStorage() = default;
	// takes the checkpoint; false: not kept (the protocol does not say it holds it). A storage may write it
	// later: a read has it meanwhile
	virtual bool checkpoint_put(uint32_t, int /*shard*/, int32_t /*step*/, std::vector<char> &&) { return false; }
	// whether it would take a checkpoint of `bytes`, put after those waiting to be written and `coming` bytes of others
	// put before it (the copies coming to the node), as checkpoint_put takes one: none waits nor comes, or all of
	// them within its cap; one that writes at once has room
	virtual bool checkpoint_room(size_t /*coming*/, size_t /*bytes*/) const { return false; }
	// reads a checkpoint off the node's loop, so that a slow storage holds up no message and no step; the
	// node is told by Node::checkpoint_read_done, later (never from within this call), whether it
	// could be read, and its bytes
	virtual void checkpoint_read(uint32_t, int /*shard*/, int32_t /*step*/) {}
	virtual void checkpoint_drop(uint32_t, int, int32_t) {}
	// (a checkpoint put is written: the node is told by Node::checkpoint_written, later, never from
	// within checkpoint_put; one dropped or put again before it is written is not told of)
	// the node's incarnation, greater than its storage had (it was wiped): kept for its next start
	virtual void incarnation_kept(uint32_t) {}
};

// a checkpoint the storage holds when the process starts, with when it was put there
struct StoredCheckpoint {
	uint32_t req_id = 0;
	int32_t shard = -1, step = -1;
	uint64_t t = 0;
};

// A request's client as a node that takes the role over starts it (protocol/succession.h): what it rebuilds from the
// node, which every node holds: the request with the tokens the node has, the attempt, the common checkpoint and the
// level below as the client's polls told them
struct ClientStart {
	uint32_t req_id = 0;
	Request request;
	uint64_t attempt = 0;
	int32_t common = -1, below = -1;
};

// What the node asks of its device beyond its own part: to hold a request's client (the node has left its shard), and
// to hold it no more (it yields to one before it in the order). A client that ends by itself (it has every
// token, and every node has heard so: Client::told_done) the device ends, and tells the node (Node::client_ended).
struct ClientRoleHost {
	virtual ~ClientRoleHost() = default;
	// at time t, the time of the node's event
	virtual void client_begins(uint64_t t, ClientStart &&s) = 0;
	virtual void client_ends(uint64_t t, uint32_t req_id) = 0;
};

struct NodeIo : NodeNetwork, ComputeSide, NodeStorage {};

}	// namespace protocol
