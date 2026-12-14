// The simulation of a run (docs/simulation.md): the hosts (every node's process, its protocol, its compute side,
// its storage, its power; the requests' clients) on a fake network (fake_net.h), in virtual time (scheduler.h); the
// faults; the judge. One thread, the events in the scheduler's order, every random draw from the seed (a stream of
// its own for each use, rng.h): the same seed gives the same run, event for event.
//
// A node's storage writes its checkpoints and reads them back one at a time, each its latency and its bytes at its
// rate (HostConfig::storage, base/device.h's Storage, as the runtime charges a device's), off the node's loop.
// Faults: a node's power off (its packets vanish), its restart (memory empty, storage as it was), a
// node stopped (its kernel still takes its messages; it and its compute go on when it runs again), and the
// network's (fake_net.h): a switch down, cuts.
//
// The fake model: fake_model.h.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "base/device.h"
#include "protocol/client.h"
#include "protocol/request_steps.h"
#include "protocol/node.h"
#include "simulator/fake_model.h"
#include "simulator/fake_net.h"
#include "simulator/rng.h"
#include "simulator/scheduler.h"

using CheckpointKey = std::tuple<uint32_t, int, int32_t>;	// request, shard, step

struct HostConfig {
	int allreduces = 2;			// all-reduces a step (the real model: 6 a layer, model/runner.h)
	double step_ms = 260;		// a decode step on a shard (224 shards of nodes equivalent to a Duo 256M: 3.68 s a token over 14 stages)
	size_t hidden_bytes = 32768;	// what a stage hands on, per token
	size_t partial_bytes = 8192;	// a partial sum, per token (the real model's: 8192; a mix's projection 1040; at 16
					// shards a stage, the mixer's input 512 and the FFN's 1536)
	size_t own_bytes = 0;		// ... of it, the node's own, which the sum takes as it is (the real model's: the mixer's
					// input all of it, the FFN's 512 of 1536; NodeProtocol::partial_out)
	int vocab = 248320;
	size_t head_in_bytes = 8192;	// the head's input, which the last stage hands every other stage (the real model's:
					// its last position mixed and normed, n_embd floats)
	double head_ms = 12;		// a shard's rows of the head on it, on a node of another stage (the real model's at 224
					// shards: 2.3 MiB of rows, about a twentieth of what a decode step reads)
	double mem_gbs = 0.4;		// the device's memory bandwidth, GB/s (bytes a ns): a snapshot of a request's
					// state takes twice its bytes at it, as the runtime charges one (Runner::outside;
					// the compute nodes' spec, as src/emulator/devices.py has it). A restore is not charged
	double cb_ms = 1;		// a compute side's answer reaches the protocol up to this long after it is
					// made, at random (the runtime posts it to the node's loop)
	bool warm = true;		// the run starts with every node's home shard already read
	bool blind = false;		// broken clients, to check the checks (ClientProtocol::simulation.blind)
	bool hold = false;		// a broken compute side, to check the checks: a step waiting at an all-reduce
					// keeps the node from the other requests' steps (no yielding)
	// a node's process memory, MiB: the compute side at a step of T tokens
	// (mem_base + mem_tok_kb x T), each request's graph and state (state_kb a token of it), the
	// values the protocol keeps. Over mem_mb (0: not watched) the node is out of memory: it goes off
	double mem_mb = 0, mem_base = 168, mem_tok_kb = 224, graph_mb = 1, state_kb = 6;
	// a state's bytes, as a snapshot or a checkpoint carries it (docs/compute.md): state_mb, and an
	// attention layer's cache, state_attn_mb at state_pos positions, in proportion to the positions
	// used (every shard taken to have one: the larger of the two sizes). tiny: 16 bytes
	double state_mb = 0.4, state_attn_mb = 2.6, state_pos = 2048;
	bool tiny = false;
	double late_cb = 0;		// a step forgotten (or its state replaced, or the shard loaded again)
					// still calls back, at random, a little later, with what it had: its data
					// changed, so that a protocol that took it would go wrong
	Storage storage = { 20, 0 };	// a node's storage: each write or read of a checkpoint its latency, then
					// its bytes at its rate (the device's 20 MB/s); neither: at once, and none
					// lost with the process
	double load_ms = 15000;		// a shard loaded from storage
	double fetch_ms = 12000;	// a shard fetched alone over a node's link (its weights: the tables are not
					// fetched, runtime/rows.h), and read as it comes: read when the fetch ends
	// a step's rows of the tables a token (model/tables.h): of the token embeddings and of the PLE table, how many
	// and the bytes of each (the model's), which a node of stage 0 that does not hold the tables asks for
	int rows_embd = 1, rows_ple = 16;
	double row_embd_bytes = 2176, row_ple_bytes = 72;
};

enum class Power { up, stopped, off };

// one node's compute side: one CPU, a step of each request at a time, the requests in turn
struct FakeCompute {
	struct State {
		int32_t n_past = 0;
		uint64_t hash = 0;
	};
	struct Step {			// a step being computed, or the head's rows of a request (head)
		Job job;
		bool head = false;	// the head's rows of the last stage's input (Compute::head): job.hidden, job.T = 1
		uint64_t no = 0;
		int allreduces_done = 0;	// the all-reduces passed
		uint32_t allreduce = 0;	// the one it waits at (HEAD_ALLREDUCE: the head's)
		size_t own = 0;		// the own bytes of its partial sum at the all-reduce it waits at
		uint64_t acc = 0;	// the step so far
		bool ready = false;	// wants the CPU
		bool waiting = false;	// at an all-reduce
		bool begun = false;
		bool cut = false;	// its piece cut short by a step to go first: left ns of it to compute
		uint64_t left = 0;
		int32_t token = NO_TOKEN;
	};
	int shard = -1;
	uint32_t load_epoch = 0;
	std::map<uint32_t, State> states;
	std::map<uint32_t, Step> steps;
	std::map<uint32_t, Step> heads;		// the head's rows being computed, by request (they take the CPU as steps do)
	bool busy = false, loading = false;
	bool ok = false;			// its shard loaded: it computes on its shard (the judge's fact)
	uint64_t piece = 0, load_no = 0;	// stale timers do nothing
	uint32_t running = 0;			// busy: the request whose piece is computed, and its step
	uint64_t running_no = 0, piece_end = 0;
};

// A node's storage (HostConfig::storage), as the runtime's (runtime/store.h): the shards it holds; its checkpoints
// written; those put and not written yet, read from memory meanwhile and lost with the process; the writes in the
// order they came, the reads asked (before them); whether it is writing or reading one. A restart keeps the shards
// and what is written, and loses the rest (lose_unwritten); wiped, what is written goes too.
struct FakeStore {
	struct Put {
		std::vector<char> data;
		uint64_t t = 0, id = 0;
	};
	std::set<int> shards;
	std::map<CheckpointKey, std::pair<std::vector<char>, uint64_t>> flash;	// written: (bytes, when put)
	std::map<CheckpointKey, Put> unwritten;
	size_t unwritten_bytes = 0;
	std::deque<std::pair<CheckpointKey, uint64_t>> writes;	// a write (its put's id)
	std::deque<CheckpointKey> reads;
	bool busy = false;
	uint64_t puts = 0;	// numbers its puts: a write is of the put it was asked for, not of one put again since
	// a checkpoint put, to be written; refused (false) while others wait and it would take them past `most` bytes
	bool put(const CheckpointKey &k, std::vector<char> &&d, uint64_t t, size_t most);
	void drop(const CheckpointKey &k);	// gone at once, written or not
	// a write done: true when what it wrote is still the put it was asked for (not dropped, nor put again since)
	bool written(const CheckpointKey &k, uint64_t id);
	size_t lose_unwritten();	// the process goes: what was not written, and what it was asked
};

struct Reference {			// a request computed in one place
	std::vector<int32_t> prompt;
	int n_gen = 0;
	RequestSteps steps;
	std::vector<int32_t> tokens;
	std::vector<std::vector<uint64_t>> state;	// by step, by shard: the state's hash after it
	int32_t last() const { return steps.M() + n_gen - 2; }
};

struct Simulation final : Scheduler, Hosts {
	struct NodeIo : Io {
		Simulation &sim;
		int id;
		NodeIo(Simulation &s, int i) : sim(s), id(i) {}
		void send(int to, Msg &&m) override { sim.net.send(id, to, std::move(m), true); }
		void datagram(int to, Msg &&m) override { sim.net.send(id, to, std::move(m), false); }
		void multicast(Msg &&m, int g) override;
		void datagrams_to(int to, std::vector<Msg> &&ms) override { sim.net.send_datagrams(id, to, std::move(ms)); }
		void multicasts(std::vector<Msg> &&ms, int g) override;
		void wake_at(uint64_t t) override;
		void log(const std::string &line) override { sim.log(line); }
		void compute(Job &&j) override;
		void head(uint32_t req_id, int32_t step, std::vector<char> &&input) override;
		void add(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials) override;
		void sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum) override;
		void add_slice(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, uint32_t slice,
			       std::vector<std::vector<char>> &&slices) override;
		void forget(uint32_t req_id) override;
		void snapshot(uint32_t req_id, uint32_t state_version) override;
		void restore(uint32_t req_id, uint32_t state_version, int32_t n_past, std::vector<char> &&blob) override;
		void load(int shard, int from, uint32_t load_epoch) override;
		bool checkpoint_put(uint32_t req_id, int shard, int32_t step, std::vector<char> &&d) override;
		void checkpoint_read(uint32_t req_id, int shard, int32_t step) override;
		void checkpoint_drop(uint32_t req_id, int shard, int32_t step) override;
		void incarnation_kept(uint32_t v) override
		{
			sim.nodes[id].incarnation = v;
			sim.incarnations_learnt++;
		}
		// the step of req_id waiting at this all-reduce, of that state and step (nullptr: none)
		FakeCompute::Step *waiting_at(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce);
	};
	struct ClientIo : Net {
		Simulation &sim;
		int endpoint;
		ClientIo(Simulation &s, int e) : sim(s), endpoint(e) {}
		void send(int to, Msg &&m) override { sim.net.send(endpoint, to, std::move(m), true); }
		void datagram(int to, Msg &&m) override { sim.net.send(endpoint, to, std::move(m), false); }
		void multicast(Msg &&, int) override {}
		void log(const std::string &line) override { sim.log(line); }
	};
	struct Node {
		std::unique_ptr<NodeIo> io;
		std::unique_ptr<NodeProtocol> protocol;
		FakeCompute compute;
		FakeStore store;
		Power power = Power::up;
		uint32_t incarnation = 0;	// 0: not started yet
		uint64_t life = 0;		// bumped at power off and at start: what was scheduled for the old life does nothing
		uint64_t t_ready = 0;		// when it last became ready
		std::deque<Msg> held;		// came while stopped
		std::vector<std::function<void()>> on_resume;	// compute that waited while stopped
		uint64_t moves = 0, refused = 0;	// of its protocols before this one
		// the clients whose address its process knows: a datagram from one came to it directly, or a message
		// from one that a node which knew it passed on (the address goes with it: relayed_from), the runtime's
		// Endpoint learns a client's address so, and only so (runtime/endpoint.h); forgotten when it restarts
		std::set<int> clients_known;
	};
	struct Client {
		std::unique_ptr<ClientIo> io;
		std::unique_ptr<ClientProtocol> c;
		uint64_t t_start = 0;
	};

	Layout lay;
	Link link;		// a node's (the network's rate)
	Settings set;
	HostConfig host;
	uint64_t seed;
	FakeNet net;
	// a stream of draws for each use, each from the seed: one more draw of one kind does not move the others. The
	// run's start, its faults, each node's compute side (the network has its own)
	Rng rng_start, rng_fault;
	std::vector<Rng> rng_cb;
	std::vector<Node> nodes;
	std::vector<Client> clients;		// client i is endpoint lay.N + i
	std::map<uint32_t, Reference> refs;	// by request
	uint64_t serial = 0;
	bool verbose = false;
	uint64_t hash = 1469598103934665603ULL;	// of every event handled (FNV-1a)
	uint64_t delivered = 0, bytes = 0;	// messages the processes took in, and their bytes
	// checkpoints lost with their process before they were written, and refused (too much waiting); the storages'
	// time reading back
	uint64_t checkpoints_lost = 0, checkpoints_refused = 0, read_back_ns = 0;
	// steps whose rows of the tables came from another node, and those whose rows none gave (rows_ns)
	uint64_t rows_remote = 0, rows_none = 0;
	uint64_t storages_wiped = 0, incarnations_learnt = 0;	// restarts with the storage wiped; incarnations learnt
	std::map<int, uint64_t> by_kind;	// messages taken in, by kind
	// records (K_RECORD) taken in, by why they were told (flags): how many, bytes with the header
	std::map<uint16_t, std::pair<uint64_t, uint64_t>> records;
	// how stale the directories are, looked at every second: of the entries the nodes that are on have of
	// the other nodes that are on, the share older than that node's record
	double stale_sum = 0, stale_most = 0;
	uint64_t stale_looks = 0, stale_next = 0;
	void look_at_directories();
	void tally(const Msg &m);	// a message taken in, counted
	std::vector<std::string> wrong;		// lines logged as WRONG
	std::map<std::string, int> counts;	// by what the protocols and clients logged (shown, not checked)
	uint64_t last_fault = 0, last_work = 0;	// when the last fault began or ended; when a step or a shard load last ended
	std::vector<double> slow;		// by node: its compute this many times slower (empty: none)

	Simulation(const Layout &l, const Link &k, const Settings &s, const NetConfig &n, const HostConfig &h, uint64_t seed);
	// a request's client, started at t_start; inherit: a delegate, with the tokens the user has
	int add_client(uint32_t req_id, std::vector<int32_t> prompt, int n_gen, double t_start_s, bool inherit = false);
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);
	uint64_t moves() const;			// nodes assigned to another shard, in all
	uint64_t refused() const;		// assignments not taken

	// the hosts, as the network asks of them (Hosts)
	bool alive(int x) const override { return !net.is_node(x) || (nodes[x].incarnation && nodes[x].power != Power::off); }
	bool running(int x) const override { return !net.is_node(x) || (nodes[x].incarnation && nodes[x].power == Power::up); }
	// at the end of a run, a node that takes part: on, and not cut off from everything (a domain down for good, a
	// cut of it alone for good: as gone as a node off)
	bool takes_part(int x) const { return alive(x) && !net.cut_off(x); }
	uint64_t life_of(int x) const override { return net.is_node(x) ? nodes[x].life : 1; }
	bool there(int x) const override { return net.is_node(x) ? nodes[x].incarnation > 0 : clients[x - lay.N].c != nullptr; }
	bool knows(int node, int client) const override { return nodes[node].clients_known.count(client) > 0; }
	void learn(int node, int client) override { nodes[node].clients_known.insert(client); }
	// a message the receiver's process takes in (the one way in, whatever held it): a stopped node's kernel holds
	// it until the node runs again; an assignment is watched (before_assign, after_assign)
	void take(int to, Msg &&m) override;
	void log(const std::string &line) override;	// a protocol's or client's line, or the simulation's event
	// the shard a node is on, as the judge counts it: it runs, its compute side has read the shard (-1: none)
	int on_shard(int x) const { return running(x) && !nodes[x].compute.loading && nodes[x].compute.ok ? nodes[x].compute.shard : -1; }
	// the nodes a multicast of node n to stage g reaches: those on a shard of g now (they joined the stage's group)
	// in its domain, the access switches not routing multicast (docs/emulator.md), and that are on
	std::vector<int> group(int n, int g) const;
	// after any fault or heal: the network follows (FakeNet::paths_changed); a heal is when a fault ends
	void net_changed(bool heal = true);

	// the compute side (fake_compute.cpp)
	int regular() const { return lay.P < 2 ? 0 : host.allreduces; }	// a step's all-reduces before the head's
	int n_allreduces(int shard, bool final) const;	// a step's all-reduces on that shard, the head's included
	void schedule(int n);
	void piece(int n, uint32_t req_id, uint64_t step_no, uint64_t piece_no);
	void head_done(int n, uint32_t req_id);
	double piece_ns(int T) const;			// a piece of a step of T tokens (on a node not made slower)
	void finish(int n, uint32_t req_id);
	void later_for(int n, uint64_t dt, std::function<void()> fn);	// waits while the node is stopped
	void storage_next(int n);				// the storage's next read, or write
	void answer(int n, std::function<void(NodeProtocol &)> fn);		// a compute side's answer, a little later
	void late_callback(int n, const FakeCompute::Step &r);	// HostConfig::late_cb
	// a step's rows of T tokens to node n on stage g, from the first node in its order (rows_order) that holds the
	// tables g reads, runs and talks with it both ways: a question and its answer a table (both: the simulation's
	// stage 0 reads both), over the links with nothing else on them (Layout::holds_tables, runtime/rows.h); none
	// such: nothing
	std::optional<uint64_t> rows_ns(int n, int g, int T) const;
	std::vector<char> state_blob(int shard, const FakeCompute::State &st) const;
	size_t state_bytes(int32_t n_past) const;	// ... its size
	size_t checkpoint_most() const;			// ... the largest (of state_pos positions)
	void mem_tick();				// HostConfig::mem_mb, every 100 ms
	std::vector<std::string> mem_over;
	double mem_most = 0;
	uint64_t late_cbs = 0;

	// faults
	void start_node(int n);			// its protocol starts with an empty memory
	void power_off(int n);
	void restart(int n, bool wiped = false);	// wiped: its storage lost its incarnation and checkpoints
	void stop(int n);
	void resume(int n);
	void set_domain_down(int d, bool down);	// domain d's access switch
	void set_core(bool down);
	int add_cut(std::set<int> a, std::set<int> b, bool oneway = false);	// b empty: a from everything else
	void remove_cut(int id);
	void fault() { last_fault = now; }
	std::vector<uint64_t> deaths_at;	// by node: when it was last powered off
	std::vector<int> shard_at_death;		// by node: the shard it was on then
	std::vector<uint64_t> stopped_at;	// by node: when it was last stopped

	void note(const std::string &line);	// the simulation's judging: not an event (not in the hash)
	void mix(uint64_t x);

	// invariants.cpp: the omniscient judging
	Reference reference(uint32_t req_id, const std::vector<int32_t> &prompt, int n_gen) const;
	// node x's state of the request in that attempt, if it holds one it can go on from
	const RequestState *usable_state(int x, uint32_t req_id, uint64_t attempt) const;
	uint64_t top_attempt(uint32_t req_id) const;	// the greatest attempt of its clients
	// after the run: the problems found. Every client has its request's tokens, the reference's;
	// nothing was logged WRONG; every shard has a ready node; every ready node has every
	// request's state at its end in its last attempt, bit for bit the reference's
	std::vector<std::string> verify() const;
	std::vector<std::string> let_go() const;
	std::vector<int> ended_broken() const;	// shards left without a usable state of a request at the end
	// A client is about to recompute a request because of those shards. Each shard is judged by who holds
	// a usable state of it (Simulation::held): "no holder" (nobody), "holders on the other side" (none that the
	// client reaches, or a checkpoint that the node to take it does not reach), "holders cannot go on" (in
	// this run again from its start, with the faults frozen at this moment, nobody recomputing and no shard
	// load ending, none of the nodes on it the client reaches got beyond the farthest of those states in the
	// judge's time for a chain that can go on, Times::go_on), "just reconnected" (they could, but a fault
	// ended within the time the client's picture takes to follow), or "should not" (none of these: the
	// recomputation was not needed). And of the recomputation as a whole (shard -1), "information there": the
	// judge's fixed point has the request finish in the attempt it ends, so what it needed was there.
	bool on_recompute(int client, const std::vector<int> &shards);
	struct Verdict {		// of a recomputation, for each shard its client found without a usable state
		uint64_t t;
		int client;
		uint32_t req_id;
		uint64_t attempt;
		int shard;
		std::string why;
	};
	std::vector<Verdict> verdicts;
	std::function<std::unique_ptr<Simulation>()> rebuild;	// this run again from its start (the same seed)
	bool frozen = false;		// a counterfactual: no more faults, no more recomputations, no shard load
					// ends (the nodes stay on their shards as the judge's frozen run has them)
	int recompute_no = 0, stop_at = -1;
	uint64_t expect_hash = 0;	// a counterfactual: the hash the run had at the recomputation it stops at
	bool replayed = false;		// ... and it had it (the counterfactual is this run again)
	// a node is about to get an assignment: does it take away its shard's last usable state
	struct Moved {			// an assignment that took away a shard's farthest usable state of a request
		uint64_t t;
		int node, from, to, by;
		uint32_t req_id;
		bool just;		// the assigner's picture of the shard's other nodes was only just out of date
		int gap;		// steps it was ahead of the best usable state left on the shard (-1: none left)
	};
	std::vector<Moved> moved;
	void before_assign(int node, const Msg &m, std::vector<std::pair<uint32_t, int>> &last_of) const;
	void after_assign(int node, int was_on, int by, const std::vector<std::pair<uint32_t, int>> &last_of);
	// of a run that did not finish: where each request waits
	std::vector<std::string> waiting(size_t most = 16) const;
	std::vector<std::string> problems;	// found while running (a counterfactual that was not this run)

	// judge.cpp: who holds a usable state of a request in an attempt (the judge's fixed point and a
	// recomputation's verdict alike): by the protocol's rules as they stand, from facts only, a node on a
	// shard (Simulation::on_shard) holds a state in its compute side's memory, or the empty state when the attempt
	// starts from the beginning (it holds it, or would take it on hearing of the attempt: R6); it can take its
	// own checkpoint of the shard from the attempt's start on, written or not (C6), and another holder's (D2:
	// any, holders_give; else a giver of the shard), holding no state or any (stuck_takes), up to C6's bound
	// (Simulation::bound), with the tokens it carries (D1). Who reaches whom is asked apart.
	struct Held {
		enum Kind { MEMORY, EMPTY, OWN, GIVEN } kind;
		int node;			// the node on the shard that holds it, or would take it
		int from;			// whose storage the checkpoint is in (OWN: the node's own), -1: none
		int shard;
		int32_t step;			// the state after this step (-1: the empty state)
		const std::vector<char> *data;	// the checkpoint's bytes
	};
	std::vector<Held> held(uint32_t req_id, uint64_t attempt, bool bounded = true) const;
	int32_t bound(uint32_t req_id, uint64_t attempt) const;		// C6's bound, from facts
	int32_t step_of(uint32_t req_id, int32_t n_past) const;
	// The simulation's own judge of whether a shard's chain is broken, sharing no code with the protocol.
	// By shard, the farthest step a node on it gets to (-2: none) in the frozen run, with the steps of
	// nodes on it to begin with (their states, the empty state), and the farthest state held (Simulation::held)
	struct Reach {
		std::vector<int32_t> from, to, best;
	};
	Reach fixed_point(uint32_t req_id, uint64_t attempt) const;
	// The judge's times, from the run's facts (judge.cpp): within `go_on` a chain that can go on goes a step
	// further (a counterfactual runs this long; a node ready this long is where its shard's best is; a run
	// with nothing done this long has settled), within `broken` a broken one is recomputed. Their parts:
	// `find`, the protocol's periods to find a node gone, ask around it and ask again; `get`, a state had by
	// a node without one, from a checkpoint (`read`: its storage's work before it is read, and its read) or
	// from a node of its shard, and its bytes over the links; `pulls`, a step's values pulled; `step`, a step
	// of a whole chunk of the prompt at its slowest, `decode` of a token. And the times of the other
	// checks: `trip`, a datagram from an endpoint to another; `heal`, a client's picture of the nodes
	// following a fault's end; `picture`, how out of date a client's picture of a node may be when its
	// assignment comes; `pass`, the longest request computed once from its start; `tick`, the protocol's
	struct Times {
		uint64_t find = 0, read = 0, get = 0, pulls = 0, step = 0, decode = 0, go_on = 0, broken = 0;
		uint64_t tick = 0, trip = 0, heal = 0, picture = 0, pass = 0;
		int tries = 1;		// how often a question is asked before it is answered, but for a chance in a million
		int ops = 0;		// the storage operations a read waits for, its own included
		size_t checkpoint = 0;	// the largest checkpoint of the run's requests, bytes
		uint64_t snapshot = 0;	// a snapshot of the largest state taken
		uint64_t get_read = 0, get_node = 0;	// get's two ways (judge.cpp): a checkpoint read, a node's state
	};
	Times times() const;
	bool judge = true;			// judge every recomputation with it too, and every second
	std::vector<std::string> disagree;	// where the judge and the counterfactual differ
	// every second: a chain broken and no recomputation for long; a chain whole and no progress
	// for long, with no fault in that time
	void judge_tick();
	struct Watch {
		uint64_t attempt = 0, broken_since = 0, moved_at = 0, assigning = 0, whole_since = 0;
		int64_t progress = -1;
		bool told = false;
	};
	std::map<uint32_t, Watch> watch;
	std::vector<std::string> stalls;
	bool never_recompute = false;		// broken clients, to check the judge: they never recompute
	bool hold_done = true;			// the clients do not say they have every token (until the checks at the
						// end have looked at the nodes' states; --done-at-once: false from the start)
};
