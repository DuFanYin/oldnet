// The simulation's world (docs/simulation.md): every node's protocol, the requests' clients, made-up
// compute, a made-up network, virtual time, faults. One thread, one queue of events ordered by (time,
// number), every random draw from the seed: the same seed gives the same run, event for event.
//
// The network: nodes on access switches (one switch: a star; more: a tree through a core switch);
// the clients hang off the core switch. A message takes the links' delays and its bytes'
// serialisation on every link it crosses (2 on one switch, 4 across the core), and it waits on its sender's
// link up behind the messages sent before it, and on its receiver's link down behind those that reached the
// receiver's access switch before it (a switch serves a port in the order packets come: the link down is
// taken when the message gets to the switch, an event then, not when it is sent); the links to and from the
// core do not queue. Shards fetched share the links among themselves, apart from the messages. Reliable
// messages go as the runtime sends them
// (runtime/net.cpp, runtime/endpoint.cpp): a connection a sender opens to each endpoint, in order;
// a connect that does not succeed within a second fails, and what was sent meanwhile is lost, and so
// is what is sent in the second after; a connection whose path is broken holds what it was given and
// delivers it when the path heals, unless the path stays broken for the connection timeout; one to a
// process that has since restarted is reset; reset, what it held is lost, and the next message too
// (its write fails). Datagrams (UDP) are dropped while there is no path, and lost at random, an IP
// packet at `loss`. A message to oneself is handed back. A node sends a client only once its process has had a
// datagram from it, or a message of it another node passed on, with the client's address as that node knew it
// (the runtime learns a client's address so); a connection made before goes on. A node's
// storage writes its checkpoints and reads them back one at a time, each its latency and its bytes at its rate
// (FakeConfig::storage, base/device.h's Storage, as the runtime charges a device's), off the node's loop.
// Faults: a node's power off (its packets vanish), its restart (memory empty, storage as it was), a
// node stopped (its kernel still takes its messages; it and its compute go on when it runs again), a
// node cut off, a switch down, and cuts: two sets of endpoints that cannot reach each other while
// both reach the rest (a partition is a set cut from everything else).
//
// The made-up model: model.h.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "base/device.h"
#include "protocol/client.h"
#include "protocol/division.h"
#include "protocol/node.h"
#include "simulator/fake_model.h"

using CheckpointKey = std::tuple<uint32_t, int, int32_t>;	// request, shard, step

struct Rng {			// splitmix64
	uint64_t s;
	explicit Rng(uint64_t seed = 0) : s(seed) {}
	uint64_t next()
	{
		uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
		z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
		return z ^ (z >> 31);
	}
	double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

// A connection's message under loss, as TCP repairs it: how much later than without loss it comes whole.
// lost[s]: how many times its segment s was lost (0: it came the first time), the segments one seg ns apart.
// A lost segment is resent when the third later segment of the message to come has come (fast retransmit:
// it comes a round trip after that one), or, with fewer than three after it, at the retransmission timeout
// rto; each resend lost again waits the timeout, doubled each time. The message comes when its last segment
// does. Not counted: a later message's segments, which would make the duplicate acks a lost tail waits for
// (pessimistic), Linux's tail loss probe and RACK (which find a lost tail sooner when more than one segment
// is out), the window halved after a loss, the resent segments' own time on the links.
uint64_t tcp_late(const std::vector<int> &lost, uint64_t seg, uint64_t rtt, uint64_t rto);

struct NetConfig {
	double delay_ms = 0.2;		// one-way, per link
	double rate_mbit = 100;		// a node's link to its access switch, each way
	double core_mbit = 1000;	// an access switch's link to the core switch, each way
	double loss = 0;		// IP packets lost at random: a datagram larger than one goes in fragments of
					// mtu - 20 bytes, and is lost when one of them is; a connection's message goes in
					// segments of mtu - 52 bytes, each resent as TCP does (tcp_late), the message late
	int mtu = 1500;
	double jitter = 0;		// a message takes up to this fraction longer, at random
	double tcp_timeout_s = TCP_TIMEOUT_S;	// a connection whose path is broken this long is reset
	double connect_s = CONNECT_S;		// a connect gives up after this long; sends this long after are lost
	double dup = 0;			// datagrams delivered twice, at random
	double late = 0;		// datagrams that come up to late_s later, at random
	double late_s = 5;
	bool no_pulls = false;		// a broken network, to check the checks: no pull from a node reaches a node
};

struct FakeConfig {
	int allreduces = 2;			// all-reduces a step (the real model: 2 a layer)
	double step_ms = 260;		// a decode step on a shard (224 shards of nodes equivalent to a Duo 256M: 3.68 s a token over 14 stages)
	size_t hidden_bytes = 32768;	// what a stage hands on, per token
	size_t partial_bytes = 8192;	// a partial sum, per token
	int vocab = 248320;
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
					// fetched, runtime/rows.h)
	// a step's rows of the tables a token (model/tables.h): of the token embeddings and of the PLE table, how many
	// and the bytes of each (the model's), which a node of stage 0 that does not hold the tables asks for
	int rows_embd = 1, rows_ple = 16;
	double row_embd_bytes = 2176, row_ple_bytes = 72;
};

enum class Power { up, stopped, off };

struct World;

// one node's compute side: one CPU, a step of each request at a time, the requests in turn
struct Fake {
	struct St {
		int32_t n_past = 0;
		uint64_t hash = 0;
	};
	struct Run {			// a step being computed
		Job job;
		uint64_t no = 0;
		int allreduces_done = 0;	// the all-reduces passed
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
	std::map<uint32_t, St> states;
	std::map<uint32_t, Run> runs;
	bool busy = false, loading = false;
	bool ok = false;			// its shard loaded: it computes on its shard (the judge's fact)
	uint64_t piece = 0, load_no = 0;	// stale timers do nothing
	uint32_t running = 0;			// busy: the request whose piece is computed, and its run
	uint64_t running_no = 0, piece_end = 0;
};

struct Reference {			// a request computed in one place
	std::vector<int32_t> prompt;
	int n_gen = 0;
	Division div;
	std::vector<int32_t> tokens;
	std::vector<std::vector<uint64_t>> state;	// by step, by shard: the state's hash after it
	int32_t last() const { return div.M() + n_gen - 2; }
};

struct World {
	struct NodeIo : Io {
		World &w;
		int id;
		NodeIo(World &w_, int i) : w(w_), id(i) {}
		void send(int to, Msg &&m) override { w.send(id, to, std::move(m), true); }
		void datagram(int to, Msg &&m) override { w.send(id, to, std::move(m), false); }
		void multicast(Msg &&m) override;
		void datagrams_to(int to, std::vector<Msg> &&ms) override { w.send_datagrams(id, to, std::move(ms)); }
		void multicasts(std::vector<Msg> &&ms) override;
		void wake_at(uint64_t t) override;
		void log(const std::string &line) override { w.log(line); }
		void compute(Job &&j) override;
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
			w.nodes[id].incarnation = v;
			w.incarnations_learnt++;
		}
	};
	struct ClientIo : Net {
		World &w;
		int endpoint;
		ClientIo(World &w_, int e) : w(w_), endpoint(e) {}
		void send(int to, Msg &&m) override { w.send(endpoint, to, std::move(m), true); }
		void datagram(int to, Msg &&m) override { w.send(endpoint, to, std::move(m), false); }
		void multicast(Msg &&) override {}
		void log(const std::string &line) override { w.log(line); }
	};
	struct Node {
		std::unique_ptr<NodeIo> io;
		std::unique_ptr<NodeProtocol> protocol;
		Fake fake;
		Power power = Power::up;
		bool cut = false;
		uint32_t incarnation = 0;	// 0: not started yet
		uint64_t life = 0;		// bumped at power off and at start: what was scheduled for the old life does nothing
		uint64_t t_ready = 0;		// when it last became ready
		std::deque<Msg> held;		// came while stopped
		std::vector<std::function<void()>> on_resume;	// compute that waited while stopped
		uint64_t moves = 0, refused = 0;	// of its protocols before this one
		// the checkpoints put and not written yet, read from memory meanwhile, and lost with the process
		// (as the runtime's writer thread: runtime/store.h); the writes in the order they came, the reads
		// asked (before them); whether the storage is writing or reading one
		struct Put {
			std::vector<char> data;
			uint64_t t = 0, id = 0;
		};
		std::map<CheckpointKey, Put> unwritten;
		size_t unwritten_bytes = 0;
		std::deque<std::pair<CheckpointKey, uint64_t>> writes;	// a write (its put's id)
		std::deque<CheckpointKey> reads;
		bool busy = false;
		// the clients whose address its process knows: a datagram from one came to it directly, or a message
		// from one that a node which knew it passed on (the address goes with it: relayed_from), the runtime's
		// Endpoint learns a client's address so, and only so (runtime/endpoint.h); forgotten when it restarts
		std::set<int> clients_known;
		size_t lose_unwritten()	// the process goes: what its storage had not written, and what it was asked
		{
			const size_t n = unwritten.size();
			unwritten.clear();
			unwritten_bytes = 0;
			writes.clear();
			reads.clear();
			busy = false;
			return n;
		}
	};
	struct Cl {
		std::unique_ptr<ClientIo> io;
		std::unique_ptr<ClientProtocol> c;
		uint64_t t_start = 0;
	};
	struct Event {
		uint64_t t, no;
		std::function<void()> fn;
		bool operator>(const Event &o) const { return t != o.t ? t > o.t : no > o.no; }
	};
	struct Cut {
		std::set<int> a, b;
		bool oneway = false;	// only from a to b (b non-empty)
	};
	// a sender's connection to an endpoint (the runtime's Endpoint::Conn), for the sender's life
	struct Conn {
		ConnState st = ConnState::CONNECTING;
		uint64_t since = 0;		// CONNECTING: begun; DEAD: failed
		uint64_t peer = 0;		// UP: the life of the process it is connected to
		uint64_t broken = 0;		// UP: since when its path does not work (0: it works)
		uint64_t generation = 0;	// its deliveries: those of one replaced do nothing
		uint64_t last = 0;		// the latest arrival it has given
		// when the last of its messages on its way reaches the receiver's switch (a
		// connection's segments stay in order on the way, as one flow's packets do: a message does not
		// pass the larger one before it, which the core's store-and-forward of whole messages would let it)
		uint64_t at_switch = 0;
		uint64_t seq = 0;		// its messages numbered (which one reached the switch)
		static constexpr uint64_t ON_WAY = UINT64_MAX;
		struct Out {
			Msg m;
			uint64_t t = 0;		// when it arrives (0: not on its way: the path is broken; ON_WAY: on its
						// way, not yet at the receiver's switch)
			uint64_t jitter = 0;	// added to when it arrives, drawn when it was sent
			uint64_t repair = 0;	// so is TCP's repair of its lost segments (tcp_repair)
			uint64_t seq = 0;
		};
		std::deque<Out> q;		// given, not delivered yet, in order
		bool pumping = false;
	};
	struct Transfer {		// a shard fetch, sharing the links it crosses with the others
		int from, to;
		double bits;		// left
		double rate = 0;	// bits per second now (0: its path is broken)
		uint64_t broken_since = 0;
		std::function<void(bool)> done;
		std::function<bool()> wanted;	// false: cut short, done(false) (the load it is for replaced)
	};

	Layout lay;
	NetConfig net;
	FakeConfig fc;
	uint64_t seed;
	// a stream of draws for each use, each from the seed: one more draw of one kind does not move
	// the others. The network's by sending endpoint, the compute side's by node.
	Rng rng_start, rng_fault;
	// Connections' losses (tcp_repair) draw from a stream of their own, and only with loss: a run without
	// loss is as before, and one with loss draws its datagrams' fates as before.
	std::vector<Rng> rng_net, rng_cb, rng_tcp;
	Rng &net_rng(int endpoint);
	Rng &tcp_rng(int endpoint);
	std::vector<Node> nodes;
	std::vector<std::set<int>> stored;	// by node: the shards its storage really holds
	// by node: the checkpoints its storage holds, written, (request, shard, step) -> (bytes, when put)
	std::vector<std::map<CheckpointKey, std::pair<std::vector<char>, uint64_t>>> flash;
	std::vector<Cl> clients;		// client i is endpoint lay.N + i
	std::map<uint32_t, Reference> refs;	// by request
	uint64_t now = 0, no = 0, serial = 0;
	std::priority_queue<Event, std::vector<Event>, std::greater<Event>> queue;
	std::map<std::pair<int, int>, Conn> conns;	// by (sender, receiver)
	std::map<uint64_t, Transfer> transfers;
	uint64_t transfer_no = 0, flowed_at = 0, flow_gen = 0;
	std::set<int> leaves_down;
	bool core_down = false;
	std::map<int, Cut> cuts;
	int cut_no = 0;
	bool verbose = false;
	uint64_t hash = 1469598103934665603ULL;	// of every event handled (FNV-1a)
	uint64_t delivered = 0, dropped = 0, bytes = 0;
	// fetches stopped (their load replaced, their source a new process), checkpoints lost with
	// their process before they were written, and refused (too much waiting); the storages' time reading back
	uint64_t fetches_cut = 0, checkpoints_lost = 0, checkpoints_refused = 0, read_back_ns = 0;
	// steps whose rows of the tables came from another node, and those whose rows none gave (rows_ns)
	uint64_t rows_remote = 0, rows_none = 0;
	uint64_t storages_wiped = 0, incarnations_learnt = 0;	// restarts with the storage wiped; incarnations learnt
	uint64_t to_unknown_client = 0;		// messages a node could not send a client: it does not know its address
	std::map<int, uint64_t> by_kind;	// messages delivered, by kind
	// records (K_RECORD) delivered, by why they were told (flags): how many, bytes with the header
	std::map<uint16_t, std::pair<uint64_t, uint64_t>> records;
	// how stale the directories are, looked at every second: of the entries the nodes that are on have of
	// the other nodes that are on, the share older than that node's record
	double stale_sum = 0, stale_most = 0;
	uint64_t stale_looks = 0, stale_next = 0;
	void look_at_directories();
	void tally(const Msg &m);	// a message delivered, counted
	std::vector<std::string> wrong;		// lines logged as WRONG
	std::map<std::string, int> counts;	// by what the protocols and clients logged (shown, not checked)
	uint64_t last_fault = 0, last_work = 0;	// when the last fault began or ended; when a step or a shard load last ended
	std::vector<double> slow;		// by node: its compute this many times slower (empty: none)

	World(const Layout &l, const NetConfig &n, const FakeConfig &f, uint64_t seed);
	// a request's client, started at t_start; inherit: a delegate, with the tokens the user has
	int add_client(uint32_t req_id, std::vector<int32_t> prompt, int n_gen, double t_start_s, bool inherit = false);
	void at(uint64_t t, std::function<void()> fn);
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);
	uint64_t moves() const;			// nodes assigned to another shard, in all
	uint64_t refused() const;		// assignments not taken

	// the network (net.cpp)
	bool is_node(int e) const { return e >= 0 && e < lay.N; }
	bool is_endpoint(int e) const { return e >= 0 && e < lay.N + (int)clients.size(); }
	bool alive(int x) const { return !is_node(x) || (nodes[x].incarnation && nodes[x].power != Power::off); }	// its process is
	bool running(int x) const { return !is_node(x) || (nodes[x].incarnation && nodes[x].power == Power::up); }	// ... and runs
	uint64_t life_of(int x) const { return is_node(x) ? nodes[x].life : 1; }
	bool reachable(int a, int b) const;	// a's packets reach b: both on, and a path from a to b
	bool path(int a, int b) const;		// the network from a to b works (power aside)
	bool conn(int a, int b) const { return reachable(a, b) && reachable(b, a); }	// a connection works both ways
	// the shard a node is on, as the judge counts it: it runs, its compute side has read the shard (-1: none)
	int on_shard(int x) const { return running(x) && !nodes[x].fake.loading && nodes[x].fake.ok ? nodes[x].fake.shard : -1; }
	// a's datagrams get to b: both on, a path from a to b, and from a node to a client once the node has
	// (or is sure to have) the client's address
	bool datagram(int a, int b) const;
	bool relaying() const { return lay.set.relay && lay.set.relays > 0; }
	// c, a running node x hears, passes on x's datagrams to y
	bool via(int x, int c, int y) const;
	// a question from a and its answer get between them, as the network and the relay settings allow
	// (fake_net.cpp; whether a and b run aside). reach_sets: the same for every two nodes at once, as bit
	// sets (out[a] has b's bit when a reaches b)
	bool reach(int a, int b) const;
	std::vector<std::vector<uint64_t>> reach_sets() const;
	int leaf_of(int a) const { return a < lay.N ? lay.leaf[a] : -1; }
	// a message's trip from a to b with nothing else on the links (what a round trip, a handshake and the jitter
	// are reckoned from)
	uint64_t latency(int a, int b, size_t bytes) const;
	// a connection's message of `bytes` sent (again) now from a to b: how much later it comes for its
	// segments lost (NetConfig::loss), drawn (tcp_late; the timeout the kernel's least, 200 ms, or 3
	// round trips if longer, srtt + 4 rttvar with rttvar srtt / 2)
	uint64_t tcp_repair(int a, int b, size_t bytes);
	// when a message sent at t0 reaches the receiver's access switch, out of the sender's
	// link up (taken now, in the order of sending); then, at that time, via_switch hands it on, and down
	// takes the receiver's link down for it from then: when it arrives
	uint64_t to_switch(int a, int b, size_t bytes, uint64_t t0);
	void via_switch(uint64_t t, std::function<void(uint64_t)> fn);
	uint64_t down(int b, size_t bytes, uint64_t t);
	std::map<int, uint64_t> up_free, down_free;	// by endpoint: when its link is free
	// by (sender, receiver): when its last datagram arrives (but those late or doubled on purpose): one path's
	// queues keep the order its datagrams were sent in, jitter or not
	std::map<std::pair<int, int>, uint64_t> path_last;
	uint64_t mc_out = 0;		// a multicast being sent: when it left the sender's link up (once for all)
	void reliable_at_switch(std::pair<int, int> k, uint64_t generation, uint64_t seq, uint64_t t);
	std::function<void(int, const Msg &)> on_hand;	// --check-net: takes every message delivered instead
	void send(int from, int to, Msg &&m, bool reliable);
	// Datagrams one after another from one endpoint to another (a value's pieces): each lost on its own, as one
	// sent alone is; the others go in bundles of at most BUNDLE bytes of data, a bundle through the network as one
	// datagram of their bytes and headers (store-and-forward), its pieces handed in order when it comes. A bundle is
	// what a multicast datagram was before values went in pieces of one packet: the events stay as many.
	static constexpr size_t BUNDLE = 60000;
	void send_datagrams(int from, int to, std::vector<Msg> &&ms);
	void datagrams_go(int from, int to, std::vector<Msg> &&ms);	// ... a bundle, or one alone
	bool may_send(int from, int to, const Msg &m);		// the checks of anything sent
	void hand(int to, Msg &&m);			// a message the receiver's process takes in
	void datagram_in(int from, int to, Msg &&m);	// ... that came as a datagram
	void connect(std::pair<int, int> k);		// a connection being made: made now, or given up
	void retime(Conn &c, int from, int to, bool handshake);	// its messages sent again (a path healed, a connect made)
	void pump(std::pair<int, int> k, uint64_t generation);	// a connection's next message arrives
	void reset(Conn &c);				// a connection reset: what it held is lost
	void net_changed(bool heal = true);		// after any fault or heal: the connections, who talks to whom
	void sweep();					// every second: connections broken too long reset
	void bulk(int from, int to, double bytes, std::function<void(bool)> done, std::function<bool()> wanted = {});
	void reflow();
	// who talks to whom (both running, a connection between them), and when that last changed
	std::vector<char> talk;
	std::vector<uint64_t> talk_changed;
	std::vector<uint64_t> heals;		// when two endpoints that could not talk came to (a fault ended)
	uint64_t changed(int a, int b) const;	// when talk between them last changed (0: never)
	void init_talk();

	// the compute side (fake_compute.cpp)
	int regular() const { return lay.P < 2 ? 0 : fc.allreduces; }	// a step's all-reduces before the head's
	int n_allreduces(int shard, bool final) const;	// a step's all-reduces on that shard, the head's included
	void schedule(int n);
	void piece(int n, uint32_t req_id, uint64_t run_no, uint64_t piece_no);
	double piece_ns(int T) const;			// a piece of a step of T tokens (on a node not made slower)
	void finish(int n, uint32_t req_id);
	void later_for(int n, uint64_t dt, std::function<void()> fn);	// waits while the node is stopped
	void storage_next(int n);				// the storage's next read, or write
	void answer(int n, std::function<void(NodeProtocol &)> fn);		// a compute side's answer, a little later
	void late_callback(int n, const Fake::Run &r);	// FakeConfig::late_cb
	// a step's rows of T tokens to node n, from the first node in its order (rows_order) that holds the tables, runs
	// and talks with it both ways: a question and its answer a table, over the links with nothing else on them
	// (Layout::holds_tables, runtime/rows.h); none such: nothing
	std::optional<uint64_t> rows_ns(int n, int T) const;
	std::vector<char> state_blob(int shard, const Fake::St &st) const;
	size_t state_bytes(int32_t n_past) const;	// ... its size
	size_t checkpoint_most() const;			// ... the largest (of state_pos positions)
	void mem_tick();				// FakeConfig::mem_mb, every 100 ms
	std::vector<std::string> mem_over;
	double mem_most = 0;
	uint64_t late_cbs = 0;

	// faults
	void start_node(int n);			// its protocol starts with an empty memory
	void power_off(int n);
	void restart(int n, bool wiped = false);	// wiped: its storage lost its incarnation and checkpoints
	void stop(int n);
	void resume(int n);
	void set_cut(int n, bool cut);
	void set_leaf(int leaf, bool down);
	void set_core(bool down);
	int add_cut(std::set<int> a, std::set<int> b, bool oneway = false);	// b empty: a from everything else
	void remove_cut(int id);
	void fault() { last_fault = now; }
	std::vector<uint64_t> deaths_at;	// by node: when it was last powered off
	std::vector<int> shard_at_death;		// by node: the shard it was on then
	std::vector<uint64_t> stopped_at;	// by node: when it was last stopped

	void log(const std::string &line);	// a protocol's or client's line, or the world's event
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
	// a usable state of it (World::held): "no holder" (nobody), "holders on the other side" (none that the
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
	std::function<std::unique_ptr<World>()> rebuild;	// this run again from its start (the same seed)
	bool frozen = false;		// a counterfactual: no more faults, no more recomputations, no shard load
					// ends (the nodes stay on their shards as the judge's frozen world has them)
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
	// shard (World::on_shard) holds a state in its compute side's memory, or the empty state when the attempt
	// starts from the beginning (it holds it, or would take it on hearing of the attempt: R6); it can take its
	// own checkpoint of the shard from the attempt's start on, written or not (C6), and another holder's (D2:
	// any, holders_give; else a giver of the shard), holding no state or any (stuck_takes), up to C6's bound
	// (World::bound), with the tokens it carries (D1). Who reaches whom is asked apart.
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
	// By shard, the farthest step a node on it gets to (-2: none) in the frozen world, with the steps of
	// nodes on it to begin with (their states, the empty state), and the farthest state held (World::held)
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
