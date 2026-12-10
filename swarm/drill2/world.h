// The drill's world (the design notes, section 13): every node's protocol core, the
// conversations' clients, made-up compute, a made-up network, virtual time, faults. One thread, one
// queue of events ordered by (time, number), every random draw from the seed: the same seed gives
// the same run, event for event.
//
// The network: nodes on access switches (one switch: a star; more: a tree through a core switch);
// the clients hang off the core switch. A message takes the links' delays and its bytes'
// serialisation on every link it crosses (2 on one switch, 4 across the core); with
// NetConfig::queue it also waits behind the messages before it on its sender's link up and its
// receiver's link down (the switches do not queue). Reliable messages (TCP) are kept in order per
// pair and held while the pair cannot reach each other (TCP retransmits after a heal; what a
// connection held is lost when it could not deliver for the connection timeout); datagrams (UDP)
// are dropped then, and lost at random at `loss`.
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
#include <vector>

#include "swarm/core2/client.h"
#include "swarm/core2/core.h"
#include "swarm/drill2/model.h"

struct Rng {			// splitmix64
	uint64_t s;
	explicit Rng(uint64_t seed) : s(seed) {}
	uint64_t next()
	{
		uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
		z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
		return z ^ (z >> 31);
	}
	double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct NetConfig {
	double delay_ms = 0.2;		// one-way, per link
	double rate_mbit = 100;		// a node's link to its access switch, each way
	double core_mbit = 1000;	// an access switch's link to the core switch, each way
	double loss = 0;		// datagrams lost at random
	double jitter = 0;		// a message takes up to this fraction longer, at random
	double tcp_timeout_s = 20;	// a connection that cannot deliver this long is reset, what it held lost
	bool queue = false;		// M47: messages queue on each endpoint's link up and its link down, first
					// in first out (shares copied still share the links apart from them)
	double dup = 0;			// M47: datagrams delivered twice, at random
	double late = 0;		// M47: datagrams that come up to late_s later, at random
	double late_s = 5;
};

struct FakeConfig {
	int syncs = 2;			// syncs a step (the real model: 2 a layer)
	double step_ms = 260;		// a decode step on a seat (the Duo 256M at 224 seats: 3.68 s a token over 14 groups)
	size_t hidden_bytes = 32768;	// what a group hands on, per token
	size_t part_bytes = 8192;	// a partial sum, per token
	int vocab = 248320;
	double snapshot_ms = 50;	// a conversation's whole state saved
	bool warm = true;		// the run starts with every node's home share already read
	bool blind = false;		// broken clients, to check the checks (Client::blind)
	bool hold = false;		// a broken compute side, to check the checks: a step waiting at a sync
					// keeps the node from the other conversations' steps (no yielding)
	// M47: a node's process memory (section 11.1), MiB: the compute side at a step of T tokens
	// (mem_base + mem_tok_kb x T), each conversation's graph and state (state_kb a token of it), the
	// values the core keeps. Over mem_mb (0: not watched) the node is out of memory: it goes off
	double mem_mb = 0, mem_base = 168, mem_tok_kb = 224, graph_mb = 1, state_kb = 6;
	// M47: a state's bytes, as a snapshot or a save carries it (section 11.1, C2): state_mb, and an
	// attention layer's cache, state_attn_mb at state_pos positions, in proportion to the positions
	// used (every seat taken to have one: the larger of the two sizes). tiny: 8 bytes, as before
	double state_mb = 0.4, state_attn_mb = 2.6, state_pos = 2048;
	bool tiny = false;
	double late_cb = 0;		// M47: a step forgotten (or its state replaced, or the share read again)
					// still calls back, at random, a little later, with what it had: its data
					// changed, so that a core that took it would go wrong
};

enum class Power { up, stopped, off };

struct World;

// one node's compute side: one CPU, a step of each conversation at a time, the conversations in turn
struct Fake {
	struct St {
		int32_t n_past = 0;
		uint64_t hash = 0;
	};
	struct Run {			// a step being computed
		Job job;
		uint64_t no = 0;
		int seg = 0;		// the syncs passed
		uint64_t acc = 0;	// the step so far
		bool ready = false;	// wants the CPU
		bool waiting = false;	// at a sync
		bool begun = false;
		int32_t token = NO_TOKEN;
	};
	int seat = -1;
	uint32_t epoch = 0;
	std::map<uint32_t, St> states;
	std::map<uint32_t, Run> runs;
	bool busy = false, loading = false;
	bool ok = false;			// its share read: it computes on its seat (the judge's fact)
	uint64_t piece = 0, load_no = 0;	// stale timers do nothing
	uint32_t last = 0;			// the conversation that had the CPU last
};

struct Reference {			// a conversation computed in one place
	std::vector<int32_t> prompt;
	int n_gen = 0;
	Division div;
	std::vector<int32_t> tokens;
	std::vector<std::vector<uint64_t>> state;	// by step, by seat: the state's hash after it
};

struct World {
	struct NodeIo : Io {
		World &w;
		int id;
		NodeIo(World &w_, int i) : w(w_), id(i) {}
		void send(int to, Msg &&m) override { w.send(id, to, std::move(m), true); }
		void datagram(int to, Msg &&m) override { w.send(id, to, std::move(m), false); }
		void multicast(Msg &&m) override;
		void log(const std::string &line) override { w.log(line); }
		void compute(Job &&j) override;
		std::vector<char> sum(uint32_t conv, int32_t step, uint32_t sync, std::vector<std::vector<char>> &&parts) override;
		void sum_in(uint32_t conv, uint32_t gen, int32_t step, uint32_t sync, std::vector<char> &&sum) override;
		void forget(uint32_t conv) override;
		void snapshot(uint32_t conv, uint32_t gen) override;
		void restore(uint32_t conv, uint32_t gen, int32_t n_past, std::vector<char> &&blob) override;
		void load(int seat, int from, uint32_t epoch) override;
		void unstore(int seat) override { w.stored[id].erase(seat); }
		void save_put(uint32_t conv, int seat, int32_t step, const std::vector<char> &d) override
		{
			w.flash[id][{ conv, seat, step }] = { d, w.now };
		}
		bool save_get(uint32_t conv, int seat, int32_t step, std::vector<char> &d) override
		{
			auto it = w.flash[id].find({ conv, seat, step });
			if (it == w.flash[id].end())
				return false;
			d = it->second.first;
			return true;
		}
		void save_drop(uint32_t conv, int seat, int32_t step) override { w.flash[id].erase({ conv, seat, step }); }
	};
	struct ClientIo : Net {
		World &w;
		int ep;
		ClientIo(World &w_, int e) : w(w_), ep(e) {}
		void send(int to, Msg &&m) override { w.send(ep, to, std::move(m), true); }
		void datagram(int to, Msg &&m) override { w.send(ep, to, std::move(m), false); }
		void multicast(Msg &&) override {}
		void log(const std::string &line) override { w.log(line); }
	};
	struct Node {
		std::unique_ptr<NodeIo> io;
		std::unique_ptr<Core> core;
		Fake fake;
		Power power = Power::up;
		bool cut = false;
		uint32_t inc = 0;		// its incarnation (0: not started yet)
		uint64_t life = 0;		// bumped at power off: what was scheduled for the old life does nothing
		uint64_t t_ready = 0;		// when it last became ready
		std::deque<Msg> held;		// came while stopped, or before it started
		std::vector<std::function<void()>> on_resume;	// compute that waited while stopped
	};
	struct Cl {
		std::unique_ptr<ClientIo> io;
		std::unique_ptr<Client> c;
		uint64_t t_start = 0;
	};
	struct Event {
		uint64_t t, no;
		std::function<void()> fn;
		bool operator>(const Event &o) const { return t != o.t ? t > o.t : no > o.no; }
	};
	struct Cut {
		std::set<int> a, b;
		bool oneway = false;	// M47: only from a to b (b non-empty)
	};
	struct Transfer {		// a bulk copy (a share), sharing the links it crosses with the others
		int from, to;
		double bits;		// left
		double rate = 0;	// bits per second now (0: its path is broken)
		uint64_t broken_since = 0;
		std::function<void(bool)> done;
	};

	Layout lay;
	NetConfig net;
	FakeConfig fc;
	Rng rng;
	std::vector<Node> nodes;
	std::vector<std::set<int>> stored;	// by node: the shares its storage really holds
	// by node: the saves its storage holds (M45), (conversation, seat, step) -> (bytes, when put)
	std::vector<std::map<std::tuple<uint32_t, int, int32_t>, std::pair<std::vector<char>, uint64_t>>> flash;
	std::vector<Cl> clients;		// client i is endpoint lay.N + i
	std::map<uint32_t, Reference> refs;	// by conversation
	uint64_t now = 0, no = 0, serial = 0;
	std::priority_queue<Event, std::vector<Event>, std::greater<Event>> queue;
	std::map<std::pair<int, int>, std::deque<Msg>> pending;	// reliable, waiting for a path
	std::map<std::pair<int, int>, uint64_t> held_since;
	std::map<std::pair<int, int>, uint64_t> last_at;	// reliable: the last delivery time per pair
	std::map<uint64_t, Transfer> transfers;
	uint64_t transfer_no = 0, flowed_at = 0, flow_gen = 0;
	std::set<int> leaves_down;
	bool core_down = false;
	std::map<int, Cut> cuts;
	int cut_no = 0;
	bool verbose = false;
	uint64_t hash = 1469598103934665603ULL;	// of every event handled (FNV-1a)
	uint64_t delivered = 0, dropped = 0, bytes = 0, pushes = 0;
	std::map<int, uint64_t> by_kind;	// messages delivered, by kind
	std::vector<std::string> wrong;		// lines logged as WRONG
	std::map<std::string, int> counts;	// by what the cores and clients logged
	uint64_t last_fault = 0, last_step = 0;	// when the last fault began or ended; when a step last ended
	std::vector<double> slow;		// by node: its compute this many times slower (empty: none)
	// the omniscient judging (checks.cpp)
	struct Verdict {		// of a start-over, for each seat its client found without a usable state
		uint64_t t;
		int client;
		uint32_t conv;
		uint64_t round;
		int seat;
		std::string why;
	};
	struct Moved {			// an assignment that took away a seat's farthest usable state of a conversation
		uint64_t t;
		int node, from, to, by;
		uint32_t conv;
		bool just;		// the other nodes of the seat had only just gone
		int gap;		// steps it was ahead of the best usable state left on the seat (-1: none left)
	};
	std::function<std::unique_ptr<World>()> rebuild;	// this run again from its start (the same seed)
	bool frozen = false;		// a counterfactual: no more faults, no more start-overs
	int startover_no = 0, stop_at = -1;
	std::vector<uint64_t> heals, deaths_at;	// when faults ended; by node: when it was last powered off
	std::vector<Verdict> verdicts;
	std::vector<Moved> moved;
	double span_s = 10;		// how long a counterfactual is given

	World(const Layout &l, const NetConfig &n, const FakeConfig &f, uint64_t seed);
	// a conversation's client, started at t_start; have: tokens the user already has (a delegate)
	int add_client(uint32_t conv, std::vector<int32_t> prompt, int n_gen, double t_start_s, bool inherit = false);
	void at(uint64_t t, std::function<void()> fn);
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);

	// the network
	bool is_node(int e) const { return e >= 0 && e < lay.N; }
	bool reachable(int a, int b) const;	// both on, and a path between them
	bool path(int a, int b) const;		// the network between them works (power aside)
	int leaf_of(int a) const { return a < lay.N ? lay.leaf[a] : -1; }
	uint64_t latency(int a, int b, size_t bytes) const;
	uint64_t arrive(int a, int b, size_t bytes);	// when a message sent now arrives (NetConfig::queue)
	void late_callback(int n, const Fake::Run &r);	// FakeConfig::late_cb
	void mem_tick();				// FakeConfig::mem_mb, every 100 ms
	std::vector<std::string> mem_over;
	double mem_most = 0;
	uint64_t late_cbs = 0;
	std::map<int, uint64_t> up_free, down_free;	// by endpoint: when its link is free (NetConfig::queue)
	uint64_t mc_out = 0;		// a multicast being sent: when it left the sender's link up (once for all)
	void send(int from, int to, Msg &&m, bool reliable);
	void deliver(int to, Msg &&m, bool reliable);
	void flush();				// reliable messages whose pair can reach each other again
	void hold(int from, int to, Msg &&m, bool front);
	void sweep();				// every second: connections held too long reset
	void bulk(int from, int to, double bytes, std::function<void(bool)> done);
	void reflow();

	// the compute side (fake.cpp)
	void schedule(int n);
	void piece(int n, uint32_t conv, uint64_t run_no, uint64_t piece_no);
	void finish(int n, uint32_t conv);
	int n_syncs(int seat, const Job &j) const;
	void later_for(int n, uint64_t dt, std::function<void()> fn);	// waits while the node is stopped

	// faults
	void start_node(int n);			// its core starts with an empty memory
	void power_off(int n);
	void restart(int n);
	void stop(int n);
	void resume(int n);
	void set_cut(int n, bool cut);
	void set_leaf(int leaf, bool down);
	void set_core(bool down);
	int add_cut(std::set<int> a, std::set<int> b, bool oneway = false);	// b empty: a from everything else
	bool conn(int a, int b) const { return reachable(a, b) && reachable(b, a); }	// a connection works both ways
	void remove_cut(int id);
	void fault() { last_fault = now; }
	void healed() { last_fault = now; heals.push_back(now); }

	void log(const std::string &line);
	void mix(uint64_t x);

	// checks.cpp
	Reference reference(uint32_t conv, const std::vector<int32_t> &prompt, int n_gen) const;
	// after the run: the problems found. Every client has its conversation's tokens, the reference's;
	// nothing was logged WRONG; every seat has a ready node; every ready node has every
	// conversation's state at its end in its last round, bit for bit the reference's
	std::vector<std::string> verify(bool caught_up = true) const;
	std::vector<int> ended_broken() const;	// seats left without a usable state of a conversation at the end
	// A client is about to start a conversation over because of those seats. Each seat is judged:
	// "no holder" (no node on it has a state of this round), "holders on the other side" (none the
	// client can reach), "holders cannot go on" (in this run again from its start, with the faults
	// frozen at this moment and nobody starting over, none of them got further in span_s), "just
	// reconnected" (they could, but a fault ended within the time the client's picture takes to
	// follow), or "should not" (none of these: the start-over was not needed).
	bool on_startover(int client, const std::vector<int> &seats);
	// a node is about to get an assignment: does it take away its seat's last usable state
	void before_assign(int node, const Msg &m, std::vector<std::pair<uint32_t, int>> &last_of) const;
	void after_assign(int node, int was_on, int by, const std::vector<std::pair<uint32_t, int>> &last_of);
	// of a run that did not finish: where each conversation waits
	std::vector<std::string> waiting(size_t most = 16) const;

	// judge.cpp (M47): the drill's own judge of whether a seat's chain is broken, sharing no code with
	// the core. By seat, the farthest step a node on it gets to (-2: none) in the frozen world, with
	// the steps of nodes on it to begin with
	struct Reach {
		std::vector<int32_t> from, to;
	};
	Reach fixed_point(uint32_t conv, uint64_t round) const;
	bool judge = false;			// judge every start-over with it too, and every second
	std::vector<std::string> disagree;	// where the judge and the counterfactual differ
	// every second (M47): a chain broken and no start-over for long; a chain whole and no progress
	// for long, with no fault in that time
	void judge_tick();
	struct Watch {
		uint64_t round = 0, broken_since = 0, moved_at = 0, filling = 0, whole_since = 0;
		int64_t progress = -1;
		bool told = false;
	};
	std::map<uint32_t, Watch> watch;
	std::vector<std::string> stalls;
	bool never_startover = false;		// broken clients, to check the judge: they never start over
};
