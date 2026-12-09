// The drill's world (the design notes, section 3.4): every node's protocol core, a client,
// made-up compute, a made-up network, virtual time, faults. One thread, one queue of events ordered
// by (time, number), every random draw from the seed: the same seed gives the same run, event for
// event.
//
// The network: nodes on access switches (one switch: a star; more: a tree through a core switch);
// the client hangs off switch 0 and no fault touches it. A message takes the links' delays and its
// bytes' serialisation on every link it crosses (2 on one switch, 4 across the core); no queueing
// between messages. Reliable messages (TCP) are kept in order per pair and held while the pair
// cannot reach each other (TCP retransmits after a heal); datagrams (UDP) are dropped then, and lost
// at random at `loss`. A partition puts nodes on sides that do not reach each other; a severing
// keeps two sets of nodes from each other while both reach the rest (reaching is not transitive
// then). Power off has two kinds: the node's packets vanish (blackhole), or its peers'
// connections are reset at once (rst). A stopped node's kernel still takes its messages, and its
// compute waits too, until it runs again.
//
// The made-up model (fake.cpp): a sequence's state is a hash; a step's partial sums, its hidden state,
// its token are hashes of what went in, so that any node computing a seat's step gives the same bits,
// and the tokens do not depend on timing: a run with another seed must give the same tokens.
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

#include "swarm/core/client.h"
#include "swarm/core/core.h"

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

uint64_t mix64(uint64_t a, uint64_t b);

struct NetConfig {
	double delay_ms = 0.2;		// one-way, per link
	double rate_mbit = 100;		// a node's link to its access switch, each way
	double core_mbit = 1000;	// an access switch's link to the core switch, each way
	double loss = 0;		// datagrams lost at random
	double tcp_timeout_s = 20;	// a connection that cannot deliver this long is reset, what it held
					// lost (the runtime sets TCP_USER_TIMEOUT to this)
};

struct FakeConfig {
	int syncs = 2;			// syncs a step (the real model: 2 a layer)
	double step_ms = 180;		// a decode step on a seat: Duo 256M, 224 nodes: (1.21 s reading + 1.29 s CPU) / 14 groups
	double replay_ms = 10;		// a copy's replay of one
	size_t hidden_bytes = 32768;	// a pass's hidden state per token (n_embd x hc x 4)
	size_t part_bytes = 8192;	// a partial sum per token (n_embd x 4)
	int vocab = 248320;
	double snapshot_ms = 50;	// a sequence's whole state saved
	// reading and copying a share: the layout's (Layout::load_ms, netcopy_ms)
};

enum class Power { up, stopped, off };

struct World;

// one node's compute side: its jobs one at a time, in order
struct Fake {
	struct Task {
		enum Kind { compute, replay, finish, forget, snapshot, restore, load } kind;
		Job job;			// compute; replay: seq, pos, T and the packed bytes in hidden
		uint64_t round = 0;		// finish
		int seat = -1, from = -1;	// load
		uint32_t epoch = 0;		// load
	};
	struct St {
		int32_t n_past = 0;
		uint64_t hash = 0;
	};
	std::deque<Task> q;
	std::map<uint32_t, St> states;
	uint32_t epoch = 0;
	bool running = false;		// a compute or load task
	Job job;
	int seg = 0;
	uint64_t digest = 0;
	bool waiting = false, aborted = false;
	uint64_t gen = 0;		// bumped when the task ends: stale timers do nothing
};

struct World {
	struct NodeIo : Io {
		World &w;
		int id;
		NodeIo(World &w_, int i) : w(w_), id(i) {}
		void send(int to, Msg &&m) override { w.send(id, to, std::move(m), true); }
		void datagram(int to, Msg &&m) override { w.send(id, to, std::move(m), false); }
		void multicast(Msg &&m) override;
		bool to_client(const std::string &ip, int port, Msg &&m) override;
		void log(const std::string &line) override { w.log(line); }
		void compute(Job &&j) override;
		void sum_in(uint32_t seq, uint64_t round, int32_t pos, uint32_t sync,
			    std::vector<std::vector<char>> &&parts) override;
		void abort(uint32_t seq) override;
		void replay(uint32_t seq, int32_t pos, int T, std::vector<char> &&packed) override;
		void finish(uint32_t seq, uint64_t round, int32_t end_pos) override;
		void forget(uint32_t seq) override;
		void load(int seat, int from, uint32_t epoch) override;
		void unstore(int seat) override { w.stored[id].erase(seat); }
		void snapshot(uint32_t seq) override;
		void restore(uint32_t seq, int32_t n_past, std::vector<char> &&blob) override;
	};
	struct ClientIo : Net {
		World &w;
		explicit ClientIo(World &w_) : w(w_) {}
		void send(int to, Msg &&m) override { w.send(w.lay.N, to, std::move(m), true); }
		void datagram(int to, Msg &&m) override { w.send(w.lay.N, to, std::move(m), false); }
		void multicast(Msg &&) override {}
		bool to_client(const std::string &, int, Msg &&) override { return false; }
		void log(const std::string &line) override { w.log(line); }
	};
	struct Node {
		std::unique_ptr<NodeIo> io;
		std::unique_ptr<Core> core;
		Fake fake;
		Power power = Power::up;
		bool begun = false;		// its core started (messages before: held, as a TCP
						// connection waits for the listener)
		bool cut = false;
		std::deque<Msg> held;		// came while stopped, or before it began
		std::vector<std::function<void()>> on_resume;	// compute that waited while stopped
	};
	struct Event {
		uint64_t t, no;
		std::function<void()> fn;
		bool operator>(const Event &o) const { return t != o.t ? t > o.t : no > o.no; }
	};
	struct Ending {			// a sequence's end on a member: where its state ended, its hash
		int node, seat;
		int32_t at, want;
		uint64_t hash;
	};

	Layout lay;
	NetConfig net;
	FakeConfig fc;
	Rng rng;
	std::vector<Node> nodes;
	std::vector<std::set<int>> stored;	// by node: the shares its storage really holds
	std::unique_ptr<ClientIo> client_io;
	std::unique_ptr<ClientCore> client;	// endpoint lay.N
	uint64_t now = 0, no = 0;
	std::priority_queue<Event, std::vector<Event>, std::greater<Event>> queue;
	std::map<std::pair<int, int>, std::deque<Msg>> pending;	// reliable, waiting for a path
	std::map<std::pair<int, int>, uint64_t> held_since;	// ... since when (reset after tcp_timeout_s)
	struct Transfer {		// a bulk copy (a share), sharing the links it crosses with the others
		int from, to;
		double bits;		// left
		double rate = 0;	// bits per second now (0: its path is broken)
		uint64_t broken_since = 0;
		std::function<void(bool)> done;
	};
	std::map<uint64_t, Transfer> transfers;
	uint64_t transfer_no = 0, flowed_at = 0, flow_gen = 0;
	std::map<std::pair<int, int>, uint64_t> last_at;	// reliable: the last delivery time per pair
	std::set<int> leaves_down;
	bool core_down = false;
	std::vector<int> part;					// by node: its side of a partition
	std::vector<int> sever;					// by node: 1, 2: the two sets severed; 0 neither
	bool verbose = false;
	uint64_t hash = 1469598103934665603ULL;			// of every event handled (FNV-1a)
	uint64_t delivered = 0, dropped = 0;
	std::map<std::pair<uint32_t, uint64_t>, std::vector<Ending>> endings;	// (seq, round)
	std::vector<std::string> wrong;				// lines a core logged as WRONG
	std::map<std::string, int> counts;			// recoveries, by what the cores logged
	uint64_t last_fault = 0;
	std::set<int> emptied;					// seats left with no node up doing them by a fault

	World(const Layout &l, const NetConfig &n, const FakeConfig &f, uint64_t seed);
	void add_client(std::vector<std::vector<int32_t>> prompts, int n_gen, int conc, double stall_ms);
	void at(uint64_t t, std::function<void()> fn);
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);

	// the network (endpoint lay.N is the client)
	bool reachable(int a, int b) const;	// both on, and a path between them
	bool path(int a, int b) const;		// the network between them works (power aside)
	int leaf_of(int a) const { return a < lay.N ? lay.leaf[a] : 0; }
	uint64_t latency(int a, int b, size_t bytes) const;
	void send(int from, int to, Msg &&m, bool reliable);
	void deliver(int to, Msg &&m, bool reliable);
	void flush();				// reliable messages whose pair can reach each other again
	void hold(int from, int to, Msg &&m, bool front);	// reliable, no path now
	void sweep();				// every second: connections held too long reset
	// a bulk copy of `bytes` from one node to another: each link it crosses (the sender's, the
	// switches' to the core when it crosses it, the receiver's) shared alike by the copies on it;
	// done(false) if its path stays broken for tcp_timeout_s
	void bulk(int from, int to, double bytes, std::function<void(bool)> done);
	void reflow();

	// the compute side (fake.cpp)
	void run_next(int n);
	void segment(int n, uint64_t g);
	void later_for(int n, uint64_t dt, std::function<void()> fn);	// waits while the node is stopped

	// faults
	void power_off(int n, bool rst);
	void stop(int n);
	void resume(int n);
	void set_cut(int n, bool cut);
	void set_leaf(int leaf, bool down);
	void set_core(bool down);
	void set_part(const std::vector<int> &sides);	// empty: healed
	void set_sever(const std::vector<int> &sets);	// by node: 1, 2 cannot reach each other; empty: healed

	void log(const std::string &line);
	void mix(uint64_t x);
	// after the faults: every seat has one primary that is up and knows it, its members up agree
	// with it, and the primaries of the seats that send to it know it (redundancy: and it has the
	// layout's copies again); the problems found
	std::vector<std::string> converged(bool redundancy = false) const;
	// of a run that did not finish: where each sequence waits (checks.cpp)
	std::vector<std::string> waiting(size_t most = 12) const;
};
