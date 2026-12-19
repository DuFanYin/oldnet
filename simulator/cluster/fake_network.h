// The simulation's fake network (docs/simulation.md): a wide-area network the devices are spread over, each device's
// coordinator endpoint beside its node, each requester a device of its own. Every device reaches every other directly
// through its access link: a message leaves its sender's link up at its rate, queued behind those before it, crosses the
// network in the one-way delay and a jitter, and comes in through its receiver's link down at its rate, queued behind
// those that came before it. Reliable messages go as the runtime's do (runtime/endpoint.h): a connection to each
// endpoint, in order, what it holds lost when it fails or is reset; datagrams are dropped while there is no path, and
// lost as the sender's link up loses packets, at random or in runs. Its faults: cuts between sets of devices and
// requesters. The hosts on it (EndpointProcesses) say whether a process has started.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/settings.h"
#include "simulator/cluster/rng.h"
#include "simulator/cluster/scheduler.h"

namespace simulator {

// A connection's message under loss, as TCP repairs it: how much later than without loss it comes whole.
// lost[s]: how many times its segment s was lost (0: it came the first time), the segments one seg ns apart.
// A lost segment is resent when the third later segment of the message to come has come (fast retransmit:
// it comes a round trip after that one), or, with fewer than three after it, at the retransmission timeout
// rto; each resend lost again waits the timeout, doubled each time. The message comes when its last segment
// does. Not counted: a later message's segments, which would make the duplicate acks a lost tail waits for
// (pessimistic), Linux's tail loss probe and RACK (which find a lost tail sooner when more than one segment
// is out), the window halved after a loss, the resent segments' own time on the links.
uint64_t tcp_late(const std::vector<int> &lost, uint64_t seg, uint64_t rtt, uint64_t rto);

// The network: by default the one the nodes are made for (a node's link 20 Mbit up and 100 down, 20 ms one way between
// any two), without loss (a run gives it, as a fault)
struct NetConfig {
	double delay_ms = 20;		// one way, between any two devices
	double jitter_ms = 2;		// a message takes this much longer on average: from 0 to twice it, at random
	double up_mbit = 20;		// a device's link up
	double down_mbit = 100;		// ... and down
	// The IP packets a device's link up loses, of every packet it sends: `loss` of them, each on its own (burst 1 or
	// less), or in runs of `burst` on average (Gilbert's model: a bad state loses every packet, a good one none). A
	// datagram larger than a packet goes in fragments of mtu - 20 bytes, and is lost when one of them is; a connection's
	// message goes in segments of mtu - 52 bytes, each resent as TCP does (tcp_late), the message late, a resend lost
	// at `loss` on its own
	double loss = 0;
	double burst = 1;
	int mtu = 1500;
	double tcp_timeout_s = protocol::tcp_user_timeout_s;	// a connection whose path is broken this long is reset
	double connect_s = protocol::connect_timeout_s;		// a connect gives up after this long; sends this long after are lost
	double dup = 0;			// datagrams delivered twice, at random
	double late = 0;		// datagrams that come up to late_s later, at random
	double late_s = 5;
	bool no_pulls = false;		// a broken network, to check the checks: no pull from a node reaches a node
};

// What the network asks of the hosts on it: whether an endpoint's process has started (a coordinator endpoint's: its device's),
// runs, which of its lives it is in, whether a node's process has an endpoint's address (a requester's it learns from a
// datagram of the requester's); the one way into a process; the run's log
struct EndpointProcesses {
	virtual bool alive(int x) const = 0;		// its process is (a requester's: always)
	virtual bool running(int x) const = 0;		// ... and runs
	virtual uint64_t life_of(int x) const = 0;	// bumped when a node's process goes and when it starts
	virtual bool started(int x) const = 0;		// a process to take a connection: a node started, a requester begun
	virtual bool knows(int node, int x) const = 0;
	virtual void learn(int node, int requester) = 0;
	virtual void take(int to, protocol::Msg &&m) = 0;		// a message the receiver's process takes in (or its kernel holds)
	virtual void log(const std::string &line) = 0;

protected:
	~EndpointProcesses() = default;
};

struct FakeNetwork {
	FakeNetwork(const protocol::Layout &layout, const protocol::Settings &set, const NetConfig &cfg, Scheduler &scheduler, EndpointProcesses &hosts, uint64_t seed);
	const NetConfig cfg;

	// the endpoints (Layout::is_node): the nodes, the coordinators their devices hold, then the requesters (requester i is
	// endpoint 2N + i); the device of each but a requester (its own), whose link it has
	void add_requester() { requesters++; }
	bool is_node(int e) const { return layout.is_node(e); }
	bool is_endpoint(int e) const { return e >= 0 && e < 2 * layout.N + requesters; }
	int endpoints() const { return 2 * layout.N + requesters; }
	int device(int e) const { return layout.is_requester(e) ? e : layout.device_of(e); }

	// what is sent
	void send(int from, int to, protocol::Msg &&m, bool reliable);
	// Datagrams one after another from one endpoint to another (a value's pieces): each lost on its own, as one
	// sent alone is; the others go in bundles of at most bundle_bytes bytes of data, a bundle through the network as one
	// datagram of their bytes and headers (store-and-forward), its pieces handed in order when it comes: fewer events
	// than a piece each.
	static constexpr size_t bundle_bytes = 60000;
	void send_datagrams(int from, int to, std::vector<protocol::Msg> &&ms);
	// a shard fetched: its bytes from one node to another, sharing the links it crosses with the other fetches;
	// done(false) when its path stays broken for the connection timeout, or when wanted() says it is not (looked
	// at whenever the fetches change, and at wanted_changed())
	void bulk(int from, int to, double bytes, std::function<void(bool)> done, std::function<bool()> wanted = {});
	void wanted_changed();

	// its faults (the hosts' power apart), each logged; after any change in who reaches whom, paths_changed
	int add_cut(std::set<int> a, std::set<int> b, bool oneway = false);	// b empty: a from everything else
	void remove_cut(int id);
	void process_ended(int n);		// a node's process went: its connections go with it, and what they held
	// connections being made are made; broken ones wait (or are reset, their peer restarted); healed ones send
	// again; the fetches follow the paths; who talks to whom. True: a heal (two endpoints that could not talk can),
	// and heal asked
	bool paths_changed(bool heal = true);
	void init_talk();		// who talks to whom once every node has started: from here a change is a fault or a heal
	void sweep();			// every second: connections broken too long reset

	// what reaches what
	bool reachable(int a, int b) const;	// a's packets reach b: both on, and a path from a to b
	bool cut_off(int e) const;		// no path from endpoint e to any other, nor from any to it
	bool conn(int a, int b) const { return reachable(a, b) && reachable(b, a); }	// a connection works both ways
	// a question from a and its answer get between them, as the network and the relay settings allow
	// (whether a and b run aside). reach_sets: the same for every two nodes at once, as bit sets (out[a] has
	// b's bit when a reaches b)
	bool reach(int a, int b) const;
	std::vector<std::vector<uint64_t>> reach_sets() const;
	// a message's trip from a to b with nothing else on the links and no jitter (what a round trip and a handshake are
	// reckoned from)
	uint64_t latency(int a, int b, size_t bytes) const;
	// who talks to whom (both running, a connection between them), and when that last changed (0: never)
	bool talks(int a, int b) const;
	uint64_t changed(int a, int b) const;
	std::vector<uint64_t> heals;	// when two endpoints that could not talk came to (a fault ended)

	// messages lost, on the way or for no process to take them; messages a node could not send a requester (it does
	// not know its address); fetches stopped (their load replaced, their source a new process)
	uint64_t dropped = 0, to_unknown = 0, fetches_cut = 0;

private:
	const protocol::Layout &layout;
	const protocol::Settings &set;	// the protocol's relays (relaying)
	Scheduler &scheduler;
	EndpointProcesses &hosts;
	const uint64_t seed;
	int requesters = 0;
	// a stream of draws for each sending endpoint, from the seed: one more draw of one endpoint's does not move the
	// others'. Its link up's packets lost draw from a stream of their own (lost), a connection's resends too
	// (tcp_repair), and only with loss: a run without loss draws as one with no loss at all.
	std::vector<Rng> rng_net, rng_loss, rng_tcp;
	std::vector<char> bad;		// by sending endpoint: its link up in the bad state (Gilbert's model)
	Rng &net_rng(int endpoint);
	Rng &loss_rng(int endpoint);
	Rng &tcp_rng(int endpoint);
	bool lost(int from);		// an IP packet endpoint `from` sends, lost (NetConfig::loss, burst)

	struct NetCut {
		std::set<int> a, b;
		bool oneway = false;	// only from a to b (b non-empty)
	};
	// a sender's connection to an endpoint (the runtime's Endpoint::Conn), for the sender's life
	struct FakeConn {
		protocol::ConnState state = protocol::ConnState::connecting;
		uint64_t since = 0;		// CONNECTING: begun; DEAD: failed
		uint64_t peer = 0;		// UP: the life of the process it is connected to
		uint64_t broken = 0;		// UP: since when its path does not work (0: it works)
		uint64_t generation = 0;	// its deliveries: those of one replaced do nothing
		uint64_t last = 0;		// the latest arrival it has given
		// when the last of its messages in flight reaches the receiver's link down (a connection's segments stay
		// in order on the way, as one flow's packets do: a message does not pass the larger one before it, which
		// store-and-forward of whole messages would let it)
		uint64_t at_down = 0;
		uint64_t seq = 0;		// its messages numbered (which one reached the link down)
		static constexpr uint64_t in_transit = UINT64_MAX;
		struct MsgInTransit {
			protocol::Msg m;
			uint64_t t = 0;		// when it arrives (0: not in transit: the path is broken; in_transit: in
						// transit, not yet at the receiver's link down)
			uint64_t repair = 0;	// so is TCP's repair of its lost segments (tcp_repair)
			uint64_t seq = 0;
		};
		std::deque<MsgInTransit> q;		// given, not delivered yet, in order
		bool pumping = false;
	};
	struct FakeShardFetch {		// a shard fetch, sharing the links it crosses with the others
		int from, to;
		double bits;		// left
		double rate = 0;	// bits per second now (0: its path is broken)
		uint64_t broken_since = 0;
		std::function<void(bool)> done;
		std::function<bool()> wanted;	// false: cut short, done(false) (the load it is for replaced)
	};
	std::map<std::pair<int, int>, FakeConn> conns;	// by (sender, receiver)
	std::map<uint64_t, FakeShardFetch> transfers;
	uint64_t transfer_no = 0, flowed_at = 0, flow_gen = 0;
	std::map<int, NetCut> cuts;
	int cut_no = 0;
	std::map<int, uint64_t> up_free, down_free;	// by device: when its link up, and down, is free
	// by (sender, receiver): when its last datagram reached the receiver's link down: one path's datagrams keep the order
	// they were sent in, jitter or not (but those late or doubled on purpose)
	std::map<std::pair<int, int>, uint64_t> path_last;
	// who talks to whom, D x D over the devices (host_index: the nodes, then the requesters; a coordinator endpoint talks as
	// its device does)
	std::vector<char> reaches;
	std::vector<uint64_t> reaches_changed;
	int n_hosts() const { return layout.N + requesters; }
	int host_index(int e) const { return layout.is_requester(e) ? layout.N + (e - 2 * layout.N) : layout.device_of(e); }
	int host_endpoint(int i) const { return i < layout.N ? i : 2 * layout.N + (i - layout.N); }

	bool path(int a, int b) const;		// the network from a to b works (power aside)
	// a's datagrams get to b: both on, a path from a to b, and from a node to a requester once the node has
	// (or is sure to have) the requester's address
	bool datagram(int a, int b) const;
	bool relaying() const { return set.relay && set.relays > 0; }
	// c, a running node x hears, passes on x's datagrams to y
	bool via(int x, int c, int y) const;
	// a connection's message of `bytes` sent (again) now from a to b: how much later it comes for its
	// segments lost (NetConfig::loss), drawn (tcp_late; the timeout the kernel's least, 200 ms, or 3
	// round trips if longer, srtt + 4 rttvar with rttvar srtt / 2)
	uint64_t tcp_repair(int a, int b, size_t bytes);
	// when a message sent at t0 reaches the receiver's link down, out of the sender's link up (taken now, in the
	// order of sending) and across the network in its delay (and a jitter, which the caller adds: jitter); then, at
	// that time, at_down hands it on, and down takes the receiver's link down for it from then: when it arrives
	uint64_t across(int a, size_t bytes, uint64_t t0);
	uint64_t jitter(Rng &r) const;	// a message's on the network: 0 to twice jitter_ms, uniform
	void at_down(uint64_t t, std::function<void(uint64_t)> fn);
	uint64_t down(int b, size_t bytes, uint64_t t);
	void reliable_at_down(std::pair<int, int> k, uint64_t generation, uint64_t seq, uint64_t t);
	void datagrams_go(int from, int to, std::vector<protocol::Msg> &&ms);	// ... a bundle, or one alone
	bool may_send(int from, int to, const protocol::Msg &m);		// the checks of anything sent
	void hand(int to, protocol::Msg &&m);			// a message that came, to the receiver's process if it has started
	void datagram_in(int from, int to, protocol::Msg &&m);	// ... that came as a datagram
	void connect(std::pair<int, int> k);		// a connection being made: made now, or given up
	void retime(FakeConn &c, int from, int to, bool handshake);	// its messages sent again (a path healed, a connect made)
	void pump(std::pair<int, int> k, uint64_t generation);	// a connection's next message arrives
	void reset(FakeConn &c);				// a connection reset: what it held is lost
	void reflow();
};

}	// namespace simulator
