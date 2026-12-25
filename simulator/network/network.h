// The wide-area network the devices are spread over (docs/simulation/README.md): each device reaches every other through its
// access link. A datagram leaves the sender's link up at its rate behind what went before, crosses in the one-way delay
// and a jitter, and comes in through the receiver's link down behind what came before; it is lost when one of its
// packets is. A node sends a requester datagrams once it has its address: the requester sent it one. Faults: cuts
// between sets of endpoints. The hosts on it (EndpointProcesses) say whether a process is there to take what comes.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "device/network.h"
#include "protocol/base/layout.h"
#include "simulator/base/event_queue.h"
#include "simulator/base/rng.h"

namespace simulator {

// The network: the nodes' (device::NetworkSpec) but no loss unless given; and what only a simulation sets. A datagram
// larger than a packet goes in fragments of mtu - 20 bytes, lost when one is. Loss: `loss` of the packets a link up
// sends, each alone (burst_ms 0), or `loss` of the time, in stretches of burst_ms on average (Gilbert's model): what loses
// packets one after another is on the way (a queue full, a signal faded) and passes in its own time, however little
// the node sends meanwhile.
struct NetConfig : device::NetworkSpec {
	NetConfig() { loss = 0; }
	double burst_ms = 0;
	int mtu = 1500;
	double dup = 0;			// datagrams delivered twice, at random
	double late = 0;		// datagrams up to late_s later, at random
	double late_s = 5;
};

// what the network asks of the hosts
struct EndpointProcesses {
	virtual bool alive(int x) const = 0;		// its process is
	virtual bool running(int x) const = 0;		// ... and runs
	virtual bool started(int x) const = 0;		// a process to take a datagram
	virtual bool knows(int node, int x) const = 0;	// a node's process has endpoint x's address
	virtual void learn(int node, int requester) = 0;
	virtual void take(int to, int from, std::vector<char> &&d) = 0;	// the one way into a process
	virtual void log(const std::string &line) = 0;

protected:
	~EndpointProcesses() = default;
};

class Network {
public:
	Network(const protocol::Layout &layout, const NetConfig &cfg, EventQueue &events, EndpointProcesses &hosts, uint64_t seed);
	const NetConfig cfg;

	// endpoints: the nodes 0 .. N - 1, the requesters N + i
	void add_requester();
	bool is_node(int e) const { return layout.is_node(e); }
	bool is_endpoint(int e) const { return e >= 0 && e < endpoints(); }
	int endpoints() const { return layout.N + requesters; }

	void send(int from, int to, std::vector<char> &&d);	// one datagram
	void handle(const Event &e);	// its events

	// faults, and after any change in who reaches whom paths_changed (true: a heal, two that could not talk can)
	int add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway = false, bool for_good = false);	// b empty: a from the rest
	void remove_cut(int id);
	bool paths_changed(bool heal = true);
	void init_talk();			// who talks to whom once every node has started

	bool reachable(int a, int b) const;	// a's packets reach b: both on, a path from a to b
	// no path from e to any other, nor from any to it (for_good: nor will there be, once the cuts that heal have)
	bool cut_off(int e, bool for_good = false) const;
	bool reach(int a, int b) const;		// a question from a and its answer get between them
	uint64_t latency(size_t bytes) const;	// with nothing else on the links, no jitter

	uint64_t dropped = 0, to_unknown = 0;
	std::vector<uint64_t> up_busy;		// by endpoint: how long its link up carried what it sent, ns
	std::function<void(int, int, const std::vector<char> &)> on_send;	// asked for: each datagram (from, to) as it is sent

private:
	const protocol::Layout &layout;
	EventQueue &events;
	EndpointProcesses &hosts;
	const uint64_t seed;
	int requesters = 0;

	// a stream of draws for each sending endpoint and use: one more of one does not move the others
	std::vector<Rng> rng_net, rng_loss;
	struct LinkState {
		uint64_t until = 0;	// it lasts to then (0: none drawn yet)
		bool bad = false;
	};
	std::vector<LinkState> link_state;	// by endpoint: its link up's (NetConfig::burst_ms)
	Rng &stream(std::vector<Rng> &v, uint64_t salt, int e);
	bool lost(int from, uint64_t at);	// (asked of one sender's times as they go on)

	struct Cut {
		std::vector<char> a, b;	// by endpoint
		bool oneway = false, rest = false;	// rest: a from everything else
		bool for_good = false;
	};
	std::map<int, Cut> cuts;
	int cut_no = 0;
	bool path(int a, int b, bool for_good = false) const;	// (for_good: by the cuts for good alone)
	bool datagram(int a, int b) const;	// both on, a path, and a node knows a requester it sends to

	std::vector<uint64_t> up_free, down_free;	// by endpoint
	std::unordered_map<uint64_t, uint64_t> path_last;	// (from, to): when its last datagram reached the link down
	uint64_t wire(size_t bytes) const;		// a datagram's bytes on a link: with the IP and UDP headers
	uint64_t up_ns(size_t bytes) const;
	uint64_t down(int b, size_t bytes, uint64_t t);	// the link down taken from t: when it is through
	uint64_t jitter(Rng &r) const;

	struct Flight {			// a datagram on its way
		int from = 0, to = 0;
		std::vector<char> d;
		uint64_t late = 0, again = 0;	// again: a copy that much after (0: none)
	};
	std::vector<Flight> flights;
	std::vector<uint32_t> free_flights;
	void flight_down(uint32_t f);
	void flight_in(uint32_t f);
	void datagram_in(int from, int to, std::vector<char> &&d);

	std::vector<char> talk;		// endpoints x endpoints
};

}	// namespace simulator
