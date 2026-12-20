// The wide-area network the devices are spread over (docs/simulation/README.md): each device reaches every other through its
// access link. What is sent leaves the sender's link up at its rate behind what went before, crosses in the one-way
// delay and a jitter, and comes in through the receiver's link down behind what came before. A datagram goes as its
// packets: a value's pieces each at their own time. Connections go as the runtime's (runtime/endpoint.h): in order,
// what they hold lost when they fail or are reset, segments lost and resent as TCP does. Faults: cuts between sets of
// devices. The hosts on it (EndpointProcesses) say whether a process is there to take what comes.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/settings.h"
#include "simulator/cluster/config.h"
#include "simulator/cluster/event_queue.h"
#include "simulator/cluster/rng.h"

namespace simulator {

// A connection's message under loss: how much later than without it it comes whole. lost[s]: how many times segment s
// was lost; a lost one is resent when the third later segment has come (a round trip after it), or else at the
// retransmission timeout rto, doubled for each loss again.
uint64_t tcp_late(const std::vector<int> &lost, uint64_t seg, uint64_t rtt, uint64_t rto);

// what the network asks of the hosts
struct EndpointProcesses {
	virtual bool alive(int x) const = 0;		// its process is (a requester's: always)
	virtual bool running(int x) const = 0;		// ... and runs
	virtual uint64_t life_of(int x) const = 0;	// bumped when a node's process goes and when it starts
	virtual bool started(int x) const = 0;		// a process to take a connection
	virtual bool knows(int node, int x) const = 0;	// a node's process has endpoint x's address
	virtual void learn(int node, int requester) = 0;
	virtual void take(int to, protocol::Msg &&m) = 0;	// the one way into a process
	virtual void log(const std::string &line) = 0;

protected:
	~EndpointProcesses() = default;
};

class Network {
public:
	Network(const protocol::Layout &layout, const protocol::Settings &set, const NetConfig &cfg, EventQueue &events, EndpointProcesses &hosts, uint64_t seed);
	const NetConfig cfg;

	// endpoints: the nodes, the coordinators their devices hold, the requesters (2N + i)
	void add_requester();
	bool is_node(int e) const { return layout.is_node(e); }
	bool is_endpoint(int e) const { return e >= 0 && e < 2 * layout.N + requesters; }
	int endpoints() const { return 2 * layout.N + requesters; }

	void send(int from, int to, protocol::Msg &&m, bool reliable);
	void send_datagrams(int from, int to, std::vector<protocol::Msg> &&ms);	// a value's pieces, in order
	// a shard fetched: its bytes over the links it crosses, sharing them with the other fetches; done(false) when its
	// path stays broken for the connection timeout, or wanted() says it is not
	void bulk(int from, int to, double bytes, std::function<void(bool)> done, std::function<bool()> wanted = {});
	void wanted_changed();
	void handle(const Event &e);	// its events

	// faults, and after any change in who reaches whom paths_changed (true: a heal, two that could not talk can)
	int add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway = false);	// b empty: a from the rest
	void remove_cut(int id);
	void process_ended(int n);		// its connections go, and what they held
	bool paths_changed(bool heal = true);
	void init_talk();			// who talks to whom once every node has started
	void sweep();				// every second: connections broken too long reset

	bool reachable(int a, int b) const;	// a's packets reach b: both on, a path from a to b
	bool cut_off(int e) const;		// no path from e to any other, nor from any to it
	bool conn(int a, int b) const { return reachable(a, b) && reachable(b, a); }
	// a question from a and its answer get between them, as the network and the relays allow (both running aside)
	bool reach(int a, int b) const;
	const std::vector<std::vector<uint64_t>> &reach_sets() const;	// every two nodes', as bit sets
	uint64_t latency(int a, int b, size_t bytes) const;	// with nothing else on the links, no jitter
	bool talks(int a, int b) const;
	uint64_t changed(int a, int b) const;	// when talks(a, b) last changed (0: never)
	std::vector<uint64_t> heals;

	uint64_t dropped = 0, to_unknown = 0, fetches_cut = 0;
	std::map<uint16_t, uint64_t> to_down;	// of them, the messages whose endpoint was off when they came, by kind

private:
	const protocol::Layout &layout;
	const protocol::Settings &set;
	EventQueue &events;
	EndpointProcesses &hosts;
	const uint64_t seed;
	int requesters = 0;
	uint64_t version = 0;	// bumped at any change of who reaches whom

	// a host: a device (the nodes) or a requester
	int hosts_n() const { return layout.N + requesters; }
	int host(int e) const { return layout.is_requester(e) ? layout.N + (e - 2 * layout.N) : layout.device_of(e); }
	int host_endpoint(int i) const { return i < layout.N ? i : 2 * layout.N + (i - layout.N); }

	// a stream of draws for each sending endpoint and use: one more of one does not move the others
	std::vector<Rng> rng_net, rng_loss, rng_tcp;
	std::vector<char> bad;		// by endpoint: its link up in the bad state (Gilbert)
	Rng &stream(std::vector<Rng> &v, uint64_t salt, int e);
	bool lost(int from);

	struct Cut {
		std::vector<char> a, b;	// by host
		bool oneway = false, rest = false;	// rest: a from everything else
	};
	std::map<int, Cut> cuts;
	int cut_no = 0;
	bool path(int a, int b) const;
	bool datagram(int a, int b) const;	// both on, a path, and a node knows a requester it sends to
	bool relaying() const { return set.relay && set.relays > 0; }
	bool via(int x, int c, int y) const;
	mutable std::vector<std::vector<uint64_t>> reach_cache;
	mutable uint64_t reach_version = UINT64_MAX;

	std::vector<uint64_t> up_free, down_free;	// by host
	std::unordered_map<uint64_t, uint64_t> path_last;	// (from, to): when its last datagram reached the link down
	uint64_t up_ns(size_t bytes) const;
	uint64_t down(int b, size_t bytes, uint64_t t);	// the link down taken from t: when it is through
	uint64_t jitter(Rng &r) const;

	// datagrams on their way: a run's pieces, each to the link down at its time, then in
	struct Piece {
		protocol::Msg m;
		uint64_t at_down = 0, late = 0, again = 0;	// again: a copy that much after (0: none)
	};
	struct Run {
		int from = 0, to = 0;
		std::vector<Piece> pieces;
		size_t next = 0, pending = 0;
	};
	std::vector<Run> runs;
	std::vector<uint32_t> free_runs;
	void datagrams_go(int from, int to, std::vector<protocol::Msg> &&ms);
	void piece_down(uint32_t r);
	void piece_in(uint32_t r, uint32_t i);
	bool may_send(int from, int to, const protocol::Msg &m);
	void hand(int to, protocol::Msg &&m);
	void datagram_in(int from, int to, protocol::Msg &&m);

	// a connection, for its sender's life
	struct Conn {
		protocol::ConnState state = protocol::ConnState::connecting;
		uint64_t since = 0, peer = 0, broken = 0, generation = 0, last = 0, at_down = 0, seq = 0;
		static constexpr uint64_t in_transit = UINT64_MAX;
		struct Sent {
			protocol::Msg m;
			uint64_t t = 0;		// when it arrives (0: its path broken; in_transit: not at the link down yet)
			uint64_t repair = 0;	// so is TCP's repair of its lost segments
			uint64_t seq = 0;
		};
		std::deque<Sent> q;
		bool pumping = false;
	};
	std::vector<std::map<int, Conn>> conns;	// by sender, by receiver
	Conn *conn_of(int from, int to);
	uint64_t tcp_repair(int a, int b, size_t bytes);
	void connect(int from, int to);
	void retime(Conn &c, int from, int to, bool handshake);
	void conn_down(int from, int to, uint64_t generation, uint64_t seq);
	void pump(int from, int to, uint64_t generation);
	void reset(Conn &c);
	void put_on_way(Conn &c, int from, int to, Conn::Sent &o, uint64_t t0, uint64_t jitter);

	struct Fetch {
		int from, to;
		double bits, rate = 0;
		uint64_t broken_since = 0;
		std::function<void(bool)> done;
		std::function<bool()> wanted;
	};
	std::map<uint64_t, Fetch> fetches;
	uint64_t fetch_no = 0, flowed_at = 0, flow_gen = 0;
	void reflow();

	std::vector<char> talk;		// hosts x hosts
	std::vector<uint64_t> talk_changed;
};

}	// namespace simulator
