// The wide-area network between the endpoints. Every endpoint has an access link and can reach every other endpoint. A
// datagram waits for the sender's uplink, crosses in the one-way delay plus a jitter, and then waits for the receiver's
// downlink. It is lost if one of its packets is lost. Once it has left the uplink, it arrives whatever becomes of its
// sender.
// A node can send to a requester only once it knows the requester's address, which it learns from a datagram of the
// requester's.
// Faults are cuts between sets of endpoints. The hosts (EndpointHost) tell whether a process is there to take a
// datagram.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "device/network.h"
#include "protocol/base/layout.h"
#include "simulator/base/event_queue.h"
#include "simulator/base/rng.h"

namespace simulator {

// The nodes' network (device::NetworkSpec), without loss unless some is given, and what only a simulation sets.
// A datagram larger than a packet goes in fragments of mtu - 20 bytes and is lost if one of them is. With burst_ms 0
// each packet on an uplink is lost with probability `loss`, independently. Otherwise the uplink loses everything for
// `loss` of the time, in bursts of burst_ms on average (Gilbert's model). Bursts follow the time, not the traffic: they
// pass even if the node sends nothing.
struct NetworkConfig : device::NetworkSpec {
	NetworkConfig() { loss = 0; }
	double burst_ms = 0;
	int mtu = 1500;
	double duplicate_probability = 0;  // probability that a datagram is delivered twice
	double late_probability = 0;       // probability that a datagram is up to max_late_s late
	double max_late_s = 5;
};

// The options of a cut.
struct CutOptions {
	bool is_oneway = false;     // only what the first set sends the second is lost
	bool is_permanent = false;  // it is never healed
};

// What the network asks about the endpoints.
struct EndpointHost {
	virtual bool has_process(int endpoint) const = 0;              // it has a process, running or stopped
	virtual bool is_running(int endpoint) const = 0;               // ... and the process runs
	virtual bool can_take_datagrams(int endpoint) const = 0;       // its process can take a datagram
	virtual bool knows_address(int node, int endpoint) const = 0;  // the node knows the requester's address
	virtual void record_address(int node, int requester) = 0;
	virtual void deliver(int to, int from, std::vector<char> &&bytes) = 0;        // the only way into a process
	virtual void record_failed_check(int endpoint, const std::string &what) = 0;  // the endpoint broke a rule

protected:
	~EndpointHost() = default;
};

class Network {
public:
	Network(const protocol::Layout &layout, const NetworkConfig &network_config, EventQueue &events,
		EndpointHost &hosts, uint64_t seed);
	const NetworkConfig config;

	// Endpoints: the nodes are 0 .. N - 1, requester i is N + i.
	void add_requester();
	bool is_node(int endpoint) const { return layout_.is_node(endpoint); }
	bool is_endpoint(int endpoint) const { return endpoint >= 0 && endpoint < endpoint_count(); }
	int endpoint_count() const { return layout_.N + requester_count_; }

	void send(int from, int to, std::vector<char> &&datagram);
	void on_event(const Event &event);  // handles the network's events
	// The endpoint's power went off: what still waited for its uplink is lost.
	void lose_unsent(int endpoint);

	// ---- faults
	// Returns the id of the cut. An empty second_side stands for all endpoints but the first side's.
	int add_cut(const std::set<int> &first_side, const std::set<int> &second_side, const CutOptions &options = {});
	void remove_cut(int id);

	bool can_reach(int from, int to) const;  // both have a process, and no cut is in the way
	// No other endpoint can be reached from it, nor can reach it.
	bool is_cut_off(int endpoint) const { return !has_path(endpoint, Counted::every_cut); }
	// The same once every cut that is not permanent has healed.
	bool is_cut_off_for_good(int endpoint) const { return !has_path(endpoint, Counted::for_good); }
	// By endpoint, a number for its side of the cuts. Endpoints with the same number reach, and are reached by, the
	// same others.
	std::vector<int> side_number_by_endpoint() const;
	uint64_t unloaded_latency_ns(size_t bytes) const;  // with idle links and no jitter

	uint64_t lost_count = 0, unknown_address_count = 0;
	uint64_t duplicated_count = 0;         // datagrams sent a second time (duplicate_probability)
	std::vector<uint64_t> uplink_busy_ns;  // by endpoint: how long its uplink was busy
	// If set, called with each datagram sent: from, to, bytes.
	std::function<void(int, int, const std::vector<char> &)> on_send;

private:
	const protocol::Layout &layout_;
	EventQueue &events_;
	EndpointHost &hosts_;
	const uint64_t seed_;
	int requester_count_ = 0;

	// One stream per sending endpoint and use, so that one more draw of one does not change the others.
	std::vector<Rng> rng_network_, rng_loss_;
	struct LinkState {
		uint64_t until = 0;  // the state lasts until then (0: none drawn yet)
		bool is_bad = false;
	};
	std::vector<LinkState> link_state_;  // by endpoint: the state of its uplink (NetworkConfig::burst_ms)
	Rng &stream(std::vector<Rng> &streams, uint64_t use, int endpoint);
	// Whether a packet that leaves the uplink at `at` is lost. For one sender, `at` must not go back between calls.
	bool draw_packet_loss(int from, uint64_t at);
	// Whether a datagram is lost: one of its packets is.
	bool draw_loss(int from, size_t bytes, uint64_t at);

	struct Cut {
		std::vector<char> first_side, second_side;  // by endpoint: it is on that side
		bool is_oneway = false,
		     is_from_the_rest = false;  // is_from_the_rest: first_side is cut from all others
		bool is_permanent = false;
		bool blocks(int from, int to) const;
	};
	std::map<int, Cut> cuts_;
	int cut_number_ = 0;
	enum class Counted { every_cut, for_good };  // which cuts count
	bool is_path_open(int from, int to, Counted counted) const;
	bool has_path(int endpoint, Counted counted) const;  // from it to another endpoint, or back

	std::vector<uint64_t> uplink_free_at_, downlink_free_at_;  // by endpoint: when the link is free
	// By path (from, to): when its last datagram reaches the downlink.
	std::unordered_map<uint64_t, uint64_t> last_downlink_at_by_path_;
	static uint64_t datagram_wire_bytes(size_t bytes);   // its bytes on a link: with the IP and UDP headers
	static uint64_t link_ns(size_t bytes, double mbit);  // how long a link of that rate is busy with it
	// Puts a datagram on the link behind what the link already carries. Returns when it is through.
	uint64_t occupy_uplink(int from, size_t bytes);
	uint64_t occupy_downlink(int to, size_t bytes);
	uint64_t draw_jitter(Rng &random) const;

	struct Flight {  // a datagram on its way
		int sender = 0, receiver = 0;
		uint64_t leaves_uplink_at = 0;  // when it is through the sender's uplink
		std::vector<char> datagram = {};
		uint64_t late_ns = 0;                        // how late it is
		std::optional<uint64_t> copy_delay_ns = {};  // how long after it a copy comes (nullopt: none does)
		bool is_unsent = false;                      // lost with its sender's power before it was through
	};
	std::vector<Flight> flights_;
	std::vector<uint32_t> free_flights_;
	void put_in_flight(Flight &&flight, uint64_t downlink_at);  // downlink_at: when it reaches the downlink
	Flight take_out(uint32_t id);                               // of flights_
	void reach_downlink(uint32_t id);
	void leave_downlink(uint32_t id);
	void arrive(Flight &&flight);  // takes it to the receiver, unless the path has broken or nobody is there
};

}  // namespace simulator
