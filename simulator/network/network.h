// The wide-area network between the endpoints. A datagram waits for the sender's uplink, crosses in the one-way delay
// plus a jitter, and then waits for the receiver's downlink. Once it has left the uplink, it arrives whatever becomes
// of its sender. A node can send to a requester only once a datagram of the requester's has told it the address.
// Faults are cuts between sets of endpoints.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/indexed_vector.h"
#include "common/time.h"
#include "device/network.h"
#include "protocol/base/layout.h"
#include "simulator/base/event_queue.h"
#include "simulator/base/rng.h"

namespace simulator {

// The nodes' network: the link as the device has it (device::NetworkSpec, with its loss) unless another is given, and
// what only a simulation sets.
// A datagram fits in one packet (device::min_mtu). With burst_ms 0 each datagram on an uplink is lost with probability
// `loss`, independently. Otherwise the uplink loses everything for `loss` of the time, in bursts of burst_ms on average
// (Gilbert's model), which pass even if the node sends nothing.
struct NetworkConfig : device::NetworkSpec {
	double burst_ms = 0;
	double duplicate_probability = 0;  // that a datagram is delivered twice
	double late_probability = 0;       // that a datagram is up to max_late_s late
	double max_late_s = 5;
};

struct CutOptions {
	bool is_oneway = false;     // only what the first set sends the second is lost
	bool is_permanent = false;  // it is never healed
};

// What the network asks about the endpoints.
struct EndpointHost {
	virtual bool has_process(int endpoint) const = 0;  // running or stopped
	virtual bool is_running(int endpoint) const = 0;
	// A node: its kernel runs, its process running or stopped. A requester: it has a request.
	virtual bool can_take_datagrams(int endpoint) const = 0;
	virtual bool knows_address(int node, int endpoint) const = 0;  // endpoint: a requester
	virtual void record_address(int node, int requester) = 0;
	virtual void deliver(int to, int from, std::vector<char> &&bytes) = 0;
	virtual void record_failed_check(int endpoint, const std::string &what) = 0;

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
	void on_event(const Event &event);
	// The endpoint's power went off: what still waited for its uplink is lost.
	void lose_unsent(int endpoint);

	// ---- faults
	// Returns the id of the cut. An empty second_side stands for all endpoints but the first side's.
	int add_cut(const std::set<int> &first_side, const std::set<int> &second_side, const CutOptions &options = {});
	void remove_cut(int id);

	bool can_reach(int from, int to) const;  // both have a process, and no cut is in the way
	// It reaches no other endpoint, and none reaches it.
	bool is_cut_off(int endpoint) const { return !has_path(endpoint, Counted::every_cut); }
	// The same once every cut that is not permanent has healed.
	bool is_cut_off_for_good(int endpoint) const { return !has_path(endpoint, Counted::for_good); }
	// By endpoint, a number for its side of the cuts. Endpoints with the same number reach, and are reached by, the
	// same others.
	common::IndexedVector<int> side_number_by_endpoint() const;
	Duration unloaded_latency(size_t bytes) const;  // with idle links and no jitter

	uint64_t lost_count = 0, unknown_address_count = 0;
	uint64_t duplicated_count = 0;
	common::IndexedVector<uint64_t> uplink_busy_ns;  // by endpoint; it ends at the last that sent
	// If set, called with each datagram that goes on an uplink, lost later or not: from, to, bytes.
	std::function<void(int, int, const std::vector<char> &)> on_send;

private:
	struct LinkState {
		Time until;  // it lasts until then (no_time: none drawn yet)
		bool is_bad = false;
	};
	struct Cut {
		common::IndexedVector<char> first_side, second_side;  // by endpoint: it is on that side
		bool is_oneway = false;
		bool is_from_the_rest = false;  // first_side is cut from all others; second_side is empty
		bool is_permanent = false;
		bool blocks(int from, int to) const;
	};
	enum class Counted { every_cut, for_good };
	struct Flight {  // a datagram on its way
		int sender = 0, receiver = 0;
		Time leaves_uplink_at;
		std::vector<char> datagram = {};
		Duration late = {};
		std::optional<Duration> copy_delay = {};  // how long after it a copy comes (nullopt: none does)
		bool is_unsent = false;                   // lost with its sender's power before it was through
	};

	Rng &stream(common::IndexedVector<Rng> &streams, uint64_t use, int endpoint);
	// Whether a datagram that leaves the uplink at `at` is lost. For one sender, `at` must not go back between
	// calls.
	bool draw_loss(int from, Time at);

	bool is_path_open(int from, int to, Counted counted) const;
	bool has_path(int endpoint, Counted counted) const;  // from it to another endpoint, or back

	static uint64_t datagram_wire_bytes(size_t bytes);  // with the IP and UDP headers
	static Duration link_time(size_t bytes, double mbit);
	// Puts a datagram on the link behind what it already carries. Returns when it is through.
	Time occupy_uplink(int from, size_t bytes);
	Time occupy_downlink(int to, size_t bytes);
	Duration draw_jitter(Rng &random) const;

	void put_in_flight(Flight &&flight, Time downlink_at);
	Flight take_out(int32_t id);  // of flights_
	void reach_downlink(int32_t id);
	void leave_downlink(int32_t id);
	void arrive(Flight &&flight);  // takes it to the receiver, unless the path has broken or nobody is there

	const protocol::Layout &layout_;
	EventQueue &events_;
	EndpointHost &hosts_;
	const uint64_t seed_;
	int requester_count_ = 0;
	// One stream per sending endpoint and use, so that one more draw of one does not change the others.
	common::IndexedVector<Rng> rng_network_, rng_loss_;
	common::IndexedVector<LinkState> link_state_;  // by endpoint, of its uplink (NetworkConfig::burst_ms)
	std::map<int, Cut> cuts_;
	int cut_number_ = 0;
	common::IndexedVector<Time> uplink_free_at_, downlink_free_at_;  // by endpoint
	// By path (from, to): when its last datagram reaches the downlink.
	std::unordered_map<uint64_t, Time> last_downlink_at_by_path_;
	common::IndexedVector<Flight> flights_;
	std::vector<int32_t> free_flights_;
};

}  // namespace simulator
