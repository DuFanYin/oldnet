#include "simulator/network/network.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <utility>

#include "device/network.h"

using namespace protocol;

namespace simulator {

namespace {

// Each use of random numbers has its own streams.
constexpr uint64_t loss_stream = 0x6c6f730000ULL;
constexpr uint64_t network_stream = 0x6e65740000ULL;

}  // namespace

Network::Network(const Layout &layout, const NetworkConfig &network_config, EventQueue &events, EndpointHost &hosts,
	uint64_t seed)
	: config(network_config),
	  layout_(layout),
	  events_(events),
	  hosts_(hosts),
	  seed_(seed),
	  uplink_free_at_((size_t)layout.N, 0),
	  downlink_free_at_((size_t)layout.N, 0)
{
}

void Network::add_requester()
{
	requester_count_++;
	uplink_free_at_.push_back(0);
	downlink_free_at_.push_back(0);
	// A requester added after a cut is on neither side of it.
	for (auto &[id, cut] : cuts_) {
		cut.first_side.push_back(0);
		cut.second_side.push_back(0);
	}
}

Rng &Network::stream(std::vector<Rng> &streams, uint64_t use, int endpoint)
{
	while ((int)streams.size() <= endpoint)
		streams.emplace_back(mix64(seed_, use + streams.size()));
	return streams[(size_t)endpoint];
}

// With burst_ms, the uplink is in a good or a bad state (Gilbert's model). The bad state loses every packet, the good
// one none. Their lengths are exponential: burst_ms on average for the bad one, and for the good one what makes the
// link bad for `loss` of the time.
bool Network::draw_packet_loss(int from, uint64_t at)
{
	if (config.loss <= 0)
		return false;
	Rng &random = stream(rng_loss_, loss_stream, from);
	if (config.burst_ms <= 0)
		return random.uniform() < config.loss;
	if (config.loss >= 1)
		return true;
	if ((int)link_state_.size() <= from)
		link_state_.resize((size_t)from + 1);
	LinkState &link = link_state_[(size_t)from];
	const auto draw_duration = [&] {
		const double average_ms =
			link.is_bad ? config.burst_ms : config.burst_ms * (1 - config.loss) / config.loss;
		return 1 + (uint64_t)(-std::log(1 - random.uniform()) * average_ms * 1e6);
	};
	// The first state.
	if (link.until == 0) {
		link.is_bad = random.uniform() < config.loss;
		link.until = draw_duration();
	}
	while (link.until <= at) {
		link.is_bad = !link.is_bad;
		link.until += draw_duration();
	}
	return link.is_bad;
}

bool Network::draw_loss(int from, size_t bytes, uint64_t at)
{
	const size_t packet_bytes = (size_t)(config.mtu - 20);                 // without its IP header
	const size_t packets = (8 + bytes + packet_bytes - 1) / packet_bytes;  // 8: the UDP header (first packet)
	bool is_lost = false;
	for (size_t i = 0; i < packets; i++)
		is_lost = draw_packet_loss(from, at) || is_lost;
	return is_lost;
}

// ---- who reaches whom

bool Network::can_reach(int from, int to) const
{
	return hosts_.has_process(from) && hosts_.has_process(to) && is_path_open(from, to, Counted::every_cut);
}

bool Network::has_path(int endpoint, Counted counted) const
{
	for (int other = 0; other < endpoint_count(); other++)
		if (other != endpoint &&
			(is_path_open(endpoint, other, counted) || is_path_open(other, endpoint, counted)))
			return true;
	return false;
}

bool Network::is_path_open(int from, int to, Counted counted) const
{
	if (from == to)
		return true;
	for (const auto &[id, cut] : cuts_)
		if ((counted == Counted::every_cut || cut.is_permanent) && cut.blocks(from, to))
			return false;
	return true;
}

bool Network::Cut::blocks(int from, int to) const
{
	if (is_from_the_rest)
		return first_side[(size_t)from] != first_side[(size_t)to];
	const bool is_forward = first_side[(size_t)from] && second_side[(size_t)to];
	const bool is_backward = second_side[(size_t)from] && first_side[(size_t)to];
	return is_forward || (is_backward && !is_oneway);
}

std::vector<int> Network::side_number_by_endpoint() const
{
	std::map<std::vector<char>, int> numbers;  // by the endpoint's side of every cut
	std::vector<int> side_by_endpoint;
	for (size_t endpoint = 0; endpoint < (size_t)endpoint_count(); endpoint++) {
		std::vector<char> side_by_cut;
		for (const auto &[id, cut] : cuts_) {
			// 0: neither; 1: a; 2: b; 3: both.
			const int side = cut.first_side[endpoint] + 2 * cut.second_side[endpoint];
			side_by_cut.push_back((char)side);
		}
		side_by_endpoint.push_back(numbers.emplace(std::move(side_by_cut), (int)numbers.size()).first->second);
	}
	return side_by_endpoint;
}

// ---- how long a datagram takes

uint64_t Network::datagram_wire_bytes(size_t bytes) { return (uint64_t)bytes + device::ip_udp_header_bytes; }

uint64_t Network::link_ns(size_t bytes, double mbit)
{
	return (uint64_t)((double)datagram_wire_bytes(bytes) * 8.0 / (mbit * 1e6) * 1e9);
}

// Rounded once, at the end. The sum of link_ns() and the delay would be rounded several times.
uint64_t Network::unloaded_latency_ns(size_t bytes) const
{
	const double bits = (double)datagram_wire_bytes(bytes) * 8.0;
	return (uint64_t)(bits / (config.up_mbit * 1e6) * 1e9 + config.delay_ms * 1e6 +
		bits / (config.down_mbit * 1e6) * 1e9);
}

uint64_t Network::occupy_uplink(int from, size_t bytes)
{
	const uint64_t carried_ns = link_ns(bytes, config.up_mbit);
	if (uplink_busy_ns.size() <= (size_t)from)
		uplink_busy_ns.resize((size_t)from + 1);
	uplink_busy_ns[(size_t)from] += carried_ns;
	uint64_t &free_at = uplink_free_at_[(size_t)from];
	free_at = std::max(free_at, events_.now) + carried_ns;
	return free_at;
}

uint64_t Network::occupy_downlink(int to, size_t bytes)
{
	uint64_t &free_at = downlink_free_at_[(size_t)to];
	free_at = std::max(free_at, events_.now) + link_ns(bytes, config.down_mbit);
	return free_at;
}

uint64_t Network::draw_jitter(Rng &random) const
{
	return config.jitter_ms > 0 ? (uint64_t)(2 * config.jitter_ms * 1e6 * random.uniform()) : 0;
}

// ---- sending

// A datagram takes its time on the uplink even if it is then lost. On one path no datagram overtakes an earlier one,
// except the late and the duplicated ones.
void Network::send(int from, int to, std::vector<char> &&datagram)
{
	if (is_node(from) && !hosts_.is_running(from))
		return;
	if (!is_endpoint(to) || to == from) {
		hosts_.record_failed_check(from, std::format("a datagram to endpoint {}, which there is not", to));
		return;
	}
	if (is_node(from) && !is_node(to) && !hosts_.knows_address(from, to)) {
		unknown_address_count++;
		lost_count++;
		return;
	}
	const uint64_t up_at = occupy_uplink(from, datagram.size());
	if (on_send)
		on_send(from, to, datagram);
	if (!can_reach(from, to) || draw_loss(from, datagram.size(), up_at)) {
		lost_count++;
		return;
	}
	Rng &random = stream(rng_network_, network_stream, from);
	uint64_t &last_down_at = last_downlink_at_by_path_[(uint64_t)(uint32_t)from << 32 | (uint32_t)to];
	last_down_at = std::max(up_at + (uint64_t)(config.delay_ms * 1e6) + draw_jitter(random), last_down_at);
	Flight flight{ .sender = from, .receiver = to, .leaves_uplink_at = up_at };
	if (config.duplicate_probability > 0 && random.uniform() < config.duplicate_probability) {
		flight.copy_delay_ns = 1 + (uint64_t)(unloaded_latency_ns(datagram.size()) * random.uniform());
		duplicated_count++;
	}
	if (config.late_probability > 0 && random.uniform() < config.late_probability)
		flight.late_ns = (uint64_t)(config.max_late_s * 1e9 * random.uniform());
	flight.datagram = std::move(datagram);
	put_in_flight(std::move(flight), last_down_at);
}

void Network::put_in_flight(Flight &&flight, uint64_t downlink_at)
{
	uint32_t id = (uint32_t)flights_.size();
	if (free_flights_.empty()) {
		flights_.push_back(std::move(flight));
	} else {
		id = free_flights_.back();
		free_flights_.pop_back();
		flights_[id] = std::move(flight);
	}
	events_.push(downlink_at, EventKind::datagram_at_downlink, (int32_t)id);
}

void Network::lose_unsent(int endpoint)
{
	for (Flight &flight : flights_)
		if (flight.sender == endpoint && flight.leaves_uplink_at > events_.now)
			flight.is_unsent = true;
	uint64_t &free_at = uplink_free_at_[(size_t)endpoint];
	free_at = std::min(free_at, events_.now);
}

Network::Flight Network::take_out(uint32_t id)
{
	free_flights_.push_back(id);
	return std::exchange(flights_[id], {});
}

void Network::reach_downlink(uint32_t id)
{
	const Flight &flight = flights_[id];
	if (flight.is_unsent) {
		take_out(id);
		lost_count++;
		return;
	}
	const uint64_t through_at = occupy_downlink(flight.receiver, flight.datagram.size());
	if (flight.copy_delay_ns)
		events_.call_at(through_at + *flight.copy_delay_ns,
			[this, copy = flight]() mutable { arrive(std::move(copy)); });
	events_.push(through_at + flight.late_ns, EventKind::datagram_delivered, (int32_t)id);
}

void Network::leave_downlink(uint32_t id) { arrive(take_out(id)); }

void Network::arrive(Flight &&flight)
{
	const int from = flight.sender, to = flight.receiver;
	// The path may have broken while the datagram was in flight. What became of the sender does not matter.
	if (!is_path_open(from, to, Counted::every_cut) || !hosts_.has_process(to) || !hosts_.can_take_datagrams(to)) {
		lost_count++;
		return;
	}
	if (is_node(to) && !is_node(from))
		hosts_.record_address(to, from);
	hosts_.deliver(to, from, std::move(flight.datagram));
}

void Network::on_event(const Event &event)
{
	switch (event.kind) {
	case EventKind::datagram_at_downlink:
		reach_downlink((uint32_t)event.subject);
		break;
	case EventKind::datagram_delivered:
		leave_downlink((uint32_t)event.subject);
		break;
	default:
		break;
	}
}

// ---- faults

int Network::add_cut(const std::set<int> &first_side, const std::set<int> &second_side, const CutOptions &options)
{
	Cut cut;
	cut.first_side.assign((size_t)endpoint_count(), 0);
	cut.second_side.assign((size_t)endpoint_count(), 0);
	for (int endpoint : first_side)
		cut.first_side[(size_t)endpoint] = 1;
	for (int endpoint : second_side)
		cut.second_side[(size_t)endpoint] = 1;
	cut.is_from_the_rest = second_side.empty();
	cut.is_oneway = options.is_oneway && !second_side.empty();
	cut.is_permanent = options.is_permanent;
	const int id = cut_number_++;
	cuts_[id] = std::move(cut);
	return id;
}

void Network::remove_cut(int id) { cuts_.erase(id); }

}  // namespace simulator
