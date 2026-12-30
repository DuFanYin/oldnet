#include "runtime/udp_network.h"

#include <arpa/inet.h>

#include <algorithm>
#include <cerrno>
#include <utility>

#include "common/find_in.h"
#include "common/line.h"
#include "device/clock.h"
#include "protocol/transport/datagram.h"

using namespace protocol;

namespace runtime {

namespace {

// An IPv4 socket address in one number.
uint64_t address_key(const sockaddr_in &address)
{
	return uint64_t{ address.sin_addr.s_addr } << 16 | ntohs(address.sin_port);
}

}  // namespace

UdpNetwork::UdpNetwork(const RunPlan &plan, int id, const EndpointAddress &own_address, Loop &loop, InputGate &gate,
	const planning::UdpBuffers &buffers)
	: layout_(plan.layout),
	  id_(id),
	  group_id_(
		  make_group_id(plan.layout, make_group_config(plan.settings, plan.shape), make_timing(plan.settings))),
	  loop_(loop),
	  gate_(gate)
{
	for (const EndpointAddress &node_address : plan.node_addresses) {
		const int node = node_addresses_.size();
		const std::optional<sockaddr_in> &address =
			node_addresses_.emplace_back(make_socket_address(node_address.ip, node_address.port));
		if (address)
			node_by_address_[address_key(*address)] = node;
	}
	socket_ = bind_udp(own_address.ip, own_address.port, buffers);
	enable_arrival_times(socket_.number());  // the gate is told when each datagram came
}

UdpNetwork::~UdpNetwork() { loop_.unwatch(socket_.number()); }

void UdpNetwork::start(std::function<void(DatagramInput &&)> deliver)
{
	deliver_ = std::move(deliver);
	loop_.watch(socket_.number(), [this] { read_datagrams(); });
}

std::string UdpNetwork::counts_line() const { return common::Line("counts net").add(counts_).str(); }

std::optional<sockaddr_in> UdpNetwork::find_address(int endpoint) const
{
	if (node_addresses_.has(endpoint))
		return node_addresses_[endpoint];
	const sockaddr_in *requester = common::find_in(requester_addresses_, endpoint);
	return requester ? std::optional(*requester) : std::nullopt;
}

// The endpoint that a datagram came from. Nothing if it is none that this one knows. A requester is at the datagram's
// address from then on: one restarted may be at another, or be where another requester was.
std::optional<int> UdpNetwork::identify_sender(const ReceivedDatagram &datagram)
{
	if (const int *node = common::find_in(node_by_address_, address_key(datagram.from)))
		return *node;
	int sender = no_node;
	if (const std::optional<ReceivedPiece> piece = decode_piece(datagram.bytes, group_id_))
		sender = piece->sender;
	else if (const std::optional<Datagram> decoded = decode(datagram.bytes, group_id_))
		sender = decoded->sender;
	if (!layout_.is_requester(sender) || sender == id_)
		return std::nullopt;
	requester_addresses_[sender] = datagram.from;
	return sender;
}

// Each datagram is read once the gate is open. Until then the next one stays in the socket.
void UdpNetwork::read_datagrams()
{
	for (int reads = 0; reads < max_reads_per_pass && gate_.is_open(); reads++) {
		UdpReadResult read = read_udp(socket_.number());
		if (read.is_empty)
			return;
		if (read.datagram)
			receive(std::move(*read.datagram));
	}
	loop_.read_again(socket_.number(), gate_.opens_at());
}

void UdpNetwork::receive(ReceivedDatagram &&datagram)
{
	const std::optional<int> sender = identify_sender(datagram);
	if (!sender) {
		counts_.in_unknown++;
		return;
	}
	counts_.in_udp++;
	counts_.in_bytes += datagram.bytes.size();
	gate_.take_datagram(datagram.arrived_at, [&] {
		const uint64_t now = device::device_ns(),
			       arrived_at = datagram.arrived_at ? std::min(datagram.arrived_at, now) : now;
		deliver_(DatagramInput{ .sender = *sender,
			.bytes = std::move(datagram.bytes),
			.waited = common::Duration::from_ns(now - arrived_at) });
	});
}

void UdpNetwork::send(int to, std::vector<char> &&bytes)
{
	const std::optional<sockaddr_in> address = find_address(to);
	if (to == id_ || bytes.size() > max_datagram_bytes || !address) {
		counts_.lost++;
		return;
	}
	counts_.out_udp++;
	counts_.out_bytes += bytes.size();
	const int error = send_udp(socket_.number(), *address, bytes);
	counts_.lost += error != 0;
	counts_.lost_at_buffer += error == EAGAIN || error == ENOBUFS;
}

}  // namespace runtime
