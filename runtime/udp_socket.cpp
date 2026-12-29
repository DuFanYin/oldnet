#include "runtime/udp_socket.h"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <format>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "common/numbers.h"
#include "device/clock.h"
#include "protocol/transport/datagram.h"

using namespace device;
using protocol::max_datagram_bytes;

namespace runtime {

namespace {

// The sockets API takes an address of any family by its general type.
const sockaddr *as_sockaddr(const sockaddr_in &address) { return reinterpret_cast<const sockaddr *>(&address); }

// One of a socket's two buffers, as the kernel names it.
struct BufferKind {
	const char *name;
	int option, forced_option;
	const char *limit_name;  // of net.core
};
constexpr BufferKind receive_buffer{ "receive", SO_RCVBUF, SO_RCVBUFFORCE, "rmem_max" };
constexpr BufferKind send_buffer{ "send", SO_SNDBUF, SO_SNDBUFFORCE, "wmem_max" };

// The host's net.core.<name>, as it is written there. "?" if it cannot be read.
std::string host_limit(const char *name)
{
	char line[32] = {};
	if (FILE *file = fopen(std::format("/proc/sys/net/core/{}", name).c_str(), "r")) {
		if (!fgets(line, sizeof(line), file))
			line[0] = 0;
		fclose(file);
	}
	const char *text = strtok(line, "\n");
	return text ? text : "?";
}

// Gives the socket a buffer of so many bytes, as the kernel counts them: twice what it is asked for. It is forced where
// the process may, but it is never larger than the device's limit (0: unknown). Returns why the socket has not got it,
// if it has not.
[[nodiscard]] std::expected<void, std::string> set_buffer(
	int socket, const BufferKind &kind, int64_t bytes, int64_t device_limit)
{
	const int asked = common::narrow<int>(std::min<int64_t>(bytes / 2, INT32_MAX));
	const int64_t counted = 2 * int64_t{ asked };
	if (const std::string why = planning::buffer_refusal(
		    std::format("a UDP socket's {} buffer", kind.name).c_str(), asked, device_limit, kind.limit_name);
		!why.empty())
		return std::unexpected(why);  // (a plan's budget is refused for it before: planning/budget.h)
	if (setsockopt(socket, SOL_SOCKET, kind.forced_option, &asked, sizeof(asked)) != 0)
		setsockopt(socket, SOL_SOCKET, kind.option, &asked, sizeof(asked));
	int given = 0;
	socklen_t size = sizeof(given);
	if (getsockopt(socket, SOL_SOCKET, kind.option, &given, &size) != 0)
		return std::unexpected(std::format("cannot read a UDP socket's buffer: {}", strerror(errno)));
	if (given >= counted)
		return {};
	return std::unexpected(std::format(
		"a UDP socket's {} buffer: the budget needs {} bytes, the host's kernel gives {} (net.core.{} is "
		"{}{}): raise it to at least {} (sysctl -w net.core.{}={}), or run the node with CAP_NET_ADMIN",
		kind.name, counted, given, kind.limit_name, host_limit(kind.limit_name),
		device_limit > 0 ? std::format(", the device's {}", device_limit) : "", asked, kind.limit_name, asked));
}

[[nodiscard]] std::expected<void, std::string> set_buffers(int socket, const planning::UdpBuffers &buffers)
{
	return set_buffer(socket, receive_buffer, buffers.receive_bytes, buffers.limits.max_receive_bytes)
		.and_then([&] {
		return set_buffer(socket, send_buffer, buffers.send_bytes, buffers.limits.max_send_bytes);
	});
}

// A time that the kernel stamped by the host's real-time clock, on the device's clock. One later than now counts as
// now.
uint64_t device_time_of(const timespec &stamp)
{
	timespec real_now;
	clock_gettime(CLOCK_REALTIME, &real_now);
	const uint64_t now = host_ns(), real = to_ns(real_now), stamped = to_ns(stamp);
	const uint64_t ago = real > stamped ? real - stamped : 0;
	return device_at(now > ago ? now - ago : 1);
}

}  // namespace

std::optional<sockaddr_in> make_socket_address(const std::string &ip, uint16_t port)
{
	sockaddr_in address{};
	address.sin_family = AF_INET;
	address.sin_port = htons(port);
	if (inet_pton(AF_INET, ip.c_str(), &address.sin_addr) != 1)
		return std::nullopt;
	return address;
}

common::FileDescriptor bind_udp(const std::string &ip, uint16_t port, const planning::UdpBuffers &buffers)
{
	const std::optional<sockaddr_in> address = make_socket_address(ip, port);
	if (!address)
		throw std::runtime_error(std::format("bad address {}", ip));
	common::FileDescriptor socket(::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0));
	if (!socket.is_open() || bind(socket.number(), as_sockaddr(*address), sizeof(*address)) != 0)
		throw std::system_error(errno, std::generic_category(), std::format("cannot bind UDP {}:{}", ip, port));
	if (const auto has_buffers = set_buffers(socket.number(), buffers); !has_buffers)
		throw std::runtime_error(has_buffers.error());
	return socket;
}

std::expected<void, std::string> check_host_buffers(const planning::UdpBuffers &buffers)
{
	const common::FileDescriptor socket(::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0));
	if (!socket.is_open())
		return std::unexpected(std::format("cannot make a UDP socket: {}", strerror(errno)));
	return set_buffers(socket.number(), buffers);
}

void enable_arrival_times(int socket)
{
	const int on = 1;
	if (setsockopt(socket, SOL_SOCKET, SO_TIMESTAMPNS, &on, sizeof(on)) != 0)
		throw std::system_error(
			errno, std::generic_category(), "cannot have the kernel stamp a UDP socket's datagrams");
}

int send_udp(int socket, const sockaddr_in &to, const std::vector<char> &bytes)
{
	const ssize_t sent = sendto(socket, bytes.data(), bytes.size(), MSG_DONTWAIT, as_sockaddr(to), sizeof(to));
	return sent < 0 ? errno : 0;
}

UdpReadResult read_udp(int socket)
{
	ReceivedDatagram datagram;
	char buffer[max_datagram_bytes + 1];  // one more than the longest: so a longer one shows
	iovec into{ buffer, sizeof(buffer) };
	alignas(cmsghdr) char control[CMSG_SPACE(sizeof(timespec))];
	msghdr message{};
	message.msg_name = &datagram.from;
	message.msg_namelen = sizeof(datagram.from);
	message.msg_iov = &into;
	message.msg_iovlen = 1;
	message.msg_control = control;
	message.msg_controllen = sizeof(control);
	ssize_t size;
	do
		size = recvmsg(socket, &message, MSG_DONTWAIT);
	while (size < 0 && errno == EINTR);
	if (size < 0)
		return { .is_empty = errno == EAGAIN, .datagram = {} };
	if (std::cmp_greater(size, max_datagram_bytes))
		return {};
	for (cmsghdr *header = CMSG_FIRSTHDR(&message); header; header = CMSG_NXTHDR(&message, header))
		if (header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_TIMESTAMPNS) {
			timespec stamp;
			memcpy(&stamp, CMSG_DATA(header), sizeof(stamp));
			datagram.arrived_at = device_time_of(stamp);
		}
	datagram.bytes.assign(buffer, buffer + size);
	return { .is_empty = false, .datagram = std::move(datagram) };
}

}  // namespace runtime
