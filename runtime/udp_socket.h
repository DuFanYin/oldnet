// UDP sockets. How large their buffers are to be is the planning's to say (planning/sockets.h).
#pragma once
#include <netinet/in.h>

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <vector>

#include "common/file_descriptor.h"
#include "planning/sockets.h"

namespace runtime {

// The socket address of ip:port. Nothing if ip is not an IPv4 address.
std::optional<sockaddr_in> make_socket_address(const std::string &ip, uint16_t port);

// A socket bound to ip:port, with these buffers. Throws if it cannot be had.
common::FileDescriptor bind_udp(const std::string &ip, uint16_t port, const planning::UdpBuffers &buffers);

// Whether the host gives a socket these buffers, or why not. The kernel cuts a buffer to its net.core.rmem_max (or
// wmem_max), unless the process may force it (CAP_NET_ADMIN).
[[nodiscard]] std::expected<void, std::string> check_host_buffers(const planning::UdpBuffers &buffers);

// The kernel stamps each datagram as it reaches the socket (ReceivedDatagram::arrived_at). It takes the kernel a moment
// to begin: one that comes before then is stamped as it is read.
void enable_arrival_times(int socket);

// Sends a datagram, which is lost if it cannot go now, as on a network. Returns 0, or why the kernel did not take it:
// an errno. EAGAIN or ENOBUFS: there was no room, in the socket's send buffer or in
// the device's queue.
[[nodiscard]] int send_udp(int socket, const sockaddr_in &to, const std::vector<char> &bytes);

struct ReceivedDatagram {
	sockaddr_in from{};
	uint64_t arrived_at = 0;  // when it reached the socket (device_ns). 0: the kernel did not stamp it
	std::vector<char> bytes;
};

// What one read of a socket gave. It gave no datagram if the socket was empty. It gave none either if the one there
// could not be read, or was longer than any of the protocol's: that one is lost, and the socket may hold more.
struct UdpReadResult {
	bool is_empty = false;
	std::optional<ReceivedDatagram> datagram;
};
UdpReadResult read_udp(int socket);

}  // namespace runtime
