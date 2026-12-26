// What a node sends. Every datagram that tells begins the same (head): who the node is, as it last said of itself; its
// echo of the endpoint the datagram goes to; the request its lane computes and its record; and its roster's digest, with
// the entries that endpoint is to be told
// (Roster::tell), in the room left; and but for one that gives a piece, what it says of the requests (says). Sent, a datagram has the node's stamp, each later than the one
// before, and one that asks is noted as asked (Evidence::asking). A piece of a value no step waits for goes
// alone in its datagram, with no stamp (send_bulk). It knows nothing of what a datagram asks or gives: who sends one
// adds that to the header it is given.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "protocol/evidence/evidence.h"
#include "protocol/evidence/roster.h"
#include "protocol/io/network.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

class Sender {
public:
	// self: what the node says of itself, as of its last settle; request, rec: the one its lane computes and its record,
	// read as a header is made; now: its time, as each input brings it; datagrams_out, bytes_out: the node's counts of what it sent
	Sender(int32_t id, uint32_t group, Evidence &ev, Roster &roster, Uplink &up, NodeNetwork &net, const Self &self, const RequestId &request, const LaneRecord &rec,
	       const uint64_t &now, uint64_t &datagrams_out, uint64_t &bytes_out)
		: id(id), group(group), ev(ev), roster(roster), up(up), net(net), self(self), request(request), rec(rec), now(now), datagrams_out(datagrams_out),
		  bytes_out(bytes_out)
	{
	}
	// what the node says of the requests to an endpoint (Datagram::requests): said of each datagram it is the head of
	std::function<void(int32_t to, Datagram &d)> says;
	// what every datagram to `to` carries, with as many entries of the roster as keep its header within `most` bytes
	Datagram head(int32_t to, size_t most) { return head(to, most, true); }
	// its stamp's clock: the time, each datagram's later than the one before
	uint64_t send(int32_t to, Datagram &&d);
	uint64_t send_piece(int32_t to, Piece &&piece);	// one a step waits for, with what the node tells of itself
	void send_bulk(int32_t to, const Piece &piece);	// ... no step
	uint64_t stamp() const { return stamped; }	// its last stamp: every datagram it sends from here has a later one

private:
	const int32_t id;
	const uint32_t group;
	Evidence &ev;
	Roster &roster;
	Uplink &up;
	NodeNetwork &net;
	const Self &self;
	const RequestId &request;
	const LaneRecord &rec;
	const uint64_t &now;
	uint64_t &datagrams_out, &bytes_out;
	uint64_t stamped = 0;
	Datagram head(int32_t to, size_t most, bool speaks);
};

}	// namespace protocol
