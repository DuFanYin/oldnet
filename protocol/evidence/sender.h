// What a node sends. Every datagram that tells begins the same (head): who the node is, as it last said of itself; its
// echo of the endpoint the datagram goes to; the shard a coordinator would have that node on; its lanes' sections, as
// many as fit, one first and the others in turn; and its roster's digest, with the entries that endpoint is to be told
// (Roster::tell), in the room left. Sent, a datagram has the node's stamp, each later than the one
// before, and one that asks is noted as asked (Evidence::asking). A piece of a snapshot or of a shard's weights goes
// alone in its datagram, with no stamp (send_bulk). It knows nothing of what a datagram asks or gives: who sends one
// adds that to the header it is given.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/evidence/evidence.h"
#include "protocol/evidence/roster.h"
#include "protocol/io/network.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

class Sender {
public:
	// a lane as its section says it: what it is told and its record, read as a header is made
	struct Lane {
		const Told *told;
		const LaneRecord *rec;
	};
	// self: what the node says of itself, as of its last settle; now: its time, as each input brings it; datagrams_out,
	// bytes_out: the node's counts of what it sent
	Sender(int32_t id, uint32_t group, Evidence &ev, Roster &roster, Uplink &up, NodeNetwork &net, const Self &self, const uint64_t &now, uint64_t &datagrams_out,
	       uint64_t &bytes_out)
		: id(id), group(group), ev(ev), roster(roster), up(up), net(net), self(self), now(now), datagrams_out(datagrams_out), bytes_out(bytes_out)
	{
	}
	std::vector<Lane> lanes;	// by lane
	// while the node holds the coordinator's role: the shard it would have each node on, told to that node in every
	// header (none: it does not hold the role)
	const std::map<int32_t, int32_t> *wishes = nullptr;
	// what every datagram to `to` carries: its lanes, `first` before the others (-1: in turn), as many as keep its header
	// within `most` bytes
	Datagram head(int32_t to, int first, size_t most);
	// its stamp's clock: the time, each datagram's later than the one before
	uint64_t send(int32_t to, Datagram &&d);
	void send_bulk(int32_t to, const Piece &piece);
	uint64_t stamp() const { return stamped; }	// its last stamp: every datagram it sends from here has a later one

private:
	const int32_t id;
	const uint32_t group;
	Evidence &ev;
	Roster &roster;
	Uplink &up;
	NodeNetwork &net;
	const Self &self;
	const uint64_t &now;
	uint64_t &datagrams_out, &bytes_out;
	uint32_t lane_turn = 0;
	uint64_t stamped = 0;
};

}	// namespace protocol
