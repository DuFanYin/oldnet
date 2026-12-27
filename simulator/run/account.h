// --account: where a step's time goes, and what each endpoint sent, read as it is sent; said once the run is over.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/evidence/placement.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/run/options.h"

namespace simulator {

// --account: what each endpoint sent, read as it is sent (Network::on_send). A piece by the value it is of, and whether
// its sender is the receiver's counterpart for that value among the nodes that are there (Placement::counterpart: the
// pairing that has each link up carry one asker's share; a sum whole has none); a datagram by what else it carries
struct Sent {
	enum Class { part_paired, part_other, slice_paired, slice_other, sum_whole, handed_paired, handed_other, rest, classes };
	static constexpr const char *class_names[classes] = { "parts of the receiver's counterpart", "parts of another", "a sum's slices of the counterpart",
							      "a sum's slices of another", "sums whole", "handed of the counterpart", "handed of another",
							      "the rest" };
	static constexpr const char *kind_names[9] = { "", "the request", "tokens", "handed", "parts", "sums", "weights", "rows", "tables" };
	struct Of {
		std::array<uint64_t, classes> bytes{};	// its pieces' bytes
		uint64_t datagrams = 0, with_piece = 0, asking = 0, with_asks = 0, got = 0, got_asking = 0, got_with_asks = 0;
		std::array<uint64_t, 9> asks{}, got_asks{};	// the asks it sent and those sent to it, by the kind of value
	};
	std::vector<Of> of;				// by endpoint
	std::unordered_map<uint64_t, uint64_t> to;	// (from, to): bytes
	uint64_t unread = 0;
	// where the nodes are, as it is and not as any of them has heard: each said of as it sends
	std::optional<protocol::Placement> where;
	std::vector<int32_t> on;	// ... by node, the shard last said of it (its home at first; -1: none)
	// one node's datagrams in a window (--account-node): its asks and those sent to it as they are; a value's pieces to
	// or from one peer together, from the first to the last of them
	int node = -1;
	uint64_t node_from = 0, node_to = 0;
	struct Pieces { uint64_t first = 0, last = 0, n = 0, bytes = 0; };
	std::map<std::tuple<bool, int, protocol::Name>, Pieces> node_pieces;	// by (sent by it, the peer, the value)
	std::vector<std::pair<uint64_t, std::string>> node_asks;
	static bool off_pairing(int c) { return c == part_other || c == slice_other || c == sum_whole || c == handed_other; }
};


struct Account {
	StepAccount steps;
	Sent sent;
	// kept as sim runs: each step's times, each datagram as it is sent (Network::on_send); --account-node's of o
	void attach(SimulatedCluster &sim, const SimulateOptions &o);
	void print(const SimulatedCluster &sim) const;
};

}	// namespace simulator
