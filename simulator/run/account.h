// --account: what each endpoint sent, by the kind of value and by whether the sender is the receiver's counterpart,
// which only whoever sees every datagram and where every node is can tell. (Where the time of a step goes is in the
// run's events: experiments/record.)
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "common/time.h"
#include "protocol/base/names.h"
#include "protocol/membership/placement.h"
#include "protocol/transport/datagram.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/run/options.h"

namespace simulator {

// By the kind of value, and by whether the sender is the receiver's counterpart for it among the present nodes
// (Placement::counterpart). A whole sum has no counterpart.
enum class PieceClass : uint8_t {
	partial_sum_from_counterpart,
	partial_sum_from_another,
	slice_from_counterpart,
	slice_from_another,
	whole_sum,
	stage_output_from_counterpart,
	stage_output_from_another,
	rest
};
constexpr size_t piece_classes = std::to_underlying(PieceClass::rest) + 1;
// An entry for each protocol::ValueKind, found by its number: the kinds start at 1 and snapshot is the last.
constexpr size_t kind_count = std::to_underlying(protocol::ValueKind::snapshot) + 1;

struct EndpointTraffic {
	std::array<uint64_t, piece_classes> piece_bytes{};  // by PieceClass
	uint64_t sent_datagrams = 0;
	uint64_t sent_piece_datagrams = 0;
	uint64_t sent_wants_answer = 0;
	uint64_t sent_ask_datagrams = 0;
	std::array<uint64_t, kind_count> sent_asks{};  // by ValueKind
	// The datagrams sent to it, lost on the way or not.
	uint64_t received_datagrams = 0;
	uint64_t received_wants_answer = 0;
	uint64_t received_ask_datagrams = 0;
	std::array<uint64_t, kind_count> received_asks{};
};

// The datagrams of one node in a span of time (--account-node). The pieces of a value to or from one peer are kept
// together.
struct WatchedTraffic {
	int node = protocol::no_node;
	Time from;
	Time to;
	struct PiecesKey {
		bool is_sent;  // by the node; otherwise to it
		int peer;
		protocol::ValueName value;
		auto operator<=>(const PiecesKey &) const = default;
	};
	struct Pieces {
		Time first;
		Time last;
		uint64_t count = 0;
		uint64_t bytes = 0;
	};
	std::map<PiecesKey, Pieces> pieces;
	std::vector<std::pair<Time, std::string>> asks;  // when, and the line to print

	bool is_watching(int sender, int receiver, Time now) const
	{
		return (sender == node || receiver == node) && now >= from && now < to;
	}
	void record_asks(int sender, int receiver, Time now, const protocol::Datagram &datagram);
	void record_piece(int sender, int receiver, Time now, const protocol::Piece &piece);
};

class Account {
public:
	// Begins to collect. The account must outlive the cluster's run.
	void attach(SimulatedCluster &cluster, const SimulateOptions &options);
	void print(const SimulatedCluster &cluster) const;

private:
	void record_datagram(const SimulatedCluster &cluster, int from, int to, const std::vector<char> &bytes);
	void update_sender_shard(const SimulatedCluster &cluster, int from);
	void count_datagram(int from, int to, const protocol::Datagram &datagram);
	void count_piece(const SimulatedCluster &cluster, int from, int to, const protocol::Piece &piece);

	void print_watched_node() const;
	void print_pieces(const SimulatedCluster &cluster) const;
	void print_busiest_nodes(const SimulatedCluster &cluster) const;
	void print_node(const SimulatedCluster &cluster, int node) const;

	common::IndexedVector<EndpointTraffic> by_endpoint_;
	std::map<std::pair<int, int>, uint64_t> bytes_between_;  // by (sender, receiver)
	uint64_t unread_ = 0;                                    // datagrams that could not be decoded
	// Where the nodes really are, by the last datagram each sent.
	std::optional<protocol::Placement> true_placement_;
	common::IndexedVector<int32_t> last_shard_;  // by node: its shard in true_placement_
	WatchedTraffic watched_;
};

}  // namespace simulator
