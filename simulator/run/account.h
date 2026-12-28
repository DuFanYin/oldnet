// --account: where the time of each step goes, and what each endpoint sent. Collected as the run goes, printed at its
// end.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/membership/placement.h"
#include "protocol/transport/datagram.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/run/options.h"

namespace simulator {

// The pieces sent, by the kind of value and by whether the sender is the receiver's counterpart for it among the
// present nodes (Placement::counterpart). When every value comes from the counterpart, each uplink carries the share of
// one asker. A whole sum has no counterpart.
enum class PieceClass {
	partial_sum_from_counterpart,
	partial_sum_from_another,
	slice_from_counterpart,
	slice_from_another,
	whole_sum,
	stage_output_from_counterpart,
	stage_output_from_another,
	rest
};
constexpr size_t piece_classes = 8;
constexpr size_t kind_count = 9;  // by protocol::ValueKind, which starts at 1

// What one endpoint sent, and what was sent to it.
struct EndpointTraffic {
	std::array<uint64_t, piece_classes> piece_bytes{};  // by PieceClass
	uint64_t sent_datagrams = 0;
	uint64_t sent_piece_datagrams = 0;
	uint64_t sent_wants_answer = 0;
	uint64_t sent_ask_datagrams = 0;
	std::array<uint64_t, kind_count> sent_asks{};  // by ValueKind
	// The same for the datagrams sent to it.
	uint64_t received_datagrams = 0;
	uint64_t received_wants_answer = 0;
	uint64_t received_ask_datagrams = 0;
	std::array<uint64_t, kind_count> received_asks{};
};

// The datagrams of one node in a span of time (--account-node). Each datagram with asks is kept as it is. The pieces of
// a value to or from one peer are kept together.
struct WatchedTraffic {
	int node = protocol::no_node;
	uint64_t from = 0;
	uint64_t to = 0;
	struct PiecesKey {
		bool is_sent;  // by the node; otherwise it is sent to it
		int peer;
		protocol::ValueName value;
		auto operator<=>(const PiecesKey &) const = default;
	};
	struct Pieces {
		uint64_t first = 0;
		uint64_t last = 0;
		uint64_t count = 0;
		uint64_t bytes = 0;
	};
	std::map<PiecesKey, Pieces> pieces;
	std::vector<std::pair<uint64_t, std::string>> asks;  // when, and the line to print

	bool is_watching(int sender, int receiver, uint64_t now) const
	{
		return (sender == node || receiver == node) && now >= from && now < to;
	}
	void record_asks(int sender, int receiver, uint64_t now, const protocol::Datagram &datagram);
	void record_piece(int sender, int receiver, uint64_t now, const protocol::Piece &piece);
};

class Account {
public:
	// Begins to collect: the times of each step, and each datagram as it is sent (Network::on_send).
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

	SimulatedStepTimes step_times_;
	std::vector<EndpointTraffic> by_endpoint_;
	std::map<std::pair<int, int>, uint64_t> bytes_between_;  // by (sender, receiver)
	uint64_t unread_ = 0;                                    // datagrams that could not be decoded
	// Where the nodes really are, not where any of them believes the others to be. Updated for a node when it
	// sends.
	std::optional<protocol::Placement> true_placement_;
	std::vector<int32_t> last_shard_;  // by node: its shard in true_placement_, at first its home
	WatchedTraffic watched_;
};

}  // namespace simulator
