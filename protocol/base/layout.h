// The layout of a run: its stages, shards and nodes, and what each node stores at the start. Shard q = g * P + k has
// rank k (of P) in stage g (of G). A node is on one shard at a time and starts on its home shard.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

namespace protocol {

// How a node's storage differs from what the layout assigns the node (default-constructed: not at all). The layout says
// what a storage held at the start of the run, the node says what its own holds. Tables that it holds beyond the
// assigned ones are not reported.
struct StorageDiff {
	uint32_t missing_weights = 0;  // bit i: the weights of the i-th shard assigned to it are missing
	// the same for the stages whose tables are assigned to it, in table_stages order (Layout::table_bit)
	uint32_t missing_tables = 0;
	// a bit per shard whose weights it holds beyond the assigned ones; the last byte has a bit set, so equal sets
	// compare equal
	std::vector<uint8_t> extra_weights;

	bool has_extra(int32_t shard) const;
	void add_extra(int32_t shard);
	std::vector<int32_t> extra_shards() const;  // ascending
	bool operator==(const StorageDiff &) const = default;
};
// The most shards a layout may have. Every datagram may carry a bit per shard (StorageDiff::extra_weights) and must
// have room for the rest of its header (checked in protocol/transport/datagram.h).
constexpr int max_shards = 512;

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;                         // stages, shards per stage, shards, nodes
	std::vector<std::set<int>> assigned_shards_by_node;     // by node: the shards its storage holds at the start
	std::vector<std::vector<int>> assigned_nodes_by_shard;  // by shard: the nodes that store it at the start
	// What these two tables take: the budget counts them, because they grow with the number of nodes.
	uint64_t memory_bytes() const;
	int shards_per_node = 1;  // at most, at the start
	// The stages that read a table: the one with layer 0 reads the token embeddings, the one with the PLE layer the
	// n-gram table. They follow from how the layers are divided, so a plan sets them. The default is the
	// simulator's.
	std::vector<int> table_stages{ 0 };

	// ---- what a number refers to
	// Endpoints 0 .. N - 1 are nodes; every endpoint from N up is a requester.
	bool is_node(int endpoint) const { return endpoint >= 0 && endpoint < N; }
	bool is_requester(int endpoint) const { return endpoint >= N; }
	bool is_shard(int shard) const { return shard >= 0 && shard < S; }
	bool is_stage(int stage) const { return stage >= 0 && stage < G; }

	// ---- stages and shards
	int stage(int shard) const { return shard / P; }
	int rank(int shard) const { return shard % P; }
	int shard(int stage, int rank) const { return stage * P + rank; }
	bool is_last_stage(int shard) const { return stage(shard) == G - 1; }
	int home_shard(int node) const { return node % S; }

	// ---- what the layout assigns a node to store
	const std::set<int> &assigned_shards(int node) const;  // empty: not a node of the layout
	bool reads_tables(int stage) const
	{
		return std::find(table_stages.begin(), table_stages.end(), stage) != table_stages.end();
	}
	// Whether the layout assigns the node this stage's tables: it does with any shard of the stage, if the stage
	// reads tables. A shard that a node fetches later brings only its weights; the node then takes the table rows
	// from others (Graph::needs_remote_rows).
	bool assigns_tables(int node, int tables_stage) const;
	// The stages whose tables the layout assigns the node.
	std::set<int> assigned_tables(int node) const;
	// The stage's bit in the node's StorageDiff::missing_tables (0: its tables are not assigned to the node).
	uint32_t table_bit(int node, int stage) const;

	// ---- what a node's storage holds, by its report
	bool stores_weights(int node, const StorageDiff &storage_diff, int shard) const;
	bool holds_tables(int node, const StorageDiff &storage_diff, int tables_stage) const;
	// The report of a storage that holds the weights of `shards` and the tables of the stages in `tables`.
	StorageDiff make_storage_diff(int node, const std::set<int32_t> &shards, const std::set<int32_t> &tables) const;

	// ---- the head's all-reduce
	// The last stage gathers the head's all-reduce (head_allreduce). For each stage before it, the last-stage shard
	// of rank stage % P gathers the partial sums, which spreads the stages over the ranks. That shard's own partial
	// sum is its argmax, followed by the argmax of each shard it gathers for.
	std::vector<int> shards_gathered_by(int gathering_shard) const;  // ascending; empty: it gathers for none
};

// The target layout: 320 shards, 640 nodes. The default of the simulator and of the survival odds.
struct TargetLayout {
	static constexpr int G = 20, P = 16, replication = 2, extra_nodes = 0, shards_per_node = 32;
};

// Cuts the S home shards into ceil(S / shards_per_node) blocks of consecutive shards, as even as possible. Block b is
// [starts[b], starts[b + 1]), so there is one more entry than there are blocks.
std::vector<int> block_starts(int S, int shards_per_node);

// Node n's home is shard n mod S, and the node stores its home's whole block (block_starts). So two nodes store the
// same shards or none in common, and fewer combinations of failures take every copy of a shard than if each node stored
// its home and the shards after it. Throws std::invalid_argument if a node would store more than 32 shards or the
// layout has more than max_shards.
Layout make_block_layout(int G, int P, int N, int shards_per_node);

}  // namespace protocol
