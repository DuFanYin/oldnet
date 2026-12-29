#include "protocol/base/layout.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "protocol/base/memory.h"

namespace protocol {

// ---- a storage's report

bool StorageDiff::has_extra(int32_t shard) const
{
	const size_t byte = static_cast<size_t>(shard) / 8;
	return shard >= 0 && byte < extra_weights.size() && (extra_weights[byte] >> (shard % 8) & 1);
}

void StorageDiff::add_extra(int32_t shard)
{
	const size_t byte = static_cast<size_t>(shard) / 8;
	extra_weights.resize(std::max(extra_weights.size(), byte + 1));
	extra_weights[byte] |= static_cast<uint8_t>(1u << (shard % 8));
}

std::vector<int32_t> StorageDiff::extra_shards() const
{
	std::vector<int32_t> shards;
	for (int32_t shard = 0; shard < static_cast<int32_t>(8 * extra_weights.size()); shard++)
		if (has_extra(shard))
			shards.push_back(shard);
	return shards;
}

// ---- what the layout assigns a node to store

const std::set<int32_t> &Layout::assigned_shards(int32_t node) const
{
	static const std::set<int32_t> none;
	return node >= 0 && node < assigned_shards_by_node.size() ? assigned_shards_by_node[node] : none;
}

bool Layout::assigns_tables(int32_t node, int32_t tables_stage) const
{
	if (!reads_tables(tables_stage))
		return false;
	const std::set<int32_t> &assigned = assigned_shards(node);
	return std::any_of(
		assigned.begin(), assigned.end(), [&](int32_t shard) { return stage(shard) == tables_stage; });
}

std::set<int32_t> Layout::assigned_tables(int32_t node) const
{
	std::set<int32_t> stages;
	for (int32_t stage : table_stages)
		if (assigns_tables(node, stage))
			stages.insert(stage);
	return stages;
}

uint32_t Layout::table_bit(int32_t node, int32_t stage) const
{
	uint32_t bit = 1;
	for (int32_t table_stage : table_stages)
		if (assigns_tables(node, table_stage)) {
			if (table_stage == stage)
				return bit;
			bit <<= 1;
		}
	return 0;
}

// ---- what a node's storage holds, by its report

bool Layout::stores_weights(int32_t node, const StorageDiff &storage_diff, int32_t shard) const
{
	const std::set<int32_t> &assigned = assigned_shards(node);
	const auto found = assigned.find(shard);
	if (found == assigned.end())
		return storage_diff.has_extra(shard);
	const auto bit = std::distance(assigned.begin(), found);
	return !(storage_diff.missing_weights >> bit & 1);
}

bool Layout::holds_tables(int32_t node, const StorageDiff &storage_diff, int32_t tables_stage) const
{
	const uint32_t bit = table_bit(node, tables_stage);
	return bit && !(storage_diff.missing_tables & bit);
}

StorageDiff Layout::make_storage_diff(
	int32_t node, const std::set<int32_t> &shards, const std::set<int32_t> &tables) const
{
	StorageDiff storage_diff;
	for (int32_t stage : table_stages)
		if (!tables.count(stage))
			storage_diff.missing_tables |= table_bit(node, stage);
	const std::set<int32_t> &assigned = assigned_shards(node);
	uint32_t bit = 1;
	for (int32_t shard : assigned) {
		if (!shards.count(shard))
			storage_diff.missing_weights |= bit;
		bit <<= 1;
	}
	for (int32_t shard : shards)
		if (!assigned.count(shard))
			storage_diff.add_extra(shard);
	return storage_diff;
}

// ---- the head's all-reduce

std::vector<int32_t> Layout::shards_gathered_by(int32_t gathering_shard) const
{
	std::vector<int32_t> gathered_shards;
	if (!is_shard(gathering_shard) || !is_last_stage(gathering_shard))
		return gathered_shards;
	for (int32_t stage = rank(gathering_shard); stage < G - 1; stage += P)
		for (int gathered_rank = 0; gathered_rank < P; gathered_rank++)
			gathered_shards.push_back(shard(stage, gathered_rank));
	return gathered_shards;
}

// ---- a shard's home nodes

// How many of a span's first shards have one node more than the others.
static int32_t count_larger_shards(const Layout &layout, ShardSpan shards)
{
	return std::clamp(layout.N % layout.S - shards.first, 0, shards.count());
}

int32_t Layout::home_node_count(ShardSpan shards) const
{
	return shards.count() * (N / S) + count_larger_shards(*this, shards);
}

int32_t Layout::home_node_in(ShardSpan shards, int32_t index) const
{
	const int32_t per_shard = N / S;
	const int32_t larger_shards = count_larger_shards(*this, shards);
	const int32_t in_larger_shards = larger_shards * (per_shard + 1);
	if (index < in_larger_shards)
		return home_node(shards.first + index / (per_shard + 1), index % (per_shard + 1));
	index -= in_larger_shards;
	return home_node(shards.first + larger_shards + index / per_shard, index % per_shard);
}

// ---- layouts in blocks

std::vector<int32_t> block_starts(int S, int shards_per_node)
{
	const int per_block = std::max(shards_per_node, 1);
	const int blocks = (S + per_block - 1) / per_block;
	std::vector<int32_t> starts;
	for (int block = 0; block <= blocks; block++)
		starts.push_back(block * S / blocks);
	return starts;
}

Layout make_block_layout(int G, int P, int N, int shards_per_node)
{
	if (shards_per_node > 32)  // StorageDiff::missing_weights has 32 bits
		throw std::invalid_argument(std::format("a storage of {} shards: 32 at most", shards_per_node));
	if (G * P > max_shards)
		throw std::invalid_argument(std::format("{} shards: {} at most", G * P, max_shards));
	if (N > max_nodes)
		throw std::invalid_argument(std::format("{} nodes: {} at most", N, max_nodes));
	Layout layout;
	layout.G = G;
	layout.P = P;
	layout.S = G * P;
	layout.N = N;
	layout.shards_per_node = shards_per_node;
	layout.assigned_shards_by_node.resize(N);
	layout.assigned_nodes_by_shard.resize(layout.S);

	const std::vector<int32_t> starts = block_starts(layout.S, shards_per_node);
	std::vector<size_t> block_of(static_cast<size_t>(layout.S));
	for (size_t block = 0; block + 1 < starts.size(); block++)
		for (int32_t home = starts[block]; home < starts[block + 1]; home++)
			block_of[static_cast<size_t>(home)] = block;
	for (int32_t node = 0; node < N; node++) {
		const size_t block = block_of[static_cast<size_t>(layout.home_shard(node))];
		for (int32_t shard = starts[block]; shard < starts[block + 1]; shard++) {
			layout.assigned_shards_by_node[node].insert(shard);
			layout.assigned_nodes_by_shard[shard].push_back(node);
		}
	}
	return layout;
}

uint64_t Layout::memory_bytes() const
{
	uint64_t bytes = static_cast<uint64_t>(assigned_shards_by_node.size()) * sizeof(std::set<int32_t>) +
		static_cast<uint64_t>(assigned_nodes_by_shard.size()) * sizeof(std::vector<int32_t>);
	for (const std::set<int32_t> &shards : assigned_shards_by_node)
		bytes += shards.size() * tree_entry_bytes<int32_t>;
	for (const std::vector<int32_t> &nodes : assigned_nodes_by_shard)
		bytes += allocated_bytes(growth * nodes.size() * sizeof(int));
	return bytes;
}

}  // namespace protocol
