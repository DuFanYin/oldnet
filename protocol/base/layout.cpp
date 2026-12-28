#include "protocol/base/layout.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "protocol/base/memory.h"

namespace protocol {

// ---- a storage's report

bool StorageDiff::has_extra(int32_t shard) const
{
	const size_t byte = (size_t)shard / 8;
	return shard >= 0 && byte < extra_weights.size() && (extra_weights[byte] >> (shard % 8) & 1);
}

void StorageDiff::add_extra(int32_t shard)
{
	const size_t byte = (size_t)shard / 8;
	extra_weights.resize(std::max(extra_weights.size(), byte + 1));
	extra_weights[byte] |= (uint8_t)(1u << (shard % 8));
}

std::vector<int32_t> StorageDiff::extra_shards() const
{
	std::vector<int32_t> shards;
	for (int32_t shard = 0; shard < (int32_t)(8 * extra_weights.size()); shard++)
		if (has_extra(shard))
			shards.push_back(shard);
	return shards;
}

// ---- what the layout assigns a node to store

const std::set<int> &Layout::assigned_shards(int node) const
{
	static const std::set<int> none;
	return node >= 0 && node < (int)assigned_shards_by_node.size() ? assigned_shards_by_node[(size_t)node] : none;
}

bool Layout::assigns_tables(int node, int tables_stage) const
{
	if (!reads_tables(tables_stage))
		return false;
	const std::set<int> &assigned = assigned_shards(node);
	return std::any_of(assigned.begin(), assigned.end(), [&](int shard) { return stage(shard) == tables_stage; });
}

std::set<int> Layout::assigned_tables(int node) const
{
	std::set<int> stages;
	for (int stage : table_stages)
		if (assigns_tables(node, stage))
			stages.insert(stage);
	return stages;
}

uint32_t Layout::table_bit(int node, int stage) const
{
	uint32_t bit = 1;
	for (int table_stage : table_stages)
		if (assigns_tables(node, table_stage)) {
			if (table_stage == stage)
				return bit;
			bit <<= 1;
		}
	return 0;
}

// ---- what a node's storage holds, by its report

bool Layout::stores_weights(int node, const StorageDiff &storage_diff, int shard) const
{
	const std::set<int> &assigned = assigned_shards(node);
	const auto found = assigned.find(shard);
	if (found == assigned.end())
		return storage_diff.has_extra(shard);
	const auto bit = std::distance(assigned.begin(), found);
	return !(storage_diff.missing_weights >> bit & 1);
}

bool Layout::holds_tables(int node, const StorageDiff &storage_diff, int tables_stage) const
{
	const uint32_t bit = table_bit(node, tables_stage);
	return bit && !(storage_diff.missing_tables & bit);
}

StorageDiff Layout::make_storage_diff(int node, const std::set<int32_t> &shards, const std::set<int32_t> &tables) const
{
	StorageDiff storage_diff;
	for (int stage : table_stages)
		if (!tables.count(stage))
			storage_diff.missing_tables |= table_bit(node, stage);
	const std::set<int> &assigned = assigned_shards(node);
	uint32_t bit = 1;
	for (int shard : assigned) {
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

std::vector<int> Layout::shards_gathered_by(int gathering_shard) const
{
	std::vector<int> gathered_shards;
	if (!is_shard(gathering_shard) || !is_last_stage(gathering_shard))
		return gathered_shards;
	for (int stage = rank(gathering_shard); stage < G - 1; stage += P)
		for (int gathered_rank = 0; gathered_rank < P; gathered_rank++)
			gathered_shards.push_back(shard(stage, gathered_rank));
	return gathered_shards;
}

// ---- layouts in blocks

std::vector<int> block_starts(int S, int shards_per_node)
{
	const int per_block = std::max(shards_per_node, 1);
	const int blocks = (S + per_block - 1) / per_block;
	std::vector<int> starts;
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
	Layout layout;
	layout.G = G;
	layout.P = P;
	layout.S = G * P;
	layout.N = N;
	layout.shards_per_node = shards_per_node;
	layout.assigned_shards_by_node.resize((size_t)N);
	layout.assigned_nodes_by_shard.resize((size_t)layout.S);

	const std::vector<int> starts = block_starts(layout.S, shards_per_node);
	std::vector<size_t> block_of((size_t)layout.S);
	for (size_t block = 0; block + 1 < starts.size(); block++)
		for (int home = starts[block]; home < starts[block + 1]; home++)
			block_of[(size_t)home] = block;
	for (int node = 0; node < N; node++) {
		const size_t block = block_of[(size_t)layout.home_shard(node)];
		for (int shard = starts[block]; shard < starts[block + 1]; shard++) {
			layout.assigned_shards_by_node[(size_t)node].insert(shard);
			layout.assigned_nodes_by_shard[(size_t)shard].push_back(node);
		}
	}
	return layout;
}

uint64_t Layout::memory_bytes() const
{
	uint64_t bytes = assigned_shards_by_node.size() * sizeof(std::set<int>) +
		assigned_nodes_by_shard.size() * sizeof(std::vector<int>);
	for (const std::set<int> &shards : assigned_shards_by_node)
		bytes += shards.size() * tree_entry_bytes<int>;
	for (const std::vector<int> &nodes : assigned_nodes_by_shard)
		bytes += allocated_bytes(growth * nodes.size() * sizeof(int));
	return bytes;
}

}  // namespace protocol
