#include "model/model.h"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace model {

static void check_architecture(const GgufModel &gguf, const std::string &of)
{
	if (gguf.arch != "qwen4exp")
		throw std::runtime_error(std::format("{}architecture {}, expected qwen4exp", of, gguf.arch));
}

void Model::open(const std::string &path, const ShardSpec &spec)
{
	GgufModel gguf;
	gguf.open(path);
	check_architecture(gguf, path + ": ");
	hp.load(gguf);
	shard_ = model_shard(hp, spec);
	index = std::move(gguf.index);
}

bool Model::load_weights(const std::function<bool()> &stop)
{
	if (!w.load(index, shard_tensors(hp, shard_, index), hp.n_used, stop))
		return false;
	wire(index);
	return true;
}

void Model::load(const std::string &path, const ShardSpec &spec)
{
	open(path, spec);
	w.load(index, shard_tensors(hp, shard_, index), hp.n_used);
	wire(index);
}

void Model::describe(const GgufModel &src, const ShardSpec &spec)
{
	check_architecture(src, "");
	hp.load(src);
	shard_ = model_shard(hp, spec);
	w.describe(src.index, shard_tensors(hp, shard_, src.index), hp.n_used);
	wire(src.index);
}

// A layer's tensors by the table's rows: each that the layer has, in its field.
void Model::wire(const TensorIndex &src)
{
	if (shard_.has_embd)
		tables[tab_embd] = table_info(src, tab_embd);
	if (std::ranges::any_of(
		    hp.ple_layers, [&](int64_t layer) { return layer >= shard_.first && layer <= shard_.last; }))
		tables[tab_ple] = table_info(src, tab_ple);
	if (shard_.has_head_mix) {
		out_norm = w.get(head_mix_norm_name);
		out_down = w.get(head_mix_down_name);
		out_up = w.get(head_mix_up_name);
	}
	if (shard_.has_head)
		output = w.get(head_rows_name);
	L.assign(hp.n_layer, LayerWeights{});
	for (int il = shard_.first; il <= shard_.last; il++)
		for (const LayerTensor &row : layer_tensors()) {
			if (!hp.has(il, row.layers))
				continue;
			const std::string name = layer_tensor_name(il, row);
			L[il].*row.field = row.may_be_absent ? w.find(name) : w.get(name);
		}
}

}  // namespace model
