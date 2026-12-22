// What the planning takes of a model: one data, numbers alone. Of the model's layers split over P nodes a stage of S
// shards in all, a KV cache of n_ctx positions and steps of `tokens` tokens at most: what one node holds of each layer
// and of the head (the most of the P ranks; of the head's rows, of the S shards), a token's bytes of each kind of value,
// the all-reduces a layer's step waits at, and a step's graphs as measured. A real node makes it of its model
// (model/costs/layer_costs.h); a simulation reads it of a file (model_data_text writes one, read_model_data reads
// it). Nothing of the device or the network is in it: the planning takes those of their own profiles
// (planning/speeds.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace planning {

// Graphs as the budget counts them: what they take kept (their metadata and buffer, as the graph cache counts a kept
// graph), summed; the largest of those; the largest buffer the scratch takes for one of them (its allocator places
// every graph, kept or not, and its buffer grows to the largest it has placed)
struct GraphTotals {
	uint64_t kept = 0, kept_most = 0, scratch_most = 0;
	void add(const GraphTotals &o)
	{
		kept += o.kept;
		kept_most = std::max(kept_most, o.kept_most);
		scratch_most = std::max(scratch_most, o.scratch_most);
	}
	void graph(uint64_t kept_bytes, uint64_t scratch_buffer) { add({ kept_bytes, kept_bytes, scratch_buffer }); }
	bool operator==(const GraphTotals &) const = default;
};

// A layer's graphs: the one that opens it as a stage's first layer (its input the token's embedding on layer 0, else the
// stage before's) and as another (the layer before's combine), and the rest
struct LayerGraphs {
	GraphTotals open_first, open_inner, rest;
	bool operator==(const LayerGraphs &) const = default;
};

// A step's graphs of one shape completing one count of QSA blocks: by layer, and the last graph without and with the
// head's input (a stage but the last never has it)
struct StepGraphs {
	std::vector<LayerGraphs> layer;
	GraphTotals last[2];
	bool operator==(const StepGraphs &) const = default;
};

// A node's graphs, of P nodes a layer and one rank's share
struct GraphTable {
	// [kind][shape][QSA blocks]: of a kind (0 a prompt's chunk, 1 a decode step), the shapes of its steps at the longest
	// context, each with the counts of blocks they complete, in rising order
	std::vector<std::vector<StepGraphs>> split[2];
	uint64_t carry = 0;	// what a step that keeps no graphs carries between them, its buffer
	bool operator==(const GraphTable &) const = default;
};

struct ModelData {
	// An all-reduce a step waits at: a token's bytes of a node's partial sum, its own part and what is added
	struct Allreduce {
		uint64_t own = 0, added = 0;
		bool operator==(const Allreduce &) const = default;
	};
	struct Item {
		uint64_t held = 0;	// weights in the node's memory
		uint64_t experts = 0;	// ... of which the routed experts
		uint64_t read = 0;	// bytes a token reads of them: all but the routed experts, and a node's share of a
					// token's experts, on average
		uint64_t kv_cache = 0;	// a request's KV cache, of the context the data is for
		bool attention = false;	// an attention layer (not recurrent): its graphs differ with the cells it reads
		// the all-reduces a step of it waits at, in the step's order (none with P = 1: a partial sum is the value)
		std::vector<Allreduce> allreduces;
		uint64_t load_read = 0, load_gather = 0;	// the largest load buffers of its tensors: read into, gathered in
		bool operator==(const Item &) const = default;
	};
	int P = 1, S = 1, n_ctx = 0;
	int tokens = 1;			// a step's most (a prompt's chunk)
	uint64_t sum_token = 0;		// the values a node sends: the mixer's or the experts' partial sum a token
	uint64_t sum_most_token = 0;	// ... a layer's largest all-reduce's value
	uint64_t sums_token = 0;	// ... a layer's all-reduces' values together (but the PLE layer's own)
	int allreduces_layer = 0;	// ... and how many they are
	uint64_t ple_sum_token = 0;	// ... the PLE layer's own all-reduce's value, on its stage
	uint64_t partial_most_token = 0;	// ... a layer's largest partial sum
	uint64_t hand_token = 0;	// ... what a stage hands on a token
	uint64_t handoff_token = 0;	// ... a partial sum of the handoff, and its sum, a token (none with P = 1)
	uint64_t embd_token = 0;	// a token's embedding
	uint64_t graph_meta = 0;	// the metadata of a graph as it is built (the step's scratch)
	// a step's graphs, measured: a table for each group of ranks alike; and the graph of a node's rows of the head,
	// kept beside them (the most rows of the S shards')
	std::vector<GraphTable> graphs;
	uint64_t head_graph = 0;
	uint64_t rows_embd = 0, rows_ple = 0;	// a step's table rows a token, as read and as floats
	uint64_t rows_raw_embd = 0, rows_raw_ple = 0;	// ... as read alone (one buffer for both tables)
	uint64_t rows_ids_embd = 0, rows_ids_ple = 0;	// ... their ids (the next chunk's, read ahead with its rows)
	std::vector<Item> layer;	// by layer
	Item head_rows;			// a node's rows of the head, on every stage
	Item head_mix;			// the head's mix, on the last stage
	std::vector<int64_t> ple_layers;
	uint64_t embd_table = 0, ple_table = 0;	// the tables' bytes: in the storage of the nodes with layer 0, the PLE layer
	int n_layer() const { return (int)layer.size(); }
	bool operator==(const ModelData &) const = default;
};

// The data as text, an item a line: its key, its indexes if it is one of several, its numbers; "#" begins a comment.
// The numbers that stand alone by their names; "ple_layers L.."; "head_rows ITEM", "head_mix ITEM"; "layers N", then
// "layer IL ITEM" for each (ITEM: held experts read kv_cache attention load_read load_gather, then its all-reduces'
// own and added); "graph_tables N", then for each "graph_table T carry SHAPES0 SHAPES1", for each of its shapes of
// kind K "shape T K S COUNTS", for each of a shape's counts "step T K S V" with the last graph's totals without and
// with the head, and for each layer "graphs T K S V IL" with its totals as a stage's first, as another, and the rest
// (a GraphTotals: kept kept_most scratch_most).
std::string model_data_text(const ModelData &m);
// The data of such a text (name: what it is called where a line is refused). Every item once, and all of them: a
// line that is no item of it, one out of what the lines before it say, one said twice, or one missing throws
// std::invalid_argument, which says the line.
ModelData model_data_of(const std::string &text, const std::string &name = "a model's data");
ModelData read_model_data(const std::string &path);	// ... of a file

}	// namespace planning
