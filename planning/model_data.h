// What the planning needs to know of a model, in numbers. They hold for the model's layers split over P nodes a stage,
// S shards in all, a KV cache of n_ctx positions and steps of at most `tokens` tokens: what one node holds of each
// layer and of the output head (the most over the ranks; for the head's rows, over the S shards), the bytes a token
// takes of each kind of value, the all-reduces a layer's step waits at, and the measured sizes of a step's graphs.
//
// A real node makes it from its model (model/costs/layer_costs.h). A simulation reads it from a file (read_model_data;
// model_data_text writes one). It says nothing of the device or the network, which have their own profiles
// (planning/speeds.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "protocol/base/settings.h"

namespace planning {

// The sizes of a set of graphs, in bytes. kept: all of them together, as the graph cache counts a kept graph (metadata
// and buffer). max_kept: the largest of them, kept. max_scratch: the largest buffer that the scratch needs for one of
// them. The scratch places every graph, kept or not, and its buffer grows to the largest.
struct GraphTotals {
	uint64_t kept = 0, max_kept = 0, max_scratch = 0;
	void add(const GraphTotals &other)
	{
		kept += other.kept;
		max_kept = std::max(max_kept, other.max_kept);
		max_scratch = std::max(max_scratch, other.max_scratch);
	}
	void add_graph(uint64_t kept_bytes, uint64_t scratch_buffer)
	{
		add({ kept_bytes, kept_bytes, scratch_buffer });
	}
	bool operator==(const GraphTotals &) const = default;
};

// A layer's graphs. Its first graph depends on where the layer is: open_first if it is the first layer of its stage
// (the input is a token's embedding or the previous stage's output), open_inner if it follows another layer. rest: its
// other graphs.
struct LayerGraphs {
	GraphTotals open_first, open_inner, rest;
	bool operator==(const LayerGraphs &) const = default;
};

// The graphs of a step of one shape that completes a given number of QSA blocks: by layer, and the last graph, without
// the output head's input [0] and with it [1]. Only the last stage has the latter.
struct StepGraphs {
	common::IndexedVector<LayerGraphs> layer;
	GraphTotals last[2];
	bool operator==(const StepGraphs &) const = default;
};

// The two kinds of a request's steps. A chunk of the prompt but the last skips the output head.
enum StepKind : uint8_t { prompt_chunk, decode_step, step_kind_count };

// The graphs of a node, for one group of ranks with equal shares.
struct GraphTable {
	// By kind of step: the shapes that steps of this kind have at the longest context, and for each shape the
	// numbers of QSA blocks a step completes, ascending.
	std::vector<std::vector<StepGraphs>> by_step_kind[step_kind_count];
	uint64_t carry = 0;  // the buffer that carries values between the graphs of a step that keeps none
	bool operator==(const GraphTable &) const = default;
};

struct ModelData {
	struct Item {
		uint64_t weights = 0;  // weights in the node's memory
		uint64_t experts = 0;  // the routed experts among them
		// Bytes of them that a token reads: all but the routed experts, and the node's average share of a
		// token's experts.
		uint64_t read = 0;
		uint64_t kv_cache = 0;  // one request's, for n_ctx positions
		// What a snapshot has of it: at any position, and more for each position (model::saved_bytes).
		uint64_t kv_saved = 0, kv_saved_position = 0;
		bool attention = false;  // not recurrent: its graphs vary with how much of the KV cache they read
		// The all-reduces that a step waits at, in order, by the bytes a token of a node's partial sum. None if
		// P is 1: the partial sum is the value.
		std::vector<protocol::AllreduceBytes> allreduces;
		// The largest load buffers of its tensors: for reading, for gathering.
		uint64_t load_read = 0, load_gather = 0;
		bool operator==(const Item &) const = default;
	};
	int P = 1, S = 1, n_ctx = 0;
	int tokens = 1;  // the most a step has (a prompt's chunk)
	// The values a node sends, in bytes a token.
	uint64_t partial_sum_bytes_per_token = 0;  // the partial sum of the mixer or of the experts
	uint64_t max_sum_bytes_per_token = 0;      // the largest value of a layer's all-reduces
	uint64_t sums_bytes_per_token = 0;         // all values of a layer's all-reduces, without the PLE layer's own
	int allreduces_layer = 0;                  // how many of those a layer has
	uint64_t ple_sum_bytes_per_token = 0;      // the value of the PLE layer's own all-reduce
	uint64_t max_partial_sum_bytes_per_token = 0;  // a layer's largest partial sum
	uint64_t stage_output_bytes_per_token = 0;     // a stage's output
	uint64_t handoff_bytes_per_token = 0;          // a partial sum of the handoff, and its sum (0 if P is 1)
	uint64_t embd_bytes_per_token = 0;             // a token's embedding
	uint64_t graph_meta = 0;                       // the metadata of a graph while it is built (in the scratch)
	// Measured sizes: the graphs, a table for each group of equal ranks; and the graph for a node's rows of the
	// output head, which is kept beside them (the most rows over the S shards).
	std::vector<GraphTable> graphs;
	uint64_t head_graph = 0;
	// The table rows of a step, in bytes a token.
	uint64_t rows_embd = 0, rows_ple = 0;          // as floats
	uint64_t rows_raw_embd = 0, rows_raw_ple = 0;  // as read (one buffer for both tables)
	// Their ids, kept with the next chunk's rows, which are read ahead.
	uint64_t rows_ids_embd = 0, rows_ids_ple = 0;
	common::IndexedVector<Item> layer;
	Item head_rows;  // a node's rows of the output head, on every stage
	Item head_mix;   // the output head's mix, on the last stage
	std::vector<int64_t> ple_layers;
	// The bytes of the tables, in the storage of the nodes with layer 0 and with the PLE layer.
	uint64_t embd_table = 0, ple_table = 0;
	int n_layer() const { return layer.size(); }
	bool operator==(const ModelData &) const = default;
};

// What it changes in a decode step of all the layers to split one family of weights over the nodes of a stage, which
// each hold it whole otherwise.
struct SplitEffect {
	uint64_t saved_bytes = 0;  // what a node reads less
	// The all-reduces that the step waits at, as ModelData::Item has a layer's: with the family whole, and split.
	std::vector<protocol::AllreduceBytes> allreduces_whole, allreduces_split;
};

// The data as text, an item a line: its key, its indexes if there are several of it, its numbers. "#" begins a comment.
//
//   NAME N                                each number that stands alone
//   ple_layers L..
//   head_rows ITEM
//   head_mix ITEM
//   layers N                              then for each layer:
//   layer IL ITEM
//   graph_tables N                        then for each table:
//   graph_table T carry SHAPES0 SHAPES1   then for each of its shapes, of kind K:
//   shape T K S COUNTS                    then for each number of QSA blocks:
//   step T K S V TOTALS TOTALS            (the last graph without and with the head's input) then for each layer:
//   graphs T K S V IL TOTALS TOTALS TOTALS   (open_first, open_inner, rest)
//
//   ITEM: held experts read kv_cache kv_saved kv_saved_position attention load_read load_gather, then own and added
//         of each all-reduce
//   TOTALS: kept max_kept max_scratch
std::string model_data_text(const ModelData &data);
// Reads such a text. Every item must be there once, after the lines that say how many there are. A line that is
// anything else, or one that is missing, throws std::invalid_argument, which quotes the line. name: what the message
// calls the text.
[[nodiscard]] ModelData model_data_of(const std::string &text, const std::string &name = "a model's data");
[[nodiscard]] ModelData read_model_data(const std::string &path);

}  // namespace planning
