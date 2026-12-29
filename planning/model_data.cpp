#include "planning/model_data.h"

#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "common/numbers.h"
#include "common/parse_number.h"

namespace planning {

namespace {

// The numbers that stand alone, with their names in the text. Writing and reading both go by these lists.
struct Int {
	const char *name;
	int ModelData::*member;
};
struct Bytes {
	const char *name;
	uint64_t ModelData::*member;
};
constexpr Int ints[] = { { "P", &ModelData::P }, { "S", &ModelData::S }, { "n_ctx", &ModelData::n_ctx },
	{ "tokens", &ModelData::tokens }, { "allreduces_layer", &ModelData::allreduces_layer } };
constexpr Bytes bytes[] = {
	{ "sum_token", &ModelData::partial_sum_bytes_per_token },
	{ "sum_most_token", &ModelData::max_sum_bytes_per_token },
	{ "sums_token", &ModelData::sums_bytes_per_token },
	{ "ple_sum_token", &ModelData::ple_sum_bytes_per_token },
	{ "partial_most_token", &ModelData::max_partial_sum_bytes_per_token },
	{ "hand_token", &ModelData::stage_output_bytes_per_token },
	{ "handoff_token", &ModelData::handoff_bytes_per_token },
	{ "embd_token", &ModelData::embd_bytes_per_token },
	{ "graph_meta", &ModelData::graph_meta },
	{ "head_graph", &ModelData::head_graph },
	{ "rows_embd", &ModelData::rows_embd },
	{ "rows_ple", &ModelData::rows_ple },
	{ "rows_raw_embd", &ModelData::rows_raw_embd },
	{ "rows_raw_ple", &ModelData::rows_raw_ple },
	{ "rows_ids_embd", &ModelData::rows_ids_embd },
	{ "rows_ids_ple", &ModelData::rows_ids_ple },
	{ "embd_table", &ModelData::embd_table },
	{ "ple_table", &ModelData::ple_table },
};

// ITEM in model_data_text
std::string item_text(const ModelData::Item &item)
{
	std::string text = std::format("{} {} {} {} {} {} {:d} {} {}", item.weights, item.experts, item.read,
		item.kv_cache, item.kv_saved, item.kv_saved_position, item.attention, item.load_read, item.load_gather);
	for (const protocol::AllreduceBytes &allreduce : item.allreduces)
		text += std::format(" {} {}", allreduce.own, allreduce.added);
	return text;
}

std::string totals_text(const GraphTotals &totals)
{
	return std::format("{} {} {}", totals.kept, totals.max_kept, totals.max_scratch);
}

// Reads the rest of a line as whole numbers, none below 0. False: something in it is not one.
bool numbers(std::istringstream &in, std::vector<uint64_t> &values)
{
	values.clear();
	for (std::string word; in >> word;) {
		const std::optional<uint64_t> value = common::parse_number<uint64_t>(word);
		if (!value)
			return false;
		values.push_back(*value);
	}
	return true;
}

bool item_of(const std::vector<uint64_t> &values, size_t start, ModelData::Item &item)
{
	if (values.size() < start + 9 || (values.size() - start - 9) % 2 || values[start + 6] > 1)
		return false;
	item.weights = values[start];
	item.experts = values[start + 1];
	item.read = values[start + 2];
	item.kv_cache = values[start + 3];
	item.kv_saved = values[start + 4];
	item.kv_saved_position = values[start + 5];
	item.attention = values[start + 6] != 0;
	item.load_read = values[start + 7];
	item.load_gather = values[start + 8];
	item.allreduces.clear();
	for (size_t i = start + 9; i < values.size(); i += 2)
		item.allreduces.push_back({ values[i], values[i + 1] });
	return true;
}

GraphTotals totals_of(const std::vector<uint64_t> &values, size_t start)
{
	return GraphTotals{ values[start], values[start + 1], values[start + 2] };
}

}  // namespace

std::string model_data_text(const ModelData &data)
{
	std::string text;
	for (const Int &field : ints)
		text += std::format("{} {}\n", field.name, data.*field.member);
	for (const Bytes &field : bytes)
		text += std::format("{} {}\n", field.name, data.*field.member);
	text += "ple_layers";
	for (int64_t layer : data.ple_layers)
		text += std::format(" {}", layer);
	text += std::format("\nhead_rows {}\nhead_mix {}\n", item_text(data.head_rows), item_text(data.head_mix));
	text += std::format("layers {}\n", data.layer.size());
	for (int layer = 0; layer < data.n_layer(); layer++)
		text += std::format("layer {} {}\n", layer, item_text(data.layer[layer]));
	text += std::format("graph_tables {}\n", data.graphs.size());
	for (size_t table = 0; table < data.graphs.size(); table++) {
		const GraphTable &graph_table = data.graphs[table];
		text += std::format("graph_table {} {} {} {}\n", table, graph_table.carry,
			graph_table.by_step_kind[0].size(), graph_table.by_step_kind[1].size());
		for (size_t kind = 0; kind < step_kind_count; kind++)
			for (size_t shape = 0; shape < graph_table.by_step_kind[kind].size(); shape++) {
				text += std::format("shape {} {} {} {}\n", table, kind, shape,
					graph_table.by_step_kind[kind][shape].size());
				for (size_t count = 0; count < graph_table.by_step_kind[kind][shape].size(); count++) {
					const StepGraphs &step = graph_table.by_step_kind[kind][shape][count];
					text += std::format("step {} {} {} {} {} {}\n", table, kind, shape, count,
						totals_text(step.last[0]), totals_text(step.last[1]));
					for (int layer = 0; layer < step.layer.size(); layer++)
						text += std::format("graphs {} {} {} {} {} {} {} {}\n", table, kind,
							shape, count, layer, totals_text(step.layer[layer].open_first),
							totals_text(step.layer[layer].open_inner),
							totals_text(step.layer[layer].rest));
				}
			}
	}
	return text;
}

ModelData model_data_of(const std::string &text, const std::string &name)
{
	ModelData data;
	std::set<std::string> seen;  // the items read so far
	std::istringstream lines(text);
	std::string line;
	std::vector<uint64_t> values;
	int line_number = 0;
	auto refused = [&](const std::string &reason) {
		return std::invalid_argument(std::format("{}:{}: {}: {}", name, line_number, reason, line));
	};
	for (line_number = 1; std::getline(lines, line); line_number++) {
		std::istringstream in(line.substr(0, line.find('#')));
		std::string key;
		if (!(in >> key))
			continue;
		if (!numbers(in, values))
			throw refused("not a number");
		std::string id = key;  // the item: its key and its indexes
		auto index = [&](size_t n) {
			for (size_t i = 0; i < n && i < values.size(); i++)
				id += std::format(" {}", values[i]);
		};
		bool is_item = false;
		if (key == "ple_layers") {
			data.ple_layers.assign(values.begin(), values.end());
			is_item = true;
		} else if (key == "head_rows" || key == "head_mix")
			is_item = item_of(values, 0, key == "head_rows" ? data.head_rows : data.head_mix);
		else if (key == "layers") {
			if ((is_item = values.size() == 1 && std::in_range<int>(values[0])))
				data.layer.assign(common::narrow<int>(values[0]), {});
		} else if (key == "layer") {
			index(1);
			is_item = !values.empty() && std::cmp_less(values[0], data.layer.size()) &&
				item_of(values, 1, data.layer[common::narrow<int>(values[0])]);
		} else if (key == "graph_tables") {
			if ((is_item = values.size() == 1))
				data.graphs.assign(values[0], {});
		} else if (key == "graph_table") {
			index(1);
			if ((is_item = values.size() == 4 && values[0] < data.graphs.size())) {
				data.graphs[values[0]].carry = values[1];
				data.graphs[values[0]].by_step_kind[0].assign(values[2], {});
				data.graphs[values[0]].by_step_kind[1].assign(values[3], {});
			}
		} else if (key == "shape") {
			index(3);
			if ((is_item = values.size() == 4 && values[0] < data.graphs.size() &&
					    values[1] < step_kind_count &&
					    values[2] < data.graphs[values[0]].by_step_kind[values[1]].size()))
				data.graphs[values[0]].by_step_kind[values[1]][values[2]].assign(values[3], {});
		} else if (key == "step" || key == "graphs") {
			index(key == "step" ? 4 : 5);
			StepGraphs *step = values.size() >= 4 && values[0] < data.graphs.size() &&
					values[1] < step_kind_count &&
					values[2] < data.graphs[values[0]].by_step_kind[values[1]].size() &&
					values[3] < data.graphs[values[0]].by_step_kind[values[1]][values[2]].size()
				? &data.graphs[values[0]].by_step_kind[values[1]][values[2]][values[3]]
				: nullptr;
			if (key == "step") {
				if ((is_item = step && values.size() == 10)) {
					step->last[0] = totals_of(values, 4);
					step->last[1] = totals_of(values, 7);
					step->layer.assign(data.layer.size(), {});
				}
			} else if ((is_item = step && values.size() == 14 &&
						   std::cmp_less(values[4], step->layer.size())))
				step->layer[common::narrow<int>(values[4])] = LayerGraphs{ totals_of(values, 5),
					totals_of(values, 8), totals_of(values, 11) };
		} else {
			for (const Int &field : ints)
				if (key == field.name &&
					(is_item = values.size() == 1 && std::in_range<int>(values[0])))
					data.*field.member = common::narrow<int>(values[0]);
			for (const Bytes &field : bytes)
				if (key == field.name && (is_item = values.size() == 1))
					data.*field.member = values[0];
		}
		if (!is_item)
			throw refused("not an item of a model's data, or out of what the lines before it say");
		if (!seen.insert(id).second)
			throw refused("said twice");
	}
	// Every item must have been there.
	auto check_seen = [&](const std::string &id) {
		if (!seen.contains(id))
			throw std::invalid_argument(
				std::format("{}: a model's data without its line \"{}\"", name, id));
	};
	for (const Int &field : ints)
		check_seen(field.name);
	for (const Bytes &field : bytes)
		check_seen(field.name);
	for (const char *key : { "ple_layers", "head_rows", "head_mix", "layers", "graph_tables" })
		check_seen(key);
	for (int layer = 0; layer < data.n_layer(); layer++)
		check_seen(std::format("layer {}", layer));
	for (size_t table = 0; table < data.graphs.size(); table++) {
		check_seen(std::format("graph_table {}", table));
		for (size_t kind = 0; kind < step_kind_count; kind++)
			for (size_t shape = 0; shape < data.graphs[table].by_step_kind[kind].size(); shape++) {
				check_seen(std::format("shape {} {} {}", table, kind, shape));
				for (size_t count = 0; count < data.graphs[table].by_step_kind[kind][shape].size();
					count++) {
					check_seen(std::format("step {} {} {} {}", table, kind, shape, count));
					for (int layer = 0; layer < data.n_layer(); layer++)
						check_seen(std::format(
							"graphs {} {} {} {} {}", table, kind, shape, count, layer));
				}
			}
	}
	return data;
}

ModelData read_model_data(const std::string &path)
{
	std::ifstream file(path);
	if (!file)
		throw std::invalid_argument(std::format("cannot read the model's data {}", path));
	return model_data_of(std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()), path);
}

}  // namespace planning
