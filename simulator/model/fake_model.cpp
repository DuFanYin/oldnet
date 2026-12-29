#include "simulator/model/fake_model.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <variant>

#include "common/indexed_vector.h"
#include "common/parse_number.h"

namespace simulator {

namespace {

// ---- setting a field of the model from a profile's text (false: not a valid value)

template <class Number> bool set_field(Number &field, const std::string &text)
{
	const std::optional<Number> number = common::parse_number<Number>(text);
	if (number)
		field = *number;
	return number.has_value();
}

// Numbers by stage, with commas between them.
bool set_field(common::IndexedVector<double> &field, const std::string &text)
{
	field.clear();
	for (size_t begin = 0; begin <= text.size();) {
		const size_t end = std::min(text.find(',', begin), text.size());
		const std::optional<double> number = common::parse_number<double>(text.substr(begin, end - begin));
		if (!number)
			return false;
		field.push_back(*number);
		begin = end + 1;
	}
	return true;
}

using Field = std::variant<double *, size_t *, int *, common::IndexedVector<double> *>;

std::map<std::string, Field> fields_by_key(FakeModel &model)
{
	return {
		{ "step_ms", &model.step_ms },
		{ "stage_ms", &model.stage_read_ms },
		{ "stage_ops_ms", &model.stage_ops_ms },
		{ "stage_token_ms", &model.stage_token_ms },
		{ "stage_tail_ms", &model.stage_after_output_ms },
		{ "head_ms", &model.head_ms },
		{ "allreduces", &model.allreduce_count },
		{ "hidden_bytes", &model.output_bytes_per_token },
		{ "handed_bytes", &model.output_bytes_per_token_with_handoff },
		{ "partial_bytes", &model.partial_sum_bytes_per_token },
		{ "own_bytes", &model.own_bytes_per_token },
		{ "head_in_bytes", &model.head_input_bytes_per_token },
		{ "vocab", &model.vocab_size },
		{ "shard_mb", &model.shard_mb },
		{ "tables_mb", &model.tables_mb },
		{ "rows_embd", &model.embd_rows_per_token },
		{ "rows_ple", &model.ple_rows_per_token },
		{ "rows_history", &model.row_history_tokens },
		{ "row_embd_bytes", &model.embd_row_bytes },
		{ "row_ple_bytes", &model.ple_row_bytes },
		{ "mem_base", &model.base_memory_mib },
		{ "mem_tok_kb", &model.memory_per_token_kib },
		{ "graph_mb", &model.compute_graph_mib },
		{ "kv_cache_kb", &model.kv_cache_kib },
		{ "snapshot_bytes", &model.stage_snapshot_bytes },
		{ "snapshot_position_bytes", &model.stage_snapshot_position_bytes },
		{ "snapshot_copy_gb_s", &model.snapshot_copy_gb_s },
		{ "work_message", &model.input_instructions.message },
		{ "work_tick", &model.input_instructions.tick },
		{ "work_call", &model.input_instructions.answer },
		{ "work_piece_in", &model.input_instructions.piece },
		{ "work_bulk_in", &model.input_instructions.bulk_piece },
		{ "work_bulk_out", &model.input_instructions.sent_piece },
		{ "work_noted", &model.input_instructions.noted_answer },
	};
}

// "allreduce STAGE OWN ADDED": the next all-reduce of a stage.
bool add_allreduce(FakeModel &model, const std::vector<std::string> &values)
{
	if (values.size() != 3)
		return false;
	const std::optional<int> stage = common::parse_number<int>(values[0]);
	const std::optional<size_t> own = common::parse_number<size_t>(values[1]);
	const std::optional<size_t> added = common::parse_number<size_t>(values[2]);
	const bool are_numbers = stage && own && added;
	if (!are_numbers || !model.stage_allreduces.has(*stage))
		return false;
	model.stage_allreduces[*stage].push_back({ .own = *own, .added = *added });
	return true;
}

// False: not a key of the model with a valid value.
bool read_line(FakeModel &model, const std::map<std::string, Field> &fields, const std::string &key,
	const std::vector<std::string> &values)
{
	if (key == "allreduce")
		return add_allreduce(model, values);
	if (values.size() != 1)
		return false;
	if (key == "stages") {
		const std::optional<int> count = common::parse_number<int>(values[0]);
		if (!count || *count < 0)
			return false;
		model.stage_allreduces.assign(*count, {});
		return true;
	}
	const auto found = fields.find(key);
	return found != fields.end() &&
		std::visit([&](auto *field) { return set_field(*field, values[0]); }, found->second);
}

}  // namespace

void read_model_profile(FakeModel &model, const std::string &path)
{
	std::ifstream file(path);
	if (!file)
		throw std::invalid_argument(std::format("--profile {}: cannot read it", path));
	const std::map<std::string, Field> fields = fields_by_key(model);
	std::string line;
	for (int line_number = 1; std::getline(file, line); line_number++) {
		std::istringstream words(line.substr(0, line.find('#')));
		std::string key;
		if (!(words >> key))
			continue;
		std::vector<std::string> values;
		for (std::string value; words >> value;)
			values.push_back(value);
		if (!read_line(model, fields, key, values))
			throw std::invalid_argument(
				std::format("--profile {}:{}: not a key of the made-up model and its value "
					    "(an all-reduce: after stages)",
					path, line_number));
	}
}

}  // namespace simulator
