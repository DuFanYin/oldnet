// Tests of a model's data as text (planning/model_data.h): it is read back as it was written, and a text with a line
// missing, repeated or wrong is refused, with that line.
#include <string>

#include "planning/model_data.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace planning;

// Data in which the numbers differ from each other. It has two graph tables. The second has two shapes of decode steps,
// with two numbers of QSA blocks and one.
static ModelData full()
{
	ModelData data = make_made_up_data(3, 5);
	data.S = 6;
	data.n_ctx = 64;
	data.tokens = 8;
	uint64_t next_number = 1000;
	for (uint64_t *number : { &data.partial_sum_bytes_per_token, &data.max_sum_bytes_per_token,
		     &data.sums_bytes_per_token, &data.ple_sum_bytes_per_token, &data.max_partial_sum_bytes_per_token,
		     &data.stage_output_bytes_per_token, &data.handoff_bytes_per_token, &data.embd_bytes_per_token,
		     &data.graph_meta, &data.head_graph, &data.rows_embd, &data.rows_ple, &data.rows_raw_embd,
		     &data.rows_raw_ple, &data.rows_ids_embd, &data.rows_ids_ple, &data.embd_table, &data.ple_table })
		*number = next_number += 7;
	data.embd_table = 12052854272ull;  // more than 32 bits hold
	data.allreduces_layer = 5;
	data.ple_layers = { 1, 2 };
	data.layer[2].attention = true;
	data.layer[2].kv_saved = 0;
	data.layer[2].kv_saved_position = 1344;
	data.layer[0].experts = 3;
	data.layer[1].load_gather = 9;
	data.layer[1].allreduces = { { 512, 32 }, { 0, 8192 }, { 16, 0 } };
	data.head_mix.allreduces = { { 1, 2 } };
	GraphTable second_table = data.graphs[0];
	second_table.carry = 77;
	StepGraphs other = second_table.by_step_kind[1][0][0];
	other.layer[1].rest.add_graph(900, 90);
	other.last[1].add_graph(31, 13);
	second_table.by_step_kind[1] = { { second_table.by_step_kind[1][0][0], other }, { other } };
	data.graphs.push_back(second_table);
	return data;
}

// The text without the line that begins with `key`, and with that line twice.
static std::string without(const std::string &text, const std::string &key)
{
	const size_t begin = text.find("\n" + key + " ") + 1, end = text.find('\n', begin) + 1;
	return text.substr(0, begin) + text.substr(end);
}
static std::string twice(const std::string &text, const std::string &key)
{
	const size_t begin = text.find("\n" + key + " ") + 1, end = text.find('\n', begin) + 1;
	return text.substr(0, end) + text.substr(begin);
}

TEST(model_data_reads_back_its_own_text_and_refuses_a_faulty_one)
{
	const ModelData data = full();
	const std::string text = model_data_text(data);
	CHECK(model_data_of(text) == data);
	CHECK(model_data_of(model_data_text(make_made_up_data(9, 2))) == make_made_up_data(9, 2));
	// one changed number gives other data, so the comparison covers every item
	ModelData changed = data;
	changed.graphs[1].by_step_kind[1][0][1].layer[2].open_inner.max_scratch++;
	CHECK(!(model_data_of(model_data_text(changed)) == data) && model_data_of(model_data_text(changed)) == changed);
	changed = data;
	changed.layer[1].allreduces[2].own++;
	CHECK(!(model_data_of(model_data_text(changed)) == data));
	// comments and empty lines are skipped
	CHECK(model_data_of("# a model's data\n\n" + text + "   # the end\n") == data);
	// a line missing, whichever it is, is refused
	for (const char *key : { "P", "tokens", "embd_table", "ple_layers", "head_mix", "layers", "layer 1",
		     "graph_tables", "graph_table 1", "shape 1 1 0", "step 1 1 0 1", "graphs 1 1 0 1 2" })
		CHECK_THROWS(model_data_of(without(text, key)), std::invalid_argument);
	// So is a repeated line, a word that is no number, an unknown key, an index out of range, and a wrong count of
	// numbers.
	CHECK_THROWS(model_data_of(twice(text, "sum_token")), std::invalid_argument);
	CHECK_THROWS(model_data_of(twice(text, "layer 2")), std::invalid_argument);
	CHECK_THROWS(model_data_of(text + "rows_embd x\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(text + "speeds 1\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of("layers 3000000000\n"), std::invalid_argument);  // more than an int counts
	CHECK_THROWS(model_data_of(text + "layer 3 1 1 1 1 1 1 0 0 0\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(text + "graphs 0 0 0 1 0 1 1 1 1 1 1 1 1 1\n"), std::invalid_argument);
	CHECK_THROWS(
		model_data_of(without(text, "head_rows") + "head_rows 1 2 3 4 5 6 0 7 8 9\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(without(text, "n_ctx") + "n_ctx 64 1\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(without(text, "n_ctx") + "n_ctx -64\n"), std::invalid_argument);
	// the message gives the text's name and the line
	try {
		(void)model_data_of(text + "speeds 1\n", "qwen.txt");
		CHECK(false);
	} catch (const std::invalid_argument &e) {
		const std::string message = e.what();
		CHECK(message.find("qwen.txt:") == 0 && message.find("speeds 1") != std::string::npos);
	}
	CHECK_THROWS(read_model_data("/nonexistent/a-models-data"), std::invalid_argument);
}
