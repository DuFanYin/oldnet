// Tests of a model's data as a file (planning/model_data.h): what is written is read back the same, and a text that is
// not all of a data, each item once, is refused with its line.
#include <string>

#include "planning/model_data.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace planning;

// a data whose every number is another: two tables of graphs, the second's decode steps of two shapes, of two counts and
// one
static ModelData full()
{
	ModelData m = made_up(3, 5);
	m.S = 6;
	m.n_ctx = 64;
	m.tokens = 8;
	uint64_t x = 1000;
	for (uint64_t *p : { &m.sum_token, &m.sum_most_token, &m.sums_token, &m.ple_sum_token, &m.partial_most_token, &m.hand_token,
			     &m.handoff_token, &m.embd_token, &m.graph_meta, &m.head_graph, &m.rows_embd, &m.rows_ple, &m.rows_raw_embd,
			     &m.rows_raw_ple, &m.rows_ids_embd, &m.rows_ids_ple, &m.embd_table, &m.ple_table })
		*p = x += 7;
	m.embd_table = 12052854272ull;	// larger than 32 bits hold
	m.allreduces_layer = 5;
	m.ple_layers = { 1, 2 };
	m.layer[2].attention = true;
	m.layer[0].experts = 3;
	m.layer[1].load_gather = 9;
	m.layer[1].allreduces = { { 512, 32 }, { 0, 8192 }, { 16, 0 } };
	m.head_mix.allreduces = { { 1, 2 } };
	GraphTable u = m.graphs[0];
	u.carry = 77;
	StepGraphs other = u.split[1][0][0];
	other.layer[1].rest.graph(900, 90);
	other.last[1].graph(31, 13);
	u.split[1] = { { u.split[1][0][0], other }, { other } };
	m.graphs.push_back(u);
	return m;
}

// the text without its line that begins with `key`, and with that line twice
static std::string without(const std::string &text, const std::string &key)
{
	const size_t a = text.find("\n" + key + " ") + 1, b = text.find('\n', a) + 1;
	return text.substr(0, a) + text.substr(b);
}
static std::string twice(const std::string &text, const std::string &key)
{
	const size_t a = text.find("\n" + key + " ") + 1, b = text.find('\n', a) + 1;
	return text.substr(0, b) + text.substr(a);
}

TEST(model_data_text)
{
	const ModelData m = full();
	const std::string text = model_data_text(m);
	CHECK(model_data_of(text) == m);
	CHECK(model_data_of(model_data_text(made_up(9, 2))) == made_up(9, 2));
	// one number other: another data (the comparison sees every item)
	ModelData n = m;
	n.graphs[1].split[1][0][1].layer[2].open_inner.scratch_most++;
	CHECK(!(model_data_of(model_data_text(n)) == m) && model_data_of(model_data_text(n)) == n);
	n = m;
	n.layer[1].allreduces[2].own++;
	CHECK(!(model_data_of(model_data_text(n)) == m));
	// comments and empty lines are no items
	CHECK(model_data_of("# a model's data\n\n" + text + "   # the end\n") == m);
	// a line missing, of each kind: refused, whichever it is
	for (const char *key : { "P", "tokens", "embd_table", "ple_layers", "head_mix", "layers", "layer 1", "graph_tables", "graph_table 1",
				 "shape 1 1 0", "step 1 1 0 1", "graphs 1 1 0 1 2" })
		CHECK_THROWS(model_data_of(without(text, key)), std::invalid_argument);
	// ... said twice; not a number; no item; an index out of what the lines before it say; a number too many
	CHECK_THROWS(model_data_of(twice(text, "sum_token")), std::invalid_argument);
	CHECK_THROWS(model_data_of(twice(text, "layer 2")), std::invalid_argument);
	CHECK_THROWS(model_data_of(text + "rows_embd x\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(text + "speeds 1\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(text + "layer 3 1 1 1 1 0 0 0\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(text + "graphs 0 0 0 1 0 1 1 1 1 1 1 1 1 1\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(without(text, "head_rows") + "head_rows 1 2 3 4 0 5 6 7\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(without(text, "n_ctx") + "n_ctx 64 1\n"), std::invalid_argument);
	CHECK_THROWS(model_data_of(without(text, "n_ctx") + "n_ctx -64\n"), std::invalid_argument);
	// what refuses says the text's name and the line
	try {
		model_data_of(text + "speeds 1\n", "qwen.txt");
		CHECK(false);
	} catch (const std::invalid_argument &e) {
		const std::string why = e.what();
		CHECK(why.find("qwen.txt:") == 0 && why.find("speeds 1") != std::string::npos);
	}
	CHECK_THROWS(read_model_data("/nonexistent/a-models-data"), std::invalid_argument);
}
