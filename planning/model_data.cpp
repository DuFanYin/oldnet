#include "planning/model_data.h"

#include <format>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>

namespace planning {

namespace {

// the data's numbers that stand alone, by the name of each in the text: written and read by this one list
struct Int {
	const char *name;
	int ModelData::*p;
};
struct Bytes {
	const char *name;
	uint64_t ModelData::*p;
};
constexpr Int ints[] = { { "P", &ModelData::P }, { "S", &ModelData::S }, { "n_ctx", &ModelData::n_ctx }, { "tokens", &ModelData::tokens },
			 { "allreduces_layer", &ModelData::allreduces_layer } };
constexpr Bytes bytes[] = {
	{ "sum_token", &ModelData::sum_token }, { "sum_most_token", &ModelData::sum_most_token }, { "sums_token", &ModelData::sums_token },
	{ "ple_sum_token", &ModelData::ple_sum_token }, { "partial_most_token", &ModelData::partial_most_token },
	{ "hand_token", &ModelData::hand_token }, { "handoff_token", &ModelData::handoff_token }, { "embd_token", &ModelData::embd_token },
	{ "graph_meta", &ModelData::graph_meta }, { "head_graph", &ModelData::head_graph }, { "rows_embd", &ModelData::rows_embd },
	{ "rows_ple", &ModelData::rows_ple }, { "rows_raw_embd", &ModelData::rows_raw_embd }, { "rows_raw_ple", &ModelData::rows_raw_ple },
	{ "rows_ids_embd", &ModelData::rows_ids_embd }, { "rows_ids_ple", &ModelData::rows_ids_ple },
	{ "embd_table", &ModelData::embd_table }, { "ple_table", &ModelData::ple_table },
};

// an item's numbers, in a line: held experts read kv_cache attention load_read load_gather, then each all-reduce's own and added
std::string item_text(const ModelData::Item &p)
{
	std::string s = std::format("{} {} {} {} {:d} {} {}", p.held, p.experts, p.read, p.kv_cache, p.attention, p.load_read, p.load_gather);
	for (const ModelData::Allreduce &a : p.allreduces)
		s += std::format(" {} {}", a.own, a.added);
	return s;
}

std::string totals_text(const GraphTotals &g)
{
	return std::format("{} {} {}", g.kept, g.kept_most, g.scratch_most);
}

// a line's numbers after its key, each whole and none below 0; false: one is no number
bool numbers(std::istringstream &in, std::vector<uint64_t> &v)
{
	v.clear();
	for (std::string x; in >> x;) {
		size_t end = 0;
		unsigned long long n = 0;
		try {
			n = std::stoull(x, &end);
		} catch (const std::exception &) {
			return false;
		}
		if (end != x.size() || x[0] == '-')
			return false;
		v.push_back(n);
	}
	return true;
}

bool item_of(const std::vector<uint64_t> &v, size_t at, ModelData::Item &p)
{
	if (v.size() < at + 7 || (v.size() - at - 7) % 2 || v[at + 4] > 1)
		return false;
	p.held = v[at];
	p.experts = v[at + 1];
	p.read = v[at + 2];
	p.kv_cache = v[at + 3];
	p.attention = v[at + 4] != 0;
	p.load_read = v[at + 5];
	p.load_gather = v[at + 6];
	p.allreduces.clear();
	for (size_t i = at + 7; i < v.size(); i += 2)
		p.allreduces.push_back({ v[i], v[i + 1] });
	return true;
}

GraphTotals totals_of(const std::vector<uint64_t> &v, size_t at)
{
	return GraphTotals{ v[at], v[at + 1], v[at + 2] };
}

} // namespace

std::string model_data_text(const ModelData &m)
{
	std::string s;
	for (const Int &x : ints)
		s += std::format("{} {}\n", x.name, m.*x.p);
	for (const Bytes &x : bytes)
		s += std::format("{} {}\n", x.name, m.*x.p);
	s += "ple_layers";
	for (int64_t l : m.ple_layers)
		s += std::format(" {}", l);
	s += std::format("\nhead_rows {}\nhead_mix {}\n", item_text(m.head_rows), item_text(m.head_mix));
	s += std::format("layers {}\n", m.layer.size());
	for (size_t il = 0; il < m.layer.size(); il++)
		s += std::format("layer {} {}\n", il, item_text(m.layer[il]));
	s += std::format("graph_tables {}\n", m.graphs.size());
	for (size_t t = 0; t < m.graphs.size(); t++) {
		const GraphTable &g = m.graphs[t];
		s += std::format("graph_table {} {} {} {}\n", t, g.carry, g.split[0].size(), g.split[1].size());
		for (size_t k = 0; k < 2; k++)
			for (size_t si = 0; si < g.split[k].size(); si++) {
				s += std::format("shape {} {} {} {}\n", t, k, si, g.split[k][si].size());
				for (size_t vi = 0; vi < g.split[k][si].size(); vi++) {
					const StepGraphs &sg = g.split[k][si][vi];
					s += std::format("step {} {} {} {} {} {}\n", t, k, si, vi, totals_text(sg.last[0]), totals_text(sg.last[1]));
					for (size_t il = 0; il < sg.layer.size(); il++)
						s += std::format("graphs {} {} {} {} {} {} {} {}\n", t, k, si, vi, il, totals_text(sg.layer[il].open_first),
								 totals_text(sg.layer[il].open_inner), totals_text(sg.layer[il].rest));
				}
			}
	}
	return s;
}

ModelData model_data_of(const std::string &text, const std::string &name)
{
	ModelData m;
	std::set<std::string> seen;	// the items read: each once, and all of them
	std::istringstream lines(text);
	std::string line;
	std::vector<uint64_t> v;
	int no = 0;
	auto bad = [&](const std::string &why) { return std::invalid_argument(std::format("{}:{}: {}: {}", name, no, why, line)); };
	// a line's place in the data: each index within what the lines before it said
	for (no = 1; std::getline(lines, line); no++) {
		std::istringstream in(line.substr(0, line.find('#')));
		std::string key;
		if (!(in >> key))
			continue;
		if (!numbers(in, v))
			throw bad("not a number");
		std::string id = key;	// the item: its key and its indexes
		auto index = [&](size_t n) {
			for (size_t i = 0; i < n && i < v.size(); i++)
				id += std::format(" {}", v[i]);
		};
		bool ok = false;
		if (key == "ple_layers") {
			m.ple_layers.assign(v.begin(), v.end());
			ok = true;
		} else if (key == "head_rows" || key == "head_mix")
			ok = item_of(v, 0, key == "head_rows" ? m.head_rows : m.head_mix);
		else if (key == "layers") {
			if ((ok = v.size() == 1))
				m.layer.assign(v[0], {});
		} else if (key == "layer") {
			index(1);
			ok = !v.empty() && v[0] < m.layer.size() && item_of(v, 1, m.layer[v[0]]);
		} else if (key == "graph_tables") {
			if ((ok = v.size() == 1))
				m.graphs.assign(v[0], {});
		} else if (key == "graph_table") {
			index(1);
			if ((ok = v.size() == 4 && v[0] < m.graphs.size())) {
				m.graphs[v[0]].carry = v[1];
				m.graphs[v[0]].split[0].assign(v[2], {});
				m.graphs[v[0]].split[1].assign(v[3], {});
			}
		} else if (key == "shape") {
			index(3);
			if ((ok = v.size() == 4 && v[0] < m.graphs.size() && v[1] < 2 && v[2] < m.graphs[v[0]].split[v[1]].size()))
				m.graphs[v[0]].split[v[1]][v[2]].assign(v[3], {});
		} else if (key == "step" || key == "graphs") {
			index(key == "step" ? 4 : 5);
			StepGraphs *sg = v.size() >= 4 && v[0] < m.graphs.size() && v[1] < 2 && v[2] < m.graphs[v[0]].split[v[1]].size() &&
							 v[3] < m.graphs[v[0]].split[v[1]][v[2]].size() ?
						 &m.graphs[v[0]].split[v[1]][v[2]][v[3]] :
						 nullptr;
			if (key == "step") {
				if ((ok = sg && v.size() == 10)) {
					sg->last[0] = totals_of(v, 4);
					sg->last[1] = totals_of(v, 7);
					sg->layer.assign(m.layer.size(), {});
				}
			} else if ((ok = sg && v.size() == 14 && v[4] < sg->layer.size()))
				sg->layer[v[4]] = LayerGraphs{ totals_of(v, 5), totals_of(v, 8), totals_of(v, 11) };
		} else {
			for (const Int &x : ints)
				if (key == x.name && (ok = v.size() == 1 && v[0] <= INT32_MAX))
					m.*x.p = (int)v[0];
			for (const Bytes &x : bytes)
				if (key == x.name && (ok = v.size() == 1))
					m.*x.p = v[0];
		}
		if (!ok)
			throw bad("not an item of a model's data, or out of what the lines before it say");
		if (!seen.insert(id).second)
			throw bad("said twice");
	}
	// all of it: every number that stands alone, every layer, every table's shapes, steps and layers' graphs
	auto need = [&](const std::string &id) {
		if (!seen.count(id))
			throw std::invalid_argument(std::format("{}: a model's data without its line \"{}\"", name, id));
	};
	for (const Int &x : ints)
		need(x.name);
	for (const Bytes &x : bytes)
		need(x.name);
	for (const char *key : { "ple_layers", "head_rows", "head_mix", "layers", "graph_tables" })
		need(key);
	for (size_t il = 0; il < m.layer.size(); il++)
		need(std::format("layer {}", il));
	for (size_t t = 0; t < m.graphs.size(); t++) {
		need(std::format("graph_table {}", t));
		for (size_t k = 0; k < 2; k++)
			for (size_t si = 0; si < m.graphs[t].split[k].size(); si++) {
				need(std::format("shape {} {} {}", t, k, si));
				for (size_t vi = 0; vi < m.graphs[t].split[k][si].size(); vi++) {
					need(std::format("step {} {} {} {}", t, k, si, vi));
					for (size_t il = 0; il < m.layer.size(); il++)
						need(std::format("graphs {} {} {} {} {}", t, k, si, vi, il));
				}
			}
	}
	return m;
}

ModelData read_model_data(const std::string &path)
{
	std::ifstream f(path);
	if (!f)
		throw std::invalid_argument(std::format("cannot read the model's data {}", path));
	return model_data_of(std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()), path);
}

}	// namespace planning
