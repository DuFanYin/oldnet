#include "simulator/model/fake_model.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace simulator {

// A model's profile on a layout (model-info --sim-profile): "key value" lines of FakeModel's fields, # comments; a
// step's times and a checkpoint's bytes lists, by stage; "stages N", then "allreduce G OWN ADDED" for each all-reduce a
// step of stage G waits at, in order (bytes a token)
void read_profile(FakeModel &m, const std::string &path)
{
	std::ifstream in(path);
	if (!in)
		throw std::invalid_argument(std::format("--profile {}: cannot read it", path));
	const std::map<std::string, double *> reals = { { "step_ms", &m.step_ms }, { "head_ms", &m.head_ms },
		{ "shard_mb", &m.shard_mb }, { "tables_mb", &m.tables_mb }, { "mem_base", &m.mem_base }, { "mem_tok_kb", &m.mem_tok_kb },
		{ "graph_mb", &m.graph_mb }, { "kv_cache_kb", &m.kv_cache_kb }, { "kv_cache_mb", &m.kv_cache_mb },
		{ "kv_cache_attn_mb", &m.kv_cache_attn_mb }, { "kv_cache_pos", &m.kv_cache_pos },
		{ "row_embd_bytes", &m.row_embd_bytes }, { "row_ple_bytes", &m.row_ple_bytes } };
	const std::map<std::string, size_t *> sizes = { { "hidden_bytes", &m.hidden_bytes }, { "handed_bytes", &m.handed_bytes },
		{ "partial_bytes", &m.partial_bytes }, { "own_bytes", &m.own_bytes }, { "head_in_bytes", &m.head_in_bytes },
		{ "work_message", &m.work.message }, { "work_tick", &m.work.tick }, { "work_call", &m.work.call }, { "work_bulk_in", &m.work.bulk_in },
		{ "work_bulk_out", &m.work.bulk_out }, { "work_noted", &m.work.noted } };
	const std::map<std::string, std::vector<double> *> times = { { "stage_ms", &m.stage_ms },
		{ "stage_ops_ms", &m.stage_ops_ms }, { "stage_token_ms", &m.stage_token_ms },
		{ "stage_tail_ms", &m.stage_tail_ms } };	// by stage
	const std::map<std::string, std::vector<size_t> *> lists = { { "checkpoint_bytes", &m.checkpoint_bytes },
		{ "checkpoint_position_bytes", &m.checkpoint_position_bytes } };	// by stage
	const std::map<std::string, int *> ints = { { "allreduces", &m.allreduces }, { "vocab", &m.vocab },
		{ "rows_embd", &m.rows_embd }, { "rows_ple", &m.rows_ple }, { "rows_history", &m.rows_history } };
	std::string line;
	for (int no = 1; std::getline(in, line); no++) {
		std::istringstream ls(line.substr(0, line.find('#')));
		std::string key;
		if (!(ls >> key))
			continue;
		std::vector<std::string> v;
		for (std::string x; ls >> x;)
			v.push_back(x);
		bool ok = v.size() == 1;
		if (key == "allreduce") {
			const int g = v.size() == 3 ? atoi(v[0].c_str()) : -1;
			ok = g >= 0 && g < (int)m.stage_allreduces.size();
			if (ok)
				m.stage_allreduces[(size_t)g].push_back({ (size_t)atoll(v[1].c_str()), (size_t)atoll(v[2].c_str()) });
		} else if (ok && key == "stages")
			m.stage_allreduces.assign((size_t)std::max(0, atoi(v[0].c_str())), {});
		else if (ok && (times.count(key) || lists.count(key))) {
			if (times.count(key))
				times.at(key)->clear();
			else
				lists.at(key)->clear();
			std::istringstream vs(v[0]);
			for (std::string x; std::getline(vs, x, ',');) {
				ok = ok && !x.empty();
				if (times.count(key))
					times.at(key)->push_back(atof(x.c_str()));
				else
					lists.at(key)->push_back((size_t)atoll(x.c_str()));
			}
		} else if (ok && reals.count(key))
			*reals.at(key) = atof(v[0].c_str());
		else if (ok && sizes.count(key))
			*sizes.at(key) = (size_t)atoll(v[0].c_str());
		else if (ok && ints.count(key))
			*ints.at(key) = atoi(v[0].c_str());
		else
			ok = false;
		if (!ok)
			throw std::invalid_argument(std::format("--profile {}:{}: not a key of the made-up model and its value (an all-reduce: after stages)", path, no));
	}
}

}	// namespace simulator
