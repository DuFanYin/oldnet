// simulate's options. The protocol's settings go by name (--set name=value, as the plan file's "set"
// lines): no switch of the simulation's own repeats one.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <map>
#include <print>
#include <sstream>

#include "simulator/options.h"

using namespace device;
using namespace protocol;

namespace simulator {

// A model's profile on a layout (model-info --sim-profile): "key value" lines of FakeModel's fields, # comments; a
// step's times and a checkpoint's bytes lists, by stage; "stages N", then "allreduce G OWN ADDED" for each all-reduce a
// step of stage G waits at, in order (bytes a token)
static bool read_profile(FakeModel &m, const std::string &path)
{
	std::ifstream in(path);
	if (!in) {
		std::println(stderr, "--profile {}: cannot read it", path);
		return false;
	}
	const std::map<std::string, double *> reals = { { "step_ms", &m.step_ms }, { "head_ms", &m.head_ms },
		{ "load_ms", &m.load_ms }, { "shard_mb", &m.shard_mb }, { "tables_mb", &m.tables_mb }, { "mem_base", &m.mem_base }, { "mem_tok_kb", &m.mem_tok_kb },
		{ "graph_mb", &m.graph_mb }, { "kv_cache_kb", &m.kv_cache_kb }, { "kv_cache_mb", &m.kv_cache_mb },
		{ "kv_cache_attn_mb", &m.kv_cache_attn_mb }, { "kv_cache_pos", &m.kv_cache_pos },
		{ "row_embd_bytes", &m.row_embd_bytes }, { "row_ple_bytes", &m.row_ple_bytes } };
	const std::map<std::string, size_t *> sizes = { { "hidden_bytes", &m.hidden_bytes }, { "handed_bytes", &m.handed_bytes },
		{ "partial_bytes", &m.partial_bytes }, { "own_bytes", &m.own_bytes }, { "head_in_bytes", &m.head_in_bytes },
		{ "work_message", &m.work.message }, { "work_tick", &m.work.tick }, { "work_call", &m.work.call }, { "work_bulk_in", &m.work.bulk_in },
		{ "work_bulk_out", &m.work.bulk_out } };
	const std::map<std::string, std::vector<double> *> times = { { "stage_ms", &m.stage_ms },
		{ "stage_ops_ms", &m.stage_ops_ms }, { "stage_token_ms", &m.stage_token_ms } };	// by stage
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
		if (!ok) {
			std::println(stderr, "--profile {}:{}: not a key of the made-up model and its value (an all-reduce: after stages)", path, no);
			return false;
		}
	}
	return true;
}

bool parse(SimulateOptions &o, const std::vector<std::string> &args)
{
	for (size_t i = 0; i < args.size(); i++) {
		const std::string &a = args[i];
		bool missing = false;
		auto num = [&]() {
			if (i + 1 >= args.size()) {
				missing = true;
				return 0.0;
			}
			return atof(args[++i].c_str());
		};
		if (a.rfind("--", 0) == 0)
			o.given.insert(a.substr(2));
		if (a == "--stages") o.G = (int)num();
		else if (a == "--P") o.P = (int)num();
		else if (a == "--replication") o.replication = (int)num();
		else if (a == "--spares") o.spares = (int)num();
		else if (a == "--store") o.store = (int)num();
		else if (a == "--requests") o.requests = (int)num();
		else if (a == "--start") o.start = num();
		else if (a == "--stagger") o.stagger = num();
		else if (a == "--every") o.every = num();
		else if (a == "--n-gen") o.n_gen = (int)num();
		else if (a == "--prompt") o.prompt = (int)num();
		else if (a == "--seconds") o.seconds = num();
		else if (a == "--seed") o.seed = (uint64_t)num();
		else if (a == "--other-seed") o.other = (uint64_t)num();
		else if (a == "--set") {
			const std::string kv = i + 1 < args.size() ? args[++i] : "";
			const size_t eq = kv.find('=');
			if (eq == std::string::npos || !set_setting(o.set, kv.substr(0, eq), kv.substr(eq + 1))) {
				std::println(stderr, "--set {}: not a setting=value of Settings (protocol/base/settings.h)", kv);
				return false;
			}
			o.given.insert("set " + kv.substr(0, eq));
		}
		// the network
		else if (a == "--loss") o.net.loss = num();
		else if (a == "--burst-ms") o.net.burst_ms = num();
		else if (a == "--jitter-ms") o.net.jitter_ms = num();
		else if (a == "--delay-ms") o.net.delay_ms = num();
		else if (a == "--dup") o.net.dup = num();
		else if (a == "--late") o.net.late = num();
		else if (a == "--late-s") o.net.late_s = num();
		else if (a == "--up-mbit") o.net.up_mbit = num();
		else if (a == "--down-mbit") o.net.down_mbit = num();
		// the compute side
		else if (a == "--profile") {
			if (i + 1 >= args.size())
				missing = true;
			else if (!read_profile(o.host.model, args[++i]))
				return false;
		}
		else if (a == "--model-data") {
			if (i + 1 >= args.size())
				missing = true;
			else
				try {
					o.data = std::make_shared<const planning::ModelData>(planning::read_model_data(args[++i]));
				} catch (const std::invalid_argument &e) {
					std::println(stderr, "--model-data: {}", e.what());
					return false;
				}
		}
		else if (a == "--step-ms") o.host.model.step_ms = num();
		else if (a == "--load-ms") o.host.model.load_ms = num();
		else if (a == "--shard-mb") o.host.model.shard_mb = num();
		else if (a == "--allreduces") o.host.model.allreduces = (int)num();
		else if (a == "--own-bytes") o.host.model.own_bytes = (size_t)num();
		else if (a == "--cb-ms") o.host.model.cb_ms = num();
		else if (a == "--storage-mbs") o.host.device.storage.mbs = num();
		else if (a == "--storage-ms") o.host.device.storage.ms = num();
		else if (a == "--late-cb") o.host.bugs.forgotten_answer = num();
		else if (a == "--mem-mb") o.host.device.memory = (uint64_t)(num() * 1048576);
		else if (a == "--mem-gbs") o.host.device.gbs = num();
		else if (a == "--core") {	// the device's one core (SimulationConfig::device, CoreCosts)
			const std::string v = i + 1 < args.size() ? args[++i] : "";
			CoreCosts &c = o.host.device.core;
			unsigned long long in, out, ps, message;
			int end = -1;
			if (sscanf(v.c_str(), "%llu,%llu,%llu,%llu%n", &in, &out, &ps, &message, &end) != 4 || end != (int)v.size()) {
				std::println(stderr, "--core {}: not in,out,instruction_ps,message_instructions (ns, ns, ps, instructions), 0 or more", v);
				return false;
			}
			c = { in, out, ps, message };
		}
		else if (a == "--tiny-kv-caches") o.host.model.tiny = true;
		else if (a == "--cold") o.host.model.warm = false;
		else if (a == "--slow") o.slow.push_back((int)num());
		// the run
		else if (a == "--fault" && i + 1 < args.size()) o.faults.push_back(args[++i]);
		else if (a == "--only") o.only = i + 1 < args.size() ? args[++i] : "";
		else if (a == "--verbose") o.verbose = true;
		else if (a == "--moments") o.moments = true;
		else if (a == "--account") o.account = true;
		else if (a == "--account-node" && i + 3 < args.size()) {
			o.account_node = std::stoi(args[++i]);
			o.account_from = std::stod(args[++i]);
			o.account_to = std::stod(args[++i]);
		}
		else if (a == "--self-check") o.self_check = true;
		else if (a == "--protocol-cost") o.protocol_cost = num();
		else if (a == "--twice") o.twice = true;
		else if (a == "--suite") o.suite = true;
		else if (a == "--random") o.random = (int)num();
		else if (a == "--first") o.first = (int)num();
		else if (a == "--each") o.each = true;
		else if (a == "--hard") o.hard = true;
		else if (a == "--long") o.longer = true;
		else if (a == "--prefill") o.prefill = true;
		else if (a == "--chunks") o.chunks = true;
		else {
			std::println(stderr, "unknown option {}", a);
			return false;
		}
		if (missing) {
			std::println(stderr, "{} wants a value", a);
			return false;
		}
	}
	return true;
}

std::string describe(const SimulateOptions &o)
{
	const SimulationConfig d{};
	std::string core;
	const CoreCosts &c = o.host.device.core, &dc = d.device.core;
	if (c.in != dc.in || c.out != dc.out || c.instruction_ps != dc.instruction_ps || c.message_instructions != dc.message_instructions)
		core = std::format(" core {},{},{},{}", c.in, c.out, c.instruction_ps, c.message_instructions);
	const NetConfig dn{};
	std::string net;
	if (o.net.delay_ms != dn.delay_ms || o.net.up_mbit != dn.up_mbit || o.net.down_mbit != dn.down_mbit)
		net = std::format(" delay-ms {:g} up-mbit {:g} down-mbit {:g}", o.net.delay_ms, o.net.up_mbit, o.net.down_mbit);
	std::string more;
	if (o.requests > 1)
		more = std::format(" requests {}{} lanes {}", o.requests, o.every >= 0 ? std::format(" every {:g}", o.every) : "", o.set.requests_at_once);
	if (o.set.retention_steps != Settings{}.retention_steps)
		more += std::format(" retention {}", o.set.retention_steps);
	return std::format("{}x{} replication {} spares {} store {}, n-gen {}{}, loss {:g}{} jitter-ms {:g} dup {:g} late {:g}{}, cb-ms {:g} late-cb {:g}{}{}{}{}{}",
		 o.G, o.P, o.replication, o.spares, o.store, o.n_gen, more, o.net.loss, o.net.burst_ms > 0 ? std::format(" burst-ms {:g}", o.net.burst_ms) : "",
		 o.net.jitter_ms, o.net.dup, o.net.late, net,
		 o.host.model.cb_ms, o.host.bugs.forgotten_answer,
		 o.host.device.memory > 0 ? " mem-mb " + std::to_string((int)(o.host.device.memory / 1048576)) : "",
		 o.host.device.storage.mbs != d.device.storage.mbs ? " storage-mbs " + std::to_string(o.host.device.storage.mbs) : "",
		 o.host.device.storage.ms != d.device.storage.ms ? " storage-ms " + std::to_string(o.host.device.storage.ms) : "",
		 o.host.device.gbs != d.device.gbs ? " mem-gbs " + std::to_string(o.host.device.gbs) : "", core);
}

}	// namespace simulator
