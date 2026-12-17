// simulate's options. The protocol's settings go by name (--set name=value, as the plan file's "set"
// lines): no switch of the simulation's own repeats one.
#include <cstdio>
#include <cstdlib>

#include "simulator/runs/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {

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
		else if (a == "--replicas") o.R = (int)num();
		else if (a == "--spares") o.spares = (int)num();
		else if (a == "--store") o.store = (int)num();
		else if (a == "--domain-size") o.domain_size = (int)num();
		else if (a == "--requests") o.requests = (int)num();
		else if (a == "--stagger") o.stagger = num();
		else if (a == "--n-gen") o.n_gen = (int)num();
		else if (a == "--prompt") o.prompt = (int)num();
		else if (a == "--seconds") o.seconds = num();
		else if (a == "--settle") o.settle = num();
		else if (a == "--seed") o.seed = (uint64_t)num();
		else if (a == "--other-seed") o.other = (uint64_t)num();
		else if (a == "--set") {
			const std::string kv = i + 1 < args.size() ? args[++i] : "";
			const size_t eq = kv.find('=');
			if (eq == std::string::npos || !set_setting(o.set, kv.substr(0, eq), kv.substr(eq + 1))) {
				fprintf(stderr, "--set %s: not a setting=value of Settings (protocol/settings.h)\n", kv.c_str());
				return false;
			}
			o.given.insert("set " + kv.substr(0, eq));
		}
		// the network
		else if (a == "--loss") o.net.loss = num();
		else if (a == "--jitter") o.net.jitter = num();
		else if (a == "--dup") o.net.dup = num();
		else if (a == "--late") o.net.late = num();
		else if (a == "--late-s") o.net.late_s = num();
		else if (a == "--rate-mbit") o.net.rate_mbit = num();
		// the compute side
		else if (a == "--step-ms") o.host.step_ms = num();
		else if (a == "--load-ms") o.load_ms = num();
		else if (a == "--fetch-ms") o.fetch_ms = num();
		else if (a == "--allreduces") o.host.allreduces = (int)num();
		else if (a == "--own-bytes") o.host.own_bytes = (size_t)num();
		else if (a == "--cb-ms") o.host.cb_ms = num();
		else if (a == "--storage-mbs") o.host.storage.mbs = num();
		else if (a == "--storage-ms") o.host.storage.ms = num();
		else if (a == "--late-cb") o.host.forgotten_answer = num();
		else if (a == "--mem-mb") o.host.mem_mb = num();
		else if (a == "--mem-gbs") o.host.mem_gbs = num();
		else if (a == "--core-us") {	// the device's one core: in,out,per_s (WorldConfig::core_in_us and the rest)
			const std::string v = i + 1 < args.size() ? args[++i] : "";
			if (sscanf(v.c_str(), "%lf,%lf,%lf", &o.host.core_in_us, &o.host.core_out_us, &o.host.core_per_s_us) != 3 ||
			    o.host.core_in_us < 0 || o.host.core_out_us < 0 || o.host.core_per_s_us < 0) {
				fprintf(stderr, "--core-us %s: not in,out,per_s, us of the device, 0 or more\n", v.c_str());
				return false;
			}
		}
		else if (a == "--tiny-states") o.host.tiny = true;
		else if (a == "--cold") o.host.warm = false;
		else if (a == "--slow") o.slow.push_back((int)num());
		// broken on purpose, to check the checks
		else if (a == "--hold") o.host.hold = true;
		else if (a == "--blind") o.host.blind = true;
		else if (a == "--no-recompute") o.no_recompute = true;
		else if (a == "--no-pulls") o.net.no_pulls = true;
		else if (a == "--done-at-once") o.done_at_once = true;
		// the run
		else if (a == "--fault" && i + 1 < args.size()) o.faults.push_back(args[++i]);
		else if (a == "--verbose") o.verbose = true;
		else if (a == "--no-checks") o.checks = false;
		else if (a == "--trace" && i + 1 < args.size()) o.trace = args[++i];
		else if (a == "--judge") o.judge = true;
		else if (a == "--no-judge") o.judge = false;
		else if (a == "--twice") o.twice = true;
		else if (a == "--suite") o.suite = true;
		else if (a == "--check-net") o.check_net = true;
		else if (a == "--check-judge") o.check_judge = true;
		else if (a == "--odds") o.odds = true;
		else if (a == "--random") o.random = (int)num();
		else if (a == "--first") o.first = (int)num();
		else if (a == "--each") o.each = true;
		else if (a == "--hard") o.hard = true;
		else if (a == "--long") o.longer = true;
		else if (a == "--csever") o.csever = true;
		else if (a == "--wipes") o.wipes = true;
		else if (a == "--deleg") o.deleg = true;
		else if (a == "--prefill") o.prefill = true;
		else if (a == "--chunks") o.chunks = true;
		else if (a == "--oneway") o.oneway = true;
		else {
			fprintf(stderr, "unknown option %s\n", a.c_str());
			return false;
		}
		if (missing) {
			fprintf(stderr, "%s wants a value\n", a.c_str());
			return false;
		}
	}
	if (const char *why = settings_conflict(o.set)) {
		fprintf(stderr, "--set: %s\n", why);
		return false;
	}
	return true;
}

std::string describe(const SimulateOptions &o)
{
	const WorldConfig d{};
	char core[100] = "";
	if (o.host.core_in_us != d.core_in_us || o.host.core_out_us != d.core_out_us || o.host.core_per_s_us != d.core_per_s_us)
		snprintf(core, sizeof(core), " core-us %g,%g,%g", o.host.core_in_us, o.host.core_out_us, o.host.core_per_s_us);
	char buf[600];
	snprintf(buf, sizeof(buf), "%dx%d replicas %d spares %d store %d domain-size %d, n-gen %d, loss %g jitter %g dup %g late %g%s, cb-ms %g late-cb %g%s%s%s%s%s%s",
		 o.G, o.P, o.R, o.spares, o.store, o.domain_size, o.n_gen, o.net.loss, o.net.jitter, o.net.dup,
		 o.net.late, o.net.rate_mbit != NetConfig{}.rate_mbit ? (" rate-mbit " + std::to_string(o.net.rate_mbit)).c_str() : "", o.host.cb_ms, o.host.forgotten_answer, o.host.mem_mb > 0 ? (" mem-mb " + std::to_string((int)o.host.mem_mb)).c_str() : "",
		 o.host.storage.mbs != WorldConfig{}.storage.mbs ? (" storage-mbs " + std::to_string(o.host.storage.mbs)).c_str() : "",
		 o.host.storage.ms != WorldConfig{}.storage.ms ? (" storage-ms " + std::to_string(o.host.storage.ms)).c_str() : "",
		 o.host.mem_gbs != WorldConfig{}.mem_gbs ? (" mem-gbs " + std::to_string(o.host.mem_gbs)).c_str() : "", core,
		 o.set.slices_save_ms < 0 ? " slices whatever they save" : "");
	return buf;
}

}	// namespace simulator
