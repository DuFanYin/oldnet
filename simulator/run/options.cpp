// simulate's options. The protocol's settings go by name (--set name=value, as the plan file's "set"
// lines): no switch of the simulation's own repeats one.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <stdexcept>

#include "device/kinds.h"
#include "simulator/run/options.h"

using namespace device;
using namespace protocol;

namespace simulator {

bool parse(SimulateOptions &o, const std::vector<std::string> &args)
{
	o.args.insert(o.args.end(), args.begin(), args.end());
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
		else if (a == "--one-requester") o.one_requester = true;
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
			else
				try {
					read_profile(o.config.model, args[++i]);
				} catch (const std::invalid_argument &e) {
					std::println(stderr, "{}", e.what());
					return false;
				}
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
		else if (a == "--step-ms") o.config.model.step_ms = num();
		else if (a == "--shard-mb") o.config.model.shard_mb = num();
		else if (a == "--allreduces") o.config.model.allreduces = (int)num();
		else if (a == "--own-bytes") o.config.model.own_bytes = (size_t)num();
		else if (a == "--cb-ms") o.config.model.cb_ms = num();
		else if (a == "--late-cb") o.config.bugs.forgotten_answer = num();
		// the devices
		else if (const DeviceOption *of = a.starts_with("--") ? device_option(a.substr(2)) : nullptr; of && of->set) {
			const double x = num();
			// (every time a run is given is the nominal device's: its memory's speed is what the others' are set against)
			const std::string why = of->name == "mem-gbs" ? "of some of the nodes, by --kind NAME:NODES:mem-gbs=X: of every node alike it changes nothing"
								      : value_refused(*of, x);
			if (!missing && !why.empty()) {
				std::println(stderr, "{}: {}", a, why);
				return false;
			}
			of->set(o.device, x);
		}
		else if (a == "--kind") {
			if (i + 1 >= args.size())
				missing = true;
			else
				o.kinds.push_back(args[++i]);
		}
		else if (a == "--core") {	// the device's one core (CoreCosts; a message's work is the model's)
			const std::string v = i + 1 < args.size() ? args[++i] : "";
			CoreCosts &c = o.device.core;
			unsigned long long in, out, ps;
			int end = -1;
			if (sscanf(v.c_str(), "%llu,%llu,%llu%n", &in, &out, &ps, &end) != 3 || end != (int)v.size()) {
				std::println(stderr, "--core {}: not in,out,instruction_ps (ns, ns, ps), 0 or more", v);
				return false;
			}
			c = { in, out, ps };
		}
		else if (a == "--cold") o.config.model.warm = false;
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
		else if (a == "--whereabouts") o.whereabouts = true;
		else if (a == "--ages") o.ages = true;
		else if (a == "--events") {
			if (i + 1 >= args.size())
				missing = true;
			else
				o.events = args[++i];
		}
		else if (a == "--pace") {
			if (i + 1 >= args.size())
				missing = true;
			else
				o.pace = args[++i];
		}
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
	if (!o.events.empty() && (o.suite || o.random > 1)) {
		std::println(stderr, "--events is of one run: not of --suite or --random with more than one");
		return false;
	}
	return true;
}

std::string describe(const SimulateOptions &o)
{
	const SimulateOptions d{};
	std::string core;
	const CoreCosts &c = o.device.core, &dc = d.device.core;
	if (c.in != dc.in || c.out != dc.out || c.instruction_ps != dc.instruction_ps)
		core = std::format(" core {},{},{}", c.in, c.out, c.instruction_ps);
	std::string kinds;
	for (const std::string &k : o.kinds)
		kinds += " kind " + k;
	const NetConfig dn{};
	std::string net;
	if (o.net.delay_ms != dn.delay_ms || o.net.up_mbit != dn.up_mbit || o.net.down_mbit != dn.down_mbit)
		net = std::format(" delay-ms {:g} up-mbit {:g} down-mbit {:g}", o.net.delay_ms, o.net.up_mbit, o.net.down_mbit);
	std::string more;
	if (o.requests > 1)
		more = std::format(" requests {}{}{}", o.requests, o.one_requester ? " of one requester" : "", o.every >= 0 ? std::format(" every {:g}", o.every) : "");
	return std::format("{}x{} replication {} spares {} store {}, n-gen {}{}, loss {:g}{} jitter-ms {:g} dup {:g} late {:g}{}, cb-ms {:g} late-cb {:g}{}{}{}{}{}",
		 o.G, o.P, o.replication, o.spares, o.store, o.n_gen, more, o.net.loss, o.net.burst_ms > 0 ? std::format(" burst-ms {:g}", o.net.burst_ms) : "",
		 o.net.jitter_ms, o.net.dup, o.net.late, net,
		 o.config.model.cb_ms, o.config.bugs.forgotten_answer,
		 o.device.memory > 0 ? " mem-mb " + std::to_string((int)(o.device.memory / 1048576)) : "",
		 o.device.storage.mbs != d.device.storage.mbs ? " storage-mbs " + std::to_string(o.device.storage.mbs) : "",
		 o.device.storage.ms != d.device.storage.ms ? " storage-ms " + std::to_string(o.device.storage.ms) : "",
		 o.device.storage.gb != d.device.storage.gb ? " storage-gb " + std::to_string(o.device.storage.gb) : "",
		 core + kinds);
}

}	// namespace simulator
