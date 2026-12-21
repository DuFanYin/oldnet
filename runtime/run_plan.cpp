#include "runtime/run_plan.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "runtime/net.h"

using namespace protocol;

namespace runtime {

RunPlan read_plan(const std::string &path)
{
	std::ifstream f(path);
	if (!f)
		throw std::runtime_error(std::format("cannot read the plan {}", path));
	RunPlan p;
	int G = 0, P = 0, N = 0, store = 1, n_ctx = protocol::Settings{}.n_ctx, datagram_max = Link{}.datagram_max;
	double cache_kib = -1, link_up_mbit = Link{}.up_mbit, link_down_mbit = Link{}.down_mbit, link_delay_ms = Link{}.delay_ms,
	       link_jitter_ms = Link{}.jitter_ms, link_loss = Link{}.loss;
	std::vector<std::pair<std::string, std::string>> sets;
	std::vector<std::pair<std::string, int>> addr;	// by endpoint (node and coordinator lines)
	std::string line;
	while (std::getline(f, line)) {
		std::istringstream in(line);
		std::string k;
		if (!(in >> k) || k[0] == '#')
			continue;
		if (k == "model")
			in >> p.model;
		else if (k == "link_up_mbit")
			in >> link_up_mbit;
		else if (k == "link_down_mbit")
			in >> link_down_mbit;
		else if (k == "link_delay_ms")
			in >> link_delay_ms;
		else if (k == "link_jitter_ms")
			in >> link_jitter_ms;
		else if (k == "link_loss")
			in >> link_loss;
		else if (k == "datagram_max")
			in >> datagram_max;
		else if (k == "dir")
			in >> p.dir;
		else if (k == "layout")
			in >> G >> P >> N;
		else if (k == "store")
			in >> store;
		else if (k == "set") {
			std::string n, v;
			in >> n >> v;
			sets.push_back({ n, v });
		} else if (k == "n_ctx")
			in >> n_ctx;
		else if (k == "memory") {
			double mib = -1;
			in >> mib;
			if (!(mib > 0) || mib > 1e9)
				throw std::runtime_error(std::format("plan {}: memory <MiB>: {}", path, line));
			p.dev.memory = (uint64_t)(mib * 1048576);
		}
		else if (k == "socket_max") {
			std::string more;
			if (!(in >> p.dev.sock.rmem >> p.dev.sock.wmem) || p.dev.sock.rmem <= 0 || p.dev.sock.wmem <= 0 || in >> more)
				throw std::runtime_error(std::format("plan {}: socket_max <rmem_max> <wmem_max>, bytes, each above 0: {}", path, line));
			in.clear();	// nothing after the limits, as it must be
		} else if (k == "threads")
			in >> p.threads;
		else if (k == "pad") {
			std::string more;
			if (!(in >> p.dev.ops >> p.dev.sw >> p.dev.gbs) || in >> more)
				throw std::runtime_error(std::format("plan {}: pad <ops> <sw> <GB/s>: {}", path, line));
			in.clear();	// nothing after the bandwidth, as it must be
		} else if (k == "core") {
			std::string more;
			if (!(in >> p.dev.core.in >> p.dev.core.out >> p.dev.core.instruction_ps >> p.dev.core.message_instructions) || in >> more)
				throw std::runtime_error(std::format("plan {}: core <in ns> <out ns> <instruction ps> <message instructions>: {}", path, line));
			in.clear();	// nothing after message_instructions, as it must be
		} else if (k == "cache_kib") {
			double kib = 0;
			in >> kib;
			cache_kib = kib;
			p.dev.cache = (size_t)(kib * 1024);
		} else if (k == "graph_cap") {
			std::string v;
			in >> v;
			if (v == "none")
				p.graph_cap = INT64_MAX;
			else {
				char *end = nullptr;
				const double mib = strtod(v.c_str(), &end);
				if (v.empty() || *end || !(mib >= 0) || mib > 1e9)
					throw std::runtime_error(std::format("plan {}: graph_cap <MiB> or none: {}", path, line));
				p.graph_cap = (int64_t)(mib * 1048576);
			}
		} else if (k == "division") {
			std::string v;
			in >> v;
			for (size_t at = 0; at < v.size();) {
				const size_t comma = std::min(v.find(',', at), v.size());
				char *end = nullptr;
				const long f = strtol(v.c_str() + at, &end, 10);
				if (end != v.c_str() + comma || f < 1 || (!p.division.empty() && f <= p.division.back()))
					throw std::runtime_error(std::format("plan {}: division <first layers of stages 1 to G - 1, rising>: {}", path, line));
				p.division.push_back((int)f);
				at = comma + 1;
			}
		} else if (k == "storage_mbs")
			in >> p.dev.storage.mbs;
		else if (k == "storage_ms")
			in >> p.dev.storage.ms;
		else if (k == "log_t0")
			in >> p.log_t0;
		else if (k == "dilation")
			in >> p.dilation;
		else if (k == "products" || k == "product")
			p.products.push_back(line);
		else if (k == "ops" || k == "op")
			p.ops.push_back(line);
		else if (k == "calibrated") {
			std::getline(in >> std::ws, p.calibrated);
			in.clear();
		}
		else if (k == "node" || k == "coordinator") {	// node n's endpoint, or the coordinator endpoint of its device
			int n, port;
			std::string ip;
			in >> n >> ip >> port;
			if (n < 0 || n >= N)
				throw std::runtime_error(std::format("plan {}: {} {} out of the layout's {} nodes", path, k, n, N));
			addr.resize((size_t)(2 * N));
			addr[(size_t)(k == "node" ? n : N + n)] = { ip, port };
		} else
			throw std::runtime_error(std::format("plan {}: unknown line: {}", path, line));
		if (in.fail())
			throw std::runtime_error(std::format("plan {}: bad line: {}", path, line));
	}
	p.addr = std::move(addr);
	if (G < 1 || P < 1 || N < 1 || (int)p.addr.size() != 2 * N ||
	    std::any_of(p.addr.begin(), p.addr.end(), [](const auto &a) { return a.second <= 0; }) || p.model.empty() || p.dir.empty())
		throw std::runtime_error(std::format("plan {}: needs model, dir, layout G P N, and a node and a coordinator line for each node",
						     path));
	if (!p.division.empty() && (int)p.division.size() != G - 1)
		throw std::runtime_error(std::format("plan {}: a division of {} stages: {} first layers, not {}", path, G, G - 1, p.division.size()));
	if (p.threads > 1 && p.dev.padded())
		throw std::runtime_error(std::format("plan {}: padding counts one thread's CPU: threads 1 with a pad line", path));
	// the device's numbers are the plan's (device_lines), none taken for granted here
	if (p.dev.padded() && !(cache_kib > 0 && p.dev.gbs > 0))
		throw std::runtime_error(std::format("plan {}: a pad line needs the device's bandwidth and cache_kib (each above 0)", path));
	if (p.dev.core.on() && !p.dev.padded())
		throw std::runtime_error(std::format("plan {}: a core line needs a pad line (the device's compute waits behind its core's high work)", path));
	if (p.dev.storage.mbs < 0 || p.dev.storage.ms < 0)
		throw std::runtime_error(std::format("plan {}: storage_mbs and storage_ms 0 or more", path));
	if (!(p.dilation >= 1) || (p.dilation != 1 && !p.log_t0))
		throw std::runtime_error(std::format("plan {}: a dilation of 1 or more, and with log_t0 (the device's clock is the host's from then)", path));
	p.layout = block_layout(G, P, N, store);
	if (!(link_up_mbit > 0) || !(link_down_mbit > 0))
		throw std::runtime_error(std::format("plan {}: link_up_mbit and link_down_mbit above 0", path));
	if (!(link_delay_ms >= 0) || !(link_jitter_ms >= 0) || !(link_loss >= 0 && link_loss < 1))
		throw std::runtime_error(std::format("plan {}: link_delay_ms and link_jitter_ms 0 or more, link_loss 0 to below 1", path));
	p.link.up_mbit = link_up_mbit;
	p.link.down_mbit = link_down_mbit;
	p.link.datagram_max = datagram_max;
	p.link.delay_ms = link_delay_ms;
	p.link.jitter_ms = link_jitter_ms;
	p.link.loss = link_loss;
	p.link.core = p.dev.core;
	p.set.n_ctx = n_ctx;
	derive_times(p.set, p.link, P);	// what follows from the link, before what the plan sets
	for (const auto &[n, v] : sets)
		if (!set_setting(p.set, n, v))
			throw std::runtime_error(std::format("plan {}: no setting {}, or {} is not a value of it", path, n, v));
	const int most = (int)(max_datagram - 2 * sizeof(MsgHeader));	// a message's data at most: it, and a relay of it, in a datagram
	if (p.link.piece_max() < 1 || p.link.datagram_max > most)	// a piece of a byte at least
		throw std::runtime_error(std::format("plan {}: datagram_max {} to {}", path, 1 + device::parity_tail_bytes, most));
	return p;
}

std::vector<std::string> device_lines(const device::DeviceFacts &d, double host_ghz, bool core)
{
	std::vector<std::string> out;
	if (d.emulated()) {
		const double ghz = host_ghz > 0 ? host_ghz : device::core_measured.host_ghz;
		out.push_back(std::format("pad {:g} {:g} {:g}", std::max(0.0, ghz / d.ops_ghz - 1), std::max(0.0, ghz / d.sw_ghz - 1), d.gbs));
		out.push_back(std::format("cache_kib {}", d.cache_kib));
		if (core) {
			const device::CoreCosts c = device::core_costs(d);
			out.push_back(std::format("core {} {} {} {}", c.in, c.out, c.instruction_ps, c.message_instructions));
		}
	}
	out.push_back(std::format("storage_mbs {:g}", d.storage.mbs));
	out.push_back(std::format("storage_ms {:g}", d.storage.ms));
	device::SocketLimits sock = d.sock;
	if (!sock.said()) {	// the machine's own
		auto limit = [](const char *k) {
			std::ifstream f(std::format("/proc/sys/net/core/{}", k));
			int64_t v = 0;
			if (!(f >> v) || v <= 0)
				throw std::runtime_error(std::format("cannot read /proc/sys/net/core/{}", k));
			return v;
		};
		sock = { limit("rmem_max"), limit("wmem_max") };
	}
	out.push_back(std::format("socket_max {} {}", sock.rmem, sock.wmem));
	out.push_back(std::format("memory {:g}", d.memory_mib));
	out.push_back(d.graph_cap_mib < 0 ? std::string("graph_cap none") : std::format("graph_cap {:g}", d.graph_cap_mib));
	const device::NetworkSpec net;
	out.push_back(std::format("link_up_mbit {:g}", net.up_mbit));
	out.push_back(std::format("link_down_mbit {:g}", net.down_mbit));
	out.push_back(std::format("link_delay_ms {:g}", net.delay_ms));
	out.push_back(std::format("link_jitter_ms {:g}", net.jitter_ms));
	out.push_back(std::format("link_loss {:g}", net.loss));
	return out;
}

bool plan_address(const RunPlan &p, int e, std::string &ip, int &port)
{
	if (e < 0 || e >= (int)p.addr.size())
		return false;
	ip = p.addr[(size_t)e].first;
	port = p.addr[(size_t)e].second;
	return true;
}

}	// namespace runtime
