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
	int G = 0, P = 0, N = 0, store = 1, n_ctx = 2048, datagram_max = Link{}.datagram_max;
	double cache_kib = -1, link_mbit = Link{}.mbit, link_delay_ms = Link{}.delay_ms;
	std::vector<int> racks;
	std::vector<std::pair<std::string, std::string>> sets;
	std::string line;
	while (std::getline(f, line)) {
		std::istringstream in(line);
		std::string k;
		if (!(in >> k) || k[0] == '#')
			continue;
		if (k == "model")
			in >> p.model;
		else if (k == "link_mbit")
			in >> link_mbit;
		else if (k == "link_delay_ms")
			in >> link_delay_ms;
		else if (k == "datagram_max")
			in >> datagram_max;
		else if (k == "pace_link") {
			int on = 0;
			in >> on;
			p.pace_link = on != 0;
		}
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
			if (!(in >> p.dev.core.in >> p.dev.core.out >> p.dev.core.per_s) || in >> more)
				throw std::runtime_error(std::format("plan {}: core <in ns> <out ns> <per_s ns>: {}", path, line));
			in.clear();	// nothing after per_s, as it must be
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
		} else if (k == "multicast") {
			int loop = 0;
			in >> p.multicast_port >> p.multicast_ttl >> loop;
			p.multicast_loop = loop != 0;
		} else if (k == "storage_mbs")
			in >> p.dev.storage.mbs;
		else if (k == "storage_ms")
			in >> p.dev.storage.ms;
		else if (k == "fetch_mbs")
			in >> p.fetch_mbs;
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
		else if (k == "node") {
			int id, port;
			std::string ip;
			int d = -1;	// no rack given
			in >> id >> ip >> port;
			if (!in.fail()) {
				std::string sw;
				if (in >> sw) {
					char *end = nullptr;
					const long v = strtol(sw.c_str(), &end, 10);
					if (*end || v < 0 || v > 65535)
						throw std::runtime_error(std::format("plan {}: a node's rack, 0 or more: {}", path, line));
					d = (int)v;
				} else
					in.clear();
			}
			if (id != (int)p.addr.size())
				throw std::runtime_error(std::format("plan {}: node {} out of order", path, id));
			p.addr.push_back({ ip, port });
			racks.push_back(d);
		} else
			throw std::runtime_error(std::format("plan {}: unknown line: {}", path, line));
		if (in.fail())
			throw std::runtime_error(std::format("plan {}: bad line: {}", path, line));
	}
	if (G < 1 || P < 1 || N < 1 || (int)p.addr.size() != N || p.model.empty() || p.dir.empty())
		throw std::runtime_error(std::format("plan {}: needs model, dir, layout G P N and N node lines", path));
	if (!p.division.empty() && (int)p.division.size() != G - 1)
		throw std::runtime_error(std::format("plan {}: a division of {} stages: {} first layers, not {}", path, G, G - 1, p.division.size()));
	if (G * P > 1 && p.multicast_port <= 0)
		throw std::runtime_error(std::format("plan {}: {} shards need multicast (a multicast line with a port): a stage's partial sums, and the head's "
		    "input to each stage, go to the stage so", path, G * P));
	if (p.threads > 1 && p.dev.padded())
		throw std::runtime_error(std::format("plan {}: padding counts one thread's CPU: threads 1 with a pad line", path));
	// the device's numbers are the plan's (emulator/devices.py), none taken for granted here
	if (p.dev.padded() && !(cache_kib > 0 && p.dev.gbs > 0))
		throw std::runtime_error(std::format("plan {}: a pad line needs the device's bandwidth and cache_kib (each above 0)", path));
	if (p.dev.core.on() && !p.dev.padded())
		throw std::runtime_error(std::format("plan {}: a core line needs a pad line (the device's compute waits behind its core's high work)", path));
	if (p.dev.storage.mbs < 0 || p.dev.storage.ms < 0)
		throw std::runtime_error(std::format("plan {}: storage_mbs and storage_ms 0 or more", path));
	if (!(p.dilation >= 1) || (p.dilation != 1 && !p.log_t0))
		throw std::runtime_error(std::format("plan {}: a dilation of 1 or more, and with log_t0 (the device's clock is the host's from then)", path));
	p.layout = ring_layout(G, P, N, store, 0);
	if (std::count(racks.begin(), racks.end(), -1) != 0 && std::count(racks.begin(), racks.end(), -1) != N)
		throw std::runtime_error(std::format("plan {}: a rack on every node line or on none", path));
	if (N > 0 && racks[0] >= 0)
		p.layout.set_racks(racks);
	if (!(link_mbit > 0))
		throw std::runtime_error(std::format("plan {}: link_mbit above 0", path));
	if (!(link_delay_ms >= 0))
		throw std::runtime_error(std::format("plan {}: link_delay_ms 0 or more", path));
	p.link.mbit = link_mbit;
	p.link.datagram_max = datagram_max;
	p.link.delay_ms = link_delay_ms;
	p.link.core = p.dev.core;
	p.set.n_ctx = n_ctx;
	for (const auto &[n, v] : sets)
		if (!set_setting(p.set, n, v))
			throw std::runtime_error(std::format("plan {}: no setting {}, or {} is not a value of it", path, n, v));
	const int most = (int)(max_datagram - sizeof(MsgHeader));	// a datagram's data, at most
	if (p.link.datagram_max < 1 || p.link.datagram_max > most)
		throw std::runtime_error(std::format("plan {}: datagram_max 1 to {}", path, most));
	return p;
}

std::string multicast_group(int g)
{
	return std::format("239.193.{}.{}", (g + 1) / 256, (g + 1) % 256);
}

bool plan_address(const RunPlan &p, int e, std::string &ip, int &port)
{
	const int n = p.layout.device_of(e);
	if (n < 0 || n >= (int)p.addr.size())
		return false;
	ip = p.addr[(size_t)n].first;
	port = p.addr[(size_t)n].second + (p.layout.is_coordinator(e) ? coordinator_port_offset : 0);
	return true;
}

}	// namespace runtime
