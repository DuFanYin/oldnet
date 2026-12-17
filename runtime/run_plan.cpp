#include "runtime/run_plan.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "base/util.h"
#include "runtime/net.h"

using namespace base;
using namespace protocol;

namespace runtime {

RunPlan read_plan(const std::string &path)
{
	std::ifstream f(path);
	if (!f)
		die("cannot read the plan %s", path.c_str());
	RunPlan p;
	int G = 0, P = 0, N = 0, store = 1, n_ctx = 2048, datagram_max = Link{}.datagram_max;
	double cache_kib = -1, link_mbit = Link{}.mbit, link_delay_ms = Link{}.delay_ms;
	std::vector<int> domains;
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
				die("plan %s: memory <MiB>: %s", path.c_str(), line.c_str());
			p.memory = (uint64_t)(mib * 1048576);
		}
		else if (k == "socket_max") {
			std::string more;
			if (!(in >> p.sock.rmem >> p.sock.wmem) || p.sock.rmem <= 0 || p.sock.wmem <= 0 || in >> more)
				die("plan %s: socket_max <rmem_max> <wmem_max>, bytes, each above 0: %s", path.c_str(), line.c_str());
			in.clear();	// nothing after the limits, as it must be
		} else if (k == "break_sum")
			in >> p.break_sum;
		else if (k == "threads")
			in >> p.threads;
		else if (k == "pad") {
			std::string more;
			if (!(in >> p.dev.ops >> p.dev.sw >> p.dev.gbs) || in >> more)
				die("plan %s: pad <ops> <sw> <GB/s>: %s", path.c_str(), line.c_str());
			in.clear();	// nothing after the bandwidth, as it must be
		} else if (k == "core") {
			std::string more;
			if (!(in >> p.dev.core.in >> p.dev.core.out >> p.dev.core.per_s) || in >> more)
				die("plan %s: core <in ns> <out ns> <per_s ns>: %s", path.c_str(), line.c_str());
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
					die("plan %s: graph_cap <MiB> or none: %s", path.c_str(), line.c_str());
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
					die("plan %s: division <first layers of stages 1 to G - 1, rising>: %s", path.c_str(), line.c_str());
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
			int d = -1;	// no domain given
			in >> id >> ip >> port;
			if (!in.fail()) {
				std::string sw;
				if (in >> sw) {
					char *end = nullptr;
					const long v = strtol(sw.c_str(), &end, 10);
					if (*end || v < 0 || v > 65535)
						die("plan %s: a node's domain, 0 or more: %s", path.c_str(), line.c_str());
					d = (int)v;
				} else
					in.clear();
			}
			if (id != (int)p.addr.size())
				die("plan %s: node %d out of order", path.c_str(), id);
			p.addr.push_back({ ip, port });
			domains.push_back(d);
		} else
			die("plan %s: unknown line: %s", path.c_str(), line.c_str());
		if (in.fail())
			die("plan %s: bad line: %s", path.c_str(), line.c_str());
	}
	if (G < 1 || P < 1 || N < 1 || (int)p.addr.size() != N || p.model.empty() || p.dir.empty())
		die("plan %s: needs model, dir, layout G P N and N node lines", path.c_str());
	if (!p.division.empty() && (int)p.division.size() != G - 1)
		die("plan %s: a division of %d stages: %d first layers, not %zu", path.c_str(), G, G - 1, p.division.size());
	if (G * P > 1 && p.multicast_port <= 0)
		die("plan %s: %d shards need multicast (a multicast line with a port): a stage's partial sums, and the head's "
		    "input to each stage, go to the stage so", path.c_str(), G * P);
	if (p.threads > 1 && p.dev.padded())
		die("plan %s: padding counts one thread's CPU: threads 1 with a pad line", path.c_str());
	// the device's numbers are the plan's (src/emulator/devices.py), none taken for granted here
	if (p.dev.padded() && !(cache_kib > 0 && p.dev.gbs > 0))
		die("plan %s: a pad line needs the device's bandwidth and cache_kib (each above 0)", path.c_str());
	if (p.dev.core.on() && !p.dev.padded())
		die("plan %s: a core line needs a pad line (the device's compute waits behind its core's high work)", path.c_str());
	if (p.dev.storage.mbs < 0 || p.dev.storage.ms < 0)
		die("plan %s: storage_mbs and storage_ms 0 or more", path.c_str());
	if (!(p.dilation >= 1) || (p.dilation != 1 && !p.log_t0))
		die("plan %s: a dilation of 1 or more, and with log_t0 (the device's clock is the host's from then)", path.c_str());
	p.lay = ring_layout(G, P, N, store, 0);
	if (std::count(domains.begin(), domains.end(), -1) != 0 && std::count(domains.begin(), domains.end(), -1) != N)
		die("plan %s: a domain on every node line or on none", path.c_str());
	if (N > 0 && domains[0] >= 0)
		p.lay.set_domains(domains);
	if (!(link_mbit > 0))
		die("plan %s: link_mbit above 0", path.c_str());
	if (!(link_delay_ms >= 0))
		die("plan %s: link_delay_ms 0 or more", path.c_str());
	p.link.mbit = link_mbit;
	p.link.datagram_max = datagram_max;
	p.link.delay_ms = link_delay_ms;
	p.link.core_in_us = p.dev.core.in / 1e3;
	p.link.core_out_us = p.dev.core.out / 1e3;
	p.set.n_ctx = n_ctx;
	for (const auto &[n, v] : sets)
		if (!set_setting(p.set, n, v))
			die("plan %s: no setting %s, or %s is not a value of it", path.c_str(), n.c_str(), v.c_str());
	if (const char *why = settings_conflict(p.set))
		die("plan %s: %s", path.c_str(), why);
	const int most = (int)(MAX_DATAGRAM - sizeof(MsgHeader));	// a datagram's data, at most
	if (p.link.datagram_max < 1 || p.link.datagram_max > most)
		die("plan %s: datagram_max 1 to %d", path.c_str(), most);
	return p;
}

std::string multicast_group(int g)
{
	char s[32];
	snprintf(s, sizeof(s), "239.193.%d.%d", (g + 1) / 256, (g + 1) % 256);
	return s;
}

bool plan_address(const RunPlan &p, int e, std::string &ip, int &port)
{
	const int n = p.lay.device_of(e);
	if (n < 0 || n >= (int)p.addr.size())
		return false;
	ip = p.addr[(size_t)n].first;
	port = p.addr[(size_t)n].second + (p.lay.is_client(e) ? CLIENT_PORT_OFFSET : 0);
	return true;
}

}	// namespace runtime
