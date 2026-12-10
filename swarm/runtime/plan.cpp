#include "swarm/runtime/plan.h"

#include <cstdio>
#include <fstream>
#include <sstream>

#include "model/util.h"

Plan read_plan(const std::string &path)
{
	std::ifstream f(path);
	if (!f)
		die("cannot read the plan %s", path.c_str());
	Plan p;
	int G = 0, P = 0, N = 0, store = 1, leaf_size = 0;
	std::vector<std::pair<std::string, std::string>> sets;
	std::string line;
	while (std::getline(f, line)) {
		std::istringstream in(line);
		std::string k;
		if (!(in >> k) || k[0] == '#')
			continue;
		if (k == "model")
			in >> p.model;
		else if (k == "dir")
			in >> p.dir;
		else if (k == "layout")
			in >> G >> P >> N;
		else if (k == "store")
			in >> store;
		else if (k == "leaf_size")
			in >> leaf_size;
		else if (k == "set") {
			std::string n, v;
			in >> n >> v;
			sets.push_back({ n, v });
		} else if (k == "ctx")
			in >> p.ctx;
		else if (k == "threads")
			in >> p.threads;
		else if (k == "pad")
			in >> p.pad_ops >> p.pad_sw >> p.pad_bw;
		else if (k == "multicast") {
			int loop = 0;
			in >> p.multicast_port >> p.multicast_ttl >> loop;
			p.multicast_loop = loop != 0;
		} else if (k == "storage_mbs")
			in >> p.storage_mbs;
		else if (k == "netcopy_mbs")
			in >> p.netcopy_mbs;
		else if (k == "node") {
			int id, port;
			std::string ip;
			in >> id >> ip >> port;
			if (id != (int)p.addr.size())
				die("plan %s: node %d out of order", path.c_str(), id);
			p.addr.push_back({ ip, port });
		} else
			die("plan %s: unknown line: %s", path.c_str(), line.c_str());
		if (in.fail())
			die("plan %s: bad line: %s", path.c_str(), line.c_str());
	}
	if (G < 1 || P < 1 || N < 1 || (int)p.addr.size() != N || p.model.empty() || p.dir.empty())
		die("plan %s: needs model, dir, layout G P N and N node lines", path.c_str());
	p.lay = ring_layout(G, P, N, store, leaf_size);
	for (const auto &[n, v] : sets)
		if (!set_setting(p.lay.set, n, v))
			die("plan %s: no setting %s", path.c_str(), n.c_str());
	return p;
}

Part seat_part(const Layout &lay, int q, int n_layer, int64_t n_vocab)
{
	const int g = lay.group(q), k = lay.rank(q);
	Part part;
	part.first = n_layer * g / lay.G;
	part.last = n_layer * (g + 1) / lay.G - 1;
	if (part.first > part.last)
		die("%d groups for %d layers: group %d has none", lay.G, n_layer, g);
	part.P = lay.P;
	part.rank = k;
	if (lay.last_group(q)) {
		part.head_lo = n_vocab * k / lay.P;
		part.head_hi = n_vocab * (k + 1) / lay.P;
	} else
		part.head_lo = part.head_hi = 0;
	return part;
}

std::string multicast_group(int g)
{
	char s[32];
	snprintf(s, sizeof(s), "239.193.%d.%d", (g + 1) / 256, (g + 1) % 256);
	return s;
}
