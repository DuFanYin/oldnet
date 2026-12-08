#include "plan.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "util.h"

Plan read_plan(const std::string &path)
{
	Plan p;
	FILE *f = fopen(path.c_str(), "r");
	if (!f)
		die("cannot read the plan %s", path.c_str());
	char line[1024];
	while (fgets(line, sizeof(line), f)) {
		char key[64], a[512], ip[64];
		NodeSpec n;
		int used = 0;
		if (sscanf(line, "node %d %63s %d%n", &n.id, ip, &n.port, &used) == 3) {
			n.ip = ip;
			n.part.first = -1;		// nothing unless listed
			n.part.head_lo = n.part.head_hi = 0;
			const char *rest = line + used;
			char what[16];
			int k = 0;
			while (sscanf(rest, "%15s%n", what, &k) == 1) {
				const std::string w = what;
				const int want = w == "split" ? 3 : w == "copy" || w == "leaf" ? 1 : 2;	// numbers after it
				long long x[3] = {};
				int got = 0, used2 = 0;
				const char *q = rest + k;
				for (; got < want && sscanf(q, "%lld%n", &x[got], &used2) == 1; got++)
					q += used2;
				if (got != want)
					break;
				rest = q;
				if (w == "layers") {
					n.part.first = x[0];
					n.part.last = x[1];
				} else if (w == "head") {
					n.part.head_lo = x[0];
					n.part.head_hi = x[1];
				} else if (w == "split") {
					n.group = x[0];
					n.part.rank = x[1];
					n.part.P = x[2];
				} else if (w == "copy") {
					n.copy = x[0];
				} else if (w == "leaf") {
					n.leaf = x[0];
				} else
					die("%s: node %d: unknown %s", path.c_str(), n.id, what);
			}
			std::string left = rest;
			left.erase(0, left.find_first_not_of(" \t\n"));
			left.erase(left.find_last_not_of(" \t\n") + 1);
			if (!left.empty())
				die("%s: node %d: cannot read \"%s\" (expected leaf <l>, layers <a> <b>, head <lo> <hi>, split <g> "
				    "<r> <P>, copy <k>)", path.c_str(), n.id, left.c_str());
			if (n.id != (int)p.nodes.size())
				die("%s: nodes must be listed in order", path.c_str());
			p.nodes.push_back(n);
		} else if (sscanf(line, "%63s %511s", key, a) == 2) {
			std::string k = key;
			if (k == "model")
				p.model = a;
			else if (k == "ctx")
				p.ctx = atoi(a);
			else if (k == "threads")
				p.threads = atoi(a);
			else if (k == "trace")
				p.trace_dir = a;
			else if (k == "pad") {
				if (sscanf(line, "%*s %lf %lf %lf", &p.pad_ops, &p.pad_sw, &p.pad_bw) != 3 || p.pad_ops < 0 ||
				    p.pad_sw < 0 || p.pad_bw <= 0)
					die("%s: pad <ops> <sw> <GB/s>: two factors of 0 or more, the node's bandwidth", path.c_str());
			} else if (k == "store") {
				p.store = atoi(a);
				if (p.store < 1)
					die("%s: store <c>", path.c_str());
			} else if (k == "storage") {
				p.storage_mbs = atof(a);
			} else if (k == "netcopy") {
				p.netcopy_mbs = atof(a);
			} else if (k == "target") {
				p.target = atoi(a);
			} else if (k == "beat") {
				p.beat_ms = atof(a);
				if (p.beat_ms <= 0)
					die("%s: beat <ms>", path.c_str());
			} else if (k == "multicast") {
				p.multicast_port = atoi(a);
				if (p.multicast_port <= 0 || p.multicast_port > 65535)
					die("%s: multicast <port>", path.c_str());
			} else if (k[0] != '#')
				die("%s: unknown key %s", path.c_str(), key);
		}
	}
	fclose(f);
	if (p.model.empty() || p.nodes.empty())
		die("%s: needs a model and nodes", path.c_str());
	// copies (the design notes): positions are the nodes of copy 0, in order; copy k of
	// position s is node k * positions + s and holds what s holds
	while (p.positions < (int)p.nodes.size() && p.nodes[p.positions].copy == 0)
		p.positions++;
	if (p.nodes.size() % p.positions)
		die("%s: %zu nodes for %d positions: every position needs the same number of copies", path.c_str(),
		    p.nodes.size(), p.positions);
	p.copies = p.nodes.size() / p.positions;
	for (const NodeSpec &n : p.nodes) {
		const NodeSpec &o = p.nodes[n.id % p.positions];
		if (n.copy != n.id / p.positions || n.group != o.group || n.part.first != o.part.first ||
		    n.part.last != o.part.last || n.part.head_lo != o.part.head_lo || n.part.head_hi != o.part.head_hi ||
		    n.part.P != o.part.P || n.part.rank != o.part.rank)
			die("%s: node %d: expected copy %d of node %d, holding what it holds", path.c_str(), n.id,
			    n.id / p.positions, o.id);
	}
	if (p.copies > 1 && p.nodes[0].group < 0)
		die("%s: copies need split layers", path.c_str());
	if (p.target < 1)
		p.target = p.copies;
	if (p.target > p.copies)
		die("%s: target %d hot copies, the plan has %d", path.c_str(), p.target, p.copies);
	return p;
}

std::string multicast_group(int g)
{
	if (g < 0 || g > 65534)
		die("multicast: group %d, at most 65535 groups", g);
	return strf("239.193.%d.%d", (g + 1) >> 8, (g + 1) & 255);
}

namespace {

// Who does what in a plan, checked against the model: the layers in order over nodes 0..n_stages-1,
// the rows of the head in order over `heads`, which is the last node with layers alone (it holds
// all rows) or nodes after it with no layers.
struct Roles {
	int n_stages = 0;
	std::vector<int> heads;
	int P = 1;				// split layers: nodes per layer
	std::vector<std::vector<int>> groups;	// split layers: the nodes of each group, by rank
};

// split layers: groups of P nodes in order (node id = group * P + rank), each with the same layers,
// the groups' layers in order; the last group's nodes hold the head's rows in rank order
Roles split_roles(const Plan &plan, int n_layer, int64_t n_vocab)
{
	Roles r;
	r.P = plan.nodes[0].part.P;
	if (r.P < 2)
		die("plan: split layers over %d node(s): at least 2 (one is a pipeline)", r.P);
	int next_layer = 0;
	const std::vector<NodeSpec> pos(plan.nodes.begin(), plan.nodes.begin() + plan.positions);
	for (const NodeSpec &n : pos) {
		const Part &p = n.part;
		const int g = n.id / r.P, rank = n.id % r.P;
		if (n.group != g || p.rank != rank || p.P != r.P || p.first < 0)
			die("plan: node %d: split %d %d %d, layers %d-%d; expected group %d rank %d of %d, with layers", n.id,
			    n.group, p.rank, p.P, p.first, p.last, g, rank, r.P);
		if (rank == 0) {
			if (p.first != next_layer || p.last < p.first || p.last >= n_layer)
				die("plan: group %d: layers %d-%d, expected from layer %d", g, p.first, p.last, next_layer);
			next_layer = p.last + 1;
			r.groups.push_back({});
		} else if (p.first != plan.nodes[n.id - rank].part.first || p.last != plan.nodes[n.id - rank].part.last)
			die("plan: node %d: the layers of its group's rank 0", n.id);
		r.groups.back().push_back(n.id);
	}
	if (next_layer != n_layer || plan.positions % r.P)
		die("plan: layers end at %d of %d, %d positions in groups of %d", next_layer, n_layer, plan.positions, r.P);
	int64_t next_row = 0;
	for (const NodeSpec &n : pos) {
		const bool rows = n.part.head_lo < n.part.head_hi, last = n.group == (int)r.groups.size() - 1;
		if (rows != last || (rows && n.part.head_lo != next_row))
			die("plan: node %d: rows %lld-%lld; the last group's nodes hold the rows in order from %lld", n.id,
			    (long long)n.part.head_lo, (long long)n.part.head_hi, (long long)next_row);
		if (rows) {
			r.heads.push_back(n.id);
			next_row = n.part.head_hi;
		}
	}
	if (next_row != n_vocab)
		die("plan: rows end at %lld of %lld", (long long)next_row, (long long)n_vocab);
	r.n_stages = plan.positions;
	return r;
}

Roles roles(const Plan &plan, int n_layer, int64_t n_vocab)
{
	if (plan.nodes[0].group >= 0)
		return split_roles(plan, n_layer, n_vocab);
	Roles r;
	int next_layer = 0;
	int64_t next_row = 0;
	for (const NodeSpec &n : plan.nodes) {
		const Part &p = n.part;
		const bool layers = p.first >= 0, rows = p.head_lo < p.head_hi;
		if (n.group >= 0)
			die("plan: node %d has split layers, node 0 does not", n.id);
		if (!layers && !rows)
			die("plan: node %d has neither layers nor rows of the head", n.id);
		if (layers) {
			if (r.n_stages != n.id || p.first != next_layer || p.last < p.first || p.last >= n_layer)
				die("plan: node %d: layers %d-%d, expected the nodes with layers first, in order from layer %d",
				    n.id, p.first, p.last, next_layer);
			r.n_stages++;
			next_layer = p.last + 1;
		}
		if (rows) {
			if (p.head_lo != next_row || p.head_hi > n_vocab)
				die("plan: node %d: rows %lld-%lld, expected rows in order from %lld", n.id, (long long)p.head_lo,
				    (long long)p.head_hi, (long long)next_row);
			if (layers && !(p.last == n_layer - 1 && p.head_lo == 0 && p.head_hi == n_vocab))
				die("plan: node %d: a node with layers holds the head only with the last layer and all rows", n.id);
			r.heads.push_back(n.id);
			next_row = p.head_hi;
		}
	}
	if (next_layer != n_layer || next_row != n_vocab)
		die("plan: layers end at %d of %d, rows at %lld of %lld", next_layer, n_layer, (long long)next_row,
		    (long long)n_vocab);
	return r;
}

} // namespace

Links plan_links(const Plan &plan, int id, int n_layer, int64_t n_vocab, bool has_layers, bool has_head)
{
	const Roles ro = roles(plan, n_layer, n_vocab);
	Links k;
	k.n_heads = ro.heads.size();
	k.pos = id % plan.positions;
	k.copy = id / plan.positions;
	for (int c = 0; c < plan.copies; c++)
		if (c != k.copy)
			k.copies.push_back(c * plan.positions + k.pos);
	id = k.pos;			// a copy's links are its position's
	const NodeSpec &me = plan.nodes[id];
	if (me.group < 0) {
		if (has_layers && id < ro.n_stages - 1)
			k.next = id + 1;
		if (id == ro.n_stages - 1 && !has_head)
			k.heads = ro.heads;
		return k;
	}
	k.P = ro.P;
	k.rank = me.part.rank;
	for (int p : ro.groups[me.group])
		if (p != id)
			k.peers.push_back(p);
	if (me.group + 1 < (int)ro.groups.size())
		k.next = ro.groups[me.group + 1][k.rank];
	if (id == 0)
		k.followers = k.peers;
	k.follower = me.group == 0 && id != 0;
	return k;
}
