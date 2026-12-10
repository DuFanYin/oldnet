// swarm-node --plan <file> --id <n>: node n of a run (plan.h). Its protocol core (swarm/core/) on
// a real network (endpoint.h), the model (compute.h) and a storage that outlives the process
// (store.h). It runs until it is killed.
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>

#include "model/util.h"
#include "swarm/core/core.h"
#include "swarm/runtime/compute.h"
#include "swarm/runtime/endpoint.h"
#include "swarm/runtime/store.h"

namespace {

struct NodeIo : Io {
	Endpoint &net;
	RealCompute &cmp;
	DiskStore &disk;
	NodeIo(Endpoint &n, RealCompute &c, DiskStore &d) : net(n), cmp(c), disk(d) {}

	void send(int to, Msg &&m) override { net.send(to, std::move(m)); }
	void datagram(int to, Msg &&m) override { net.datagram(to, std::move(m)); }
	void multicast(Msg &&m) override { net.multicast(std::move(m)); }
	void log(const std::string &line) override { net.log(line); }

	void compute(Job &&j) override { cmp.compute(std::move(j)); }
	std::vector<char> sum(uint32_t conv, int32_t step, uint32_t sync, std::vector<std::vector<char>> &&parts) override
	{
		return cmp.sum(conv, step, sync, std::move(parts));
	}
	void sum_in(uint32_t conv, uint32_t gen, int32_t step, uint32_t sync, std::vector<char> &&s) override
	{
		cmp.sum_in(conv, gen, step, sync, std::move(s));
	}
	void forget(uint32_t conv) override { cmp.forget(conv); }
	void snapshot(uint32_t conv, uint32_t gen) override { cmp.snapshot(conv, gen); }
	void restore(uint32_t conv, uint32_t gen, int32_t n_past, std::vector<char> &&blob) override
	{
		cmp.restore(conv, gen, n_past, std::move(blob));
	}
	void load(int seat, int from, uint32_t epoch) override { cmp.load(seat, from, epoch); }
	void unstore(int seat) override { cmp.unstore(seat); }

	void save_put(uint32_t conv, int seat, int32_t step, const std::vector<char> &d) override
	{
		disk.save_put(conv, seat, step, d);
	}
	bool save_get(uint32_t conv, int seat, int32_t step, std::vector<char> &d) override
	{
		return disk.save_get(conv, seat, step, d);
	}
	void save_drop(uint32_t conv, int seat, int32_t step) override { disk.save_drop(conv, seat, step); }
};

// A conversation that has not gone on for a second, once a second: how far it is and what it waits
// for, as the drill tells of a node left behind (a value: kind.sync@seat/step, and who said no).
struct Stalls {
	std::map<uint32_t, std::pair<int64_t, uint64_t>> seen;	// by conversation: round and step, since when

	void check(const Core &core, uint64_t t, Endpoint &net)
	{
		for (const auto &[k, c] : core.convs) {
			const int64_t at = ((int64_t)round_count(c.round) << 32) + (c.has_state ? c.done : NO_STATE);
			auto it = seen.find(k);
			if (it == seen.end() || it->second.first != at) {
				seen[k] = { at, t };
				continue;
			}
			const uint64_t since = it->second.second;
			if (c.last >= 0 && c.done >= c.last)
				continue;
			if (t - since < 1000000000ULL)
				continue;
			std::string w;
			for (const Name &b : c.block) {
				char one[64];
				snprintf(one, sizeof(one), " %d.%d@%d/%d[", b.kind, b.sync, b.at, b.step);
				w += one;
				auto no = c.no.find(b);
				if (no != c.no.end())
					for (const auto &[x, a] : no->second)
						w += std::to_string(x) + ":" + std::to_string((int)a) + " ";
				w += "]";
				if (w.size() > 240)
					break;
			}
			char buf[400];
			snprintf(buf, sizeof(buf), "node %d: conversation %u still at round %llu step %d%s for %.1f s (%s%s%s, sync %d, last group at %d, waits for%s)",
				 core.id, k, (unsigned long long)round_count(c.round), c.done, c.has_state ? "" : " (no state)",
				 (t - since) / 1e9, c.computing ? "computing" : "between steps", c.wide ? ", asking everyone" : "",
				 c.stuck ? ", at a dead end" : "", c.sync, c.top, w.c_str());
			net.log(buf);
		}
	}
};

} // namespace

int main(int argc, char **argv)
{
	std::string plan_path;
	int id = -1;
	for (int i = 1; i + 1 < argc; i += 2) {
		const std::string a = argv[i];
		if (a == "--plan")
			plan_path = argv[i + 1];
		else if (a == "--id")
			id = atoi(argv[i + 1]);
		else
			die("usage: swarm-node --plan <file> --id <n>");
	}
	if (plan_path.empty() || id < 0)
		die("usage: swarm-node --plan <file> --id <n>");
	signal(SIGPIPE, SIG_IGN);
	const Plan plan = read_plan(plan_path);
	if (id >= plan.lay.N)
		die("node %d: the plan has %d nodes", id, plan.lay.N);
	Loop loop;
	std::unique_ptr<Core> core;
	Endpoint net(plan, id, plan.addr[id].first, plan.addr[id].second, loop,
		     [&core](Msg &&m) { core->message(now_ns(), std::move(m)); });
	DiskStore disk(plan.dir, id, plan.lay.stores[id]);
	RealCompute cmp(plan, id, loop, net, disk);
	NodeIo io(net, cmp, disk);
	core = std::make_unique<Core>(plan.lay, id, io);
	cmp.core = core.get();
	net.log("node " + std::to_string(id) + ": incarnation " + std::to_string(disk.inc) + ", " +
		std::to_string(disk.held.size()) + " saves in storage");
	net.start();
	core->start(now_ns(), disk.inc, disk.stores, disk.held);
	uint64_t last_counts = now_ns(), last_stalls = now_ns();
	Stalls stalls;
	loop.run(core->tick_ns(), [&] {
		core->tick(now_ns());
		if (now_ns() - last_counts > 10000000000ULL) {	// every 10 s
			last_counts = now_ns();
			net.log("node " + std::to_string(id) + ": " + net.counts_line());
		}
		if (now_ns() - last_stalls >= 1000000000ULL) {
			last_stalls = now_ns();
			stalls.check(*core, last_stalls, net);
		}
	});
	return 0;
}
