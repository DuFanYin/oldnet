// swarm-node --plan <file> --id <n>: node n of a run (plan.h). Its protocol core (swarm/core/) on
// a real network (endpoint.h), the model (compute.h) and a storage that outlives the process
// (store.h). It runs until it is killed.
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>

#include "model/util.h"
#include "swarm/core/core.h"
#include "swarm/runtime/compute.h"
#include "swarm/runtime/copy.h"
#include "swarm/runtime/endpoint.h"
#include "swarm/runtime/mem.h"
#include "swarm/runtime/store.h"

namespace {

// A conversation that has not gone on for a second, once a second: how far it is and what it waits
// for, as the drill tells of a node left behind (a value: kind.sync@seat/step, and who said no).
struct Stalls {
	std::map<uint32_t, std::pair<int64_t, uint64_t>> seen;	// by conversation: round and step, since when

	void check(const Core &core, uint64_t t, Endpoint &net)
	{
		std::erase_if(seen, [&](const auto &e) { return !core.convs.count(e.first); });
		for (const auto &[k, c] : core.convs) {
			if (t - c.last_client > core.lay.ns(core.set.gone_ms))	// no client asks about it now
				continue;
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
			char buf[640];
			snprintf(buf, sizeof(buf), "node %d: conversation %u still for %.1f s at %s", core.id, k, (t - since) / 1e9,
				 core.describe_wait(c).c_str());
			net.log(buf);
		}
	}
};

// SIGUSR1: the counts now (lab.rt asks for them before it ends the run)
std::atomic<bool> counts_asked{ false };
void ask_counts(int) { counts_asked = true; }

// what the core sent of values and asked for (Core::Counts), and the most bytes of values it kept
std::string core_counts(const Core &k)
{
	const Core::Counts &c = k.counts;
	char b[600];
	snprintf(b, sizeof(b),
		 "values pushed %llu (%llu bytes), by rule L %llu (%llu bytes) in %llu times; answered %llu (%llu bytes); "
		 "saves pushed %llu (%llu bytes), answered %llu (%llu bytes); asks %llu (at once %llu times; names: parts %llu, "
		 "inputs %llu, tokens %llu); said no %llu; values kept at most %llu bytes",
		 (unsigned long long)c.pushed, (unsigned long long)c.pushed_bytes, (unsigned long long)c.pushed_extra,
		 (unsigned long long)c.pushed_extra_bytes, (unsigned long long)c.late, (unsigned long long)c.answered,
		 (unsigned long long)c.answered_bytes, (unsigned long long)c.saves_pushed, (unsigned long long)c.saves_pushed_bytes,
		 (unsigned long long)c.saves_answered, (unsigned long long)c.saves_answered_bytes, (unsigned long long)c.asks,
		 (unsigned long long)c.asks_at_once, (unsigned long long)c.asked_parts, (unsigned long long)c.asked_inputs,
		 (unsigned long long)c.asked_tokens, (unsigned long long)c.said_no, (unsigned long long)k.held_most);
	return b;
}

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
	tight_malloc();
	signal(SIGPIPE, SIG_IGN);
	signal(SIGUSR1, ask_counts);
	const Plan plan = read_plan(plan_path);
	if (id >= plan.lay.N)
		die("node %d: the plan has %d nodes", id, plan.lay.N);
	Loop loop;
	std::unique_ptr<Core> core;
	Endpoint net(plan, id, plan.addr[id].first, plan.addr[id].second, loop,
		     [&core](Msg &&m) { core->message(now_ns(), std::move(m)); });
	DiskStore disk(plan.dir, id, plan.lay.stores[id]);
	const std::string me = "node " + std::to_string(id) + ": ";
	disk.log = [&net, me](const std::string &s) { net.log(me + s); };
	loop.slow_ns = 300000000;
	loop.on_slow = [&net, me](uint64_t ns, bool tick) {
		char buf[96];
		snprintf(buf, sizeof(buf), "the loop's thread held %.3f s by one %s", ns / 1e9, tick ? "tick" : "event");
		net.log(me + buf);
	};
	double pace = 0;	// a share it sends: read from its storage, and on one host the link
	for (double r : { plan.storage_mbs, plan.netcopy_mbs })
		if (r > 0)
			pace = pace > 0 ? std::min(pace, r) : r;
	ShareServer shares(plan.addr[id].first, plan.addr[id].second + COPY_PORT_OFFSET, pace,
			   [&disk](int q) { return disk.holds(q); });
	RealCompute cmp(plan, id, loop, net, disk);
	core = std::make_unique<Core>(plan.lay, id, net, cmp, disk);
	cmp.core = core.get();
	net.log("node " + std::to_string(id) + ": incarnation " + std::to_string(disk.inc) + ", " +
		std::to_string(disk.held.size()) + " saves in storage");
	if (plan.break_sum)
		net.log("node " + std::to_string(id) + ": broken on purpose: break_sum " + std::to_string(plan.break_sum));
	net.start();
	shares.start();
	core->start(now_ns(), disk.inc, disk.stores, disk.held);
	uint64_t last_counts = now_ns(), last_stalls = now_ns();
	Stalls stalls;
	loop.run(core->tick_ns(), [&] {
		core->tick(now_ns());
		if (now_ns() - last_counts > 10000000000ULL || counts_asked.exchange(false)) {	// every 10 s, or asked
			last_counts = now_ns();
			net.log("node " + std::to_string(id) + ": " + net.counts_line());
			net.log("node " + std::to_string(id) + ": " + core_counts(*core));
			net.log("node " + std::to_string(id) + ": " + cmp.times_line());
		}
		if (now_ns() - last_stalls >= 1000000000ULL) {
			last_stalls = now_ns();
			stalls.check(*core, last_stalls, net);
		}
	});
	return 0;
}
