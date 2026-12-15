// compute-node --plan <file> --id <n>: node n of a run (run_plan.h). Its protocol (protocol/) on
// a real network (endpoint.h), the model (compute.h) and a storage that outlives the process
// (disk_storage.h). It runs until it is killed, or asked to end (SIGINT, SIGTERM, SIGHUP: it then writes its counts,
// ends its threads and what its storage still had to write, and exits 0). SIGUSR1: its counts, now.
#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>

#include "base/util.h"
#include "protocol/node/node.h"
#include "runtime/node/budget.h"
#include "runtime/node/compute.h"
#include "runtime/node/fetch.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/node/mem.h"
#include "runtime/process.h"
#include "runtime/node/rows.h"
#include "runtime/node/disk_storage.h"

using namespace base;
using namespace model;
using namespace protocol;

namespace runtime {

namespace {

// A request that has not gone on for a second, once a second: how far it is and what it waits
// for, as the simulation tells of a node left behind (a value: kind.all-reduce@shard/step, and who said no).
struct StallReport {
	std::map<uint32_t, std::pair<int64_t, uint64_t>> seen;	// by request: attempt and step, since when

	void check(const Node &protocol, uint64_t t, Endpoint &net)
	{
		std::erase_if(seen, [&](const auto &e) { return !protocol.requests().count(e.first); });
		for (const auto &[k, c] : protocol.requests()) {
			if (t - c.clients.last > ms_ns(protocol.set.gone_ms))	// no client asks about it now
				continue;
			const int64_t at = ((int64_t)attempt_count(c.attempt) << 32) + (c.state.held() ? c.state.done() : NO_STATE);
			auto it = seen.find(k);
			if (it == seen.end() || it->second.first != at) {
				seen[k] = { at, t };
				continue;
			}
			const uint64_t since = it->second.second;
			if (c.shape.last() >= 0 && c.state.done() >= c.shape.last())
				continue;
			if (t - since < 1000000000ULL)
				continue;
			char buf[640];
			snprintf(buf, sizeof(buf), "node %d: request %u still for %.1f s at %s", protocol.id, k, (t - since) / 1e9,
				 protocol.describe_wait(c).c_str());
			net.log(buf);
		}
	}
};

// its stage's budget, item by item (MiB), for the log
std::string budget_line(const NodeBudget &n, const Budget &b)
{
	auto mib = [](uint64_t x) { return x / 1048576.0; };
	char s[600];
	snprintf(s, sizeof(s),
		 "budget of stage %d (layers %d-%d): weights %.2f, state %.2f, values kept %.2f, in flight %.2f, graphs %.2f, "
		 "network %.2f, checkpoints %.2f, scratch %.2f, fixed %.2f, page tables %.2f: running %.2f; loading %.2f "
		 "(load buffers %.2f); peak %.2f MiB; chunks_in_flight %d, steps_in_flight %d, chunks_kept %d",
		 n.g, n.first, n.last, mib(n.stage.held), mib(n.stage.state), mib(n.values_kept), mib(n.values_in_flight),
		 mib(n.graphs), mib(n.network), mib(n.checkpoints), mib(n.stage.scratch), mib(n.fixed), mib(n.pages()),
		 mib(n.running()), mib(n.loading()), mib(n.stage.load.bytes()), mib(n.peak()), b.chunks_in_flight,
		 b.steps_in_flight, b.chunks_kept);
	if (!b.memory)
		return std::string(s) + " (the plan says no memory: nothing refused)";
	return s + strf(" of %.2f", mib(b.memory));
}

} // namespace

}	// namespace runtime

using namespace runtime;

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
			die("usage: compute-node --plan <file> --id <n>");
	}
	if (plan_path.empty() || id < 0)
		die("usage: compute-node --plan <file> --id <n>");
	process_setup();
	tight_malloc();
	RunPlan read = read_plan(plan_path);
	// the stages whose layers read a table, by the division of the plan's budget (the model's metadata opened):
	// their nodes hold those tables, or ask for their rows (Layout::table_stages)
	read.lay.table_stages = plan_budget(read).table_stages;
	const RunPlan plan = std::move(read);
	if (id >= plan.lay.N)
		die("node %d: the plan has %d nodes", id, plan.lay.N);
	if (plan.log_t0)
		log_since(plan.log_t0);
	Loop loop;
	std::unique_ptr<Node> protocol;
	Endpoint net(plan, id, plan.addr[id].first, plan.addr[id].second, loop,
		     [&protocol](Msg &&m) { protocol->message(now_ns(), std::move(m)); });
	DiskStorage disk(plan.dir, id, plan.lay.stores[id], plan.dev.storage);
	const std::string me = "node " + std::to_string(id) + ": ";
	disk.log = [&net, me](const std::string &s) { net.log(me + s); };
	disk.read_done = [&loop, &protocol](uint32_t r, int q, int32_t st, bool ok, std::vector<char> &&data) {
		auto d = std::make_shared<std::vector<char>>(std::move(data));
		loop.post([&protocol, r, q, st, ok, d] { protocol->checkpoint_read_done(now_ns(), r, q, st, ok, std::move(*d)); });
	};
	disk.written_done = [&loop, &protocol](uint32_t r, int q, int32_t st) {
		loop.post([&protocol, r, q, st] { protocol->checkpoint_written(now_ns(), r, q, st); });
	};
	loop.log_slow(me, [&net](const std::string &s) { net.log(s); });
	double pace = 0;	// a shard it sends: read from its storage, and on one host the link
	for (double r : { plan.dev.storage.mbs, plan.fetch_mbs })
		if (r > 0)
			pace = pace > 0 ? std::min(pace, r) : r;
	ShardServer shards(plan.addr[id].first, plan.addr[id].second + FETCH_PORT_OFFSET, pace,
			   [&disk](int q) { return disk.holds(q); });
	RealCompute cmp(plan, id, loop, net, disk);
	// the tables' rows, given to the nodes on a shard of a stage that reads them that do not hold them, when this one
	// holds some (rows.h)
	std::unique_ptr<RowServer> rows;
	if (plan.lay.holds_tables(id))
		rows = std::make_unique<RowServer>(plan.addr[id].first, plan.addr[id].second + ROWS_PORT_OFFSET, cmp.paths(),
						   cmp.tables(), plan.dev.storage);
	// its memory by the plan (runtime/node/budget.h): a plan it does not fit is refused, here too
	const Budget &budget = cmp.budget();
	const NodeBudget &nb = budget.node.at(plan.lay.stage(plan.lay.home(id)));
	disk.max_unwritten = checkpoints_unwritten_max(plan.lay.store, budget.checkpoint_most);
	net.log(me + budget_line(nb, budget));
	if (const std::string why = budget.refusal(); !why.empty())
		die("node %d: %s (model-info --budget)", id, why.c_str());
	// what fits in flight and kept (layout_budget): the protocol keeps to it, and the sockets' buffers are the
	// budget's. The chunks kept are also those between a prompt's checkpoints: every node's budget is the plan's,
	// so every shard takes them at the same steps (The checkpoint, protocol/node/node_states.cpp)
	Settings set = plan.set;
	set.chunks_in_flight = budget.chunks_in_flight;
	set.steps_in_flight = budget.steps_in_flight;
	set.chunks_kept = budget.chunks_kept;
	net.bufs = budget.udp;
	if (const std::string why = udp_bufs_short(net.bufs); !why.empty())	// the host's limit, not the plan's
		die("node %d: %s", id, why.c_str());
	protocol = std::make_unique<Node>(plan.lay, plan.link, set, id, net, cmp, disk);
	net.on_wake = [&protocol] { protocol->woken(now_ns()); };
	cmp.protocol = protocol.get();
	net.log(me + "incarnation " + std::to_string(disk.incarnation) + ", " + std::to_string(disk.held.size()) + " checkpoints in storage");
	if (plan.break_sum)
		net.log(me + "broken on purpose: break_sum " + std::to_string(plan.break_sum));
	net.start();
	shards.start();
	if (rows)
		rows->start();
	protocol->start(now_ns(), disk.incarnation, disk.shards(), disk.held);
	uint64_t last_counts = now_ns(), last_stalls = now_ns();
	bool counts_asked = false;	// experiments.run asks for them before it ends the run
	int ended_by = 0;
	loop.on_signal([&](int sig) {
		if (ends_process(sig)) {
			ended_by = sig;
			loop.stop();
		} else if (sig == SIGUSR1)
			counts_asked = true;
	});
	auto counts = [&] {	// its counts lines (log.h): the network's, the protocol's, the steps'
		last_counts = now_ns();
		net.log(me + net.counts_line());
		CountsLine p("protocol");
		p.add(protocol->counts());
		net.log(me + p.s);
		net.log(me + cmp.counts_line());
	};
	StallReport stalls;
	loop.run(protocol->tick_ns(), [&] {
		protocol->tick(now_ns());
		if (now_ns() - last_counts > 10000000000ULL || counts_asked) {	// every 10 s, or asked
			counts_asked = false;
			counts();
		}
		if (now_ns() - last_stalls >= 1000000000ULL) {
			last_stalls = now_ns();
			stalls.check(*protocol, last_stalls, net);
		}
	});
	process_ending();
	net.log(me + "asked to end (" + strsignal(ended_by) + ")");
	counts();
	return 0;	// its threads ended, its storage written, as what holds them goes (RowServer, RealCompute, ShardServer,
			// DiskStorage)
}
