// compute-node --plan <file> --id <n>: node n of a run (plan.h). Its protocol (protocol/) on
// a real network (endpoint.h), the model (compute.h) and a storage that outlives the process
// (store.h). It runs until it is killed, or asked to end (SIGINT, SIGTERM, SIGHUP: it then writes its counts,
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
#include "protocol/node.h"
#include "runtime/budget.h"
#include "runtime/compute.h"
#include "runtime/fetch.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/mem.h"
#include "runtime/process.h"
#include "runtime/store.h"

namespace {

// A request that has not gone on for a second, once a second: how far it is and what it waits
// for, as the simulation tells of a node left behind (a value: kind.all-reduce@shard/step, and who said no).
struct Stalls {
	std::map<uint32_t, std::pair<int64_t, uint64_t>> seen;	// by request: attempt and step, since when

	void check(const NodeProtocol &protocol, uint64_t t, Endpoint &net)
	{
		std::erase_if(seen, [&](const auto &e) { return !protocol.requests.count(e.first); });
		for (const auto &[k, c] : protocol.requests) {
			if (t - c.clients.last > protocol.lay.ns(protocol.set.gone_ms))	// no client asks about it now
				continue;
			const int64_t at = ((int64_t)attempt_count(c.attempt) << 32) + (c.state.held ? c.state.done : NO_STATE);
			auto it = seen.find(k);
			if (it == seen.end() || it->second.first != at) {
				seen[k] = { at, t };
				continue;
			}
			const uint64_t since = it->second.second;
			if (c.known.last >= 0 && c.state.done >= c.known.last)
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

// what the protocol sent of values and pulled (NodeProtocol::Counts), the most bytes of values it kept, and how
// far ahead of the last stage stage 0 began a prompt's chunks
std::string protocol_counts(const NodeProtocol &k)
{
	const NodeProtocol::Counts &c = k.counts;
	char b[2048];
	snprintf(b, sizeof(b),
		 "values pushed %llu (%llu bytes), by rule L %llu (%llu bytes) in %llu times; answered %llu (%llu bytes); "
		 "checkpoints pushed %llu (%llu bytes), answered %llu (%llu bytes); states given %llu (%llu bytes); pulls %llu (at once %llu times; names: partial sums %llu, "
		 "inputs %llu, tokens %llu); said no %llu; values kept at most %llu bytes; values put together from pieces %llu, "
		 "pieces again %llu, pieces that did not fit %llu; partial sums sent to nodes under another switch %llu (%llu bytes); "
		 "names asked about %llu, pulled by piece %llu; pieces given when pulled by piece or asked again of a checkpoint "
		 "or state %llu (%llu bytes); "
		 "rule L pushes to every taker %llu; a prompt's chunks begun ahead of the last stage at most %d; "
		 "asked only to say %llu; pieces taken %llu, for a value no "
		 "longer taken %llu; caught up %llu times; told of a value made %llu; pulled as lost by what came after them %llu; "
		 "a checkpoint's or state's pieces asked %llu times",
		 (unsigned long long)c.pushed, (unsigned long long)c.pushed_bytes, (unsigned long long)c.pushed_rule_l,
		 (unsigned long long)c.pushed_rule_l_bytes, (unsigned long long)c.rule_l_times, (unsigned long long)c.answered,
		 (unsigned long long)c.answered_bytes, (unsigned long long)c.checkpoints_pushed, (unsigned long long)c.checkpoints_pushed_bytes,
		 (unsigned long long)c.checkpoints_answered, (unsigned long long)c.checkpoints_answered_bytes,
		 (unsigned long long)c.states_given, (unsigned long long)c.states_given_bytes, (unsigned long long)c.pulls,
		 (unsigned long long)c.pulls_at_once, (unsigned long long)c.pulled_partials, (unsigned long long)c.pulled_inputs,
		 (unsigned long long)c.pulled_tokens, (unsigned long long)c.said_no, (unsigned long long)c.held_most,
		 (unsigned long long)c.pieces_whole, (unsigned long long)c.pieces_again, (unsigned long long)c.pieces_wrong,
		 (unsigned long long)c.pushed_away, (unsigned long long)c.pushed_away_bytes, (unsigned long long)c.asked,
		 (unsigned long long)c.pulled_pieces, (unsigned long long)c.repaired, (unsigned long long)c.repaired_bytes,
		 (unsigned long long)c.pushed_rule_l_all, c.chunks_ahead_most, (unsigned long long)c.asked_say,
		 (unsigned long long)c.pieces_taken,
		 (unsigned long long)c.pieces_not_taken, (unsigned long long)c.caught_behind, (unsigned long long)c.promises_kept,
		 (unsigned long long)c.lost_by_order, (unsigned long long)c.bulk_asks);
	return b;
}

// its stage's budget, item by item (MiB), for the log
std::string budget_line(const NodeBudget &n, const Budget &b)
{
	auto mib = [](uint64_t x) { return x / 1048576.0; };
	char s[600];
	snprintf(s, sizeof(s),
		 "budget of stage %d (layers %d-%d): weights %.2f, state %.2f, values kept %.2f, in flight %.2f, graphs %.2f, "
		 "network %.2f, checkpoints %.2f, scratch %.2f, fixed %.2f, page tables %.2f: running %.2f; loading %.2f "
		 "(load buffers %.2f); peak %.2f MiB; chunks_in_flight %d, steps_in_flight %d",
		 n.g, n.first, n.last, mib(n.stage.held), mib(n.stage.state), mib(n.values_kept), mib(n.values_in_flight),
		 mib(n.graphs), mib(n.network), mib(n.checkpoints), mib(n.stage.scratch), mib(n.fixed), mib(n.pages()),
		 mib(n.running()), mib(n.loading()), mib(n.stage.load.bytes()), mib(n.peak()), b.chunks_in_flight,
		 b.steps_in_flight);
	if (!b.memory)
		return std::string(s) + " (the plan says no memory: nothing refused)";
	return s + strf(" of %.2f", mib(b.memory));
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
			die("usage: compute-node --plan <file> --id <n>");
	}
	if (plan_path.empty() || id < 0)
		die("usage: compute-node --plan <file> --id <n>");
	process_setup();
	tight_malloc();
	const Plan plan = read_plan(plan_path);
	if (id >= plan.lay.N)
		die("node %d: the plan has %d nodes", id, plan.lay.N);
	if (plan.log_t0)
		log_since(plan.log_t0);
	Loop loop;
	std::unique_ptr<NodeProtocol> protocol;
	Endpoint net(plan, id, plan.addr[id].first, plan.addr[id].second, loop,
		     [&protocol](Msg &&m) { protocol->message(now_ns(), std::move(m)); });
	DiskStore disk(plan.dir, id, plan.lay.stores[id], plan.dev.storage);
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
	// its memory by the plan (runtime/budget.h): a plan it does not fit is refused, here too
	const Budget &budget = cmp.budget();
	const NodeBudget &nb = budget.node.at(plan.lay.stage(plan.lay.home(id)));
	disk.max_unwritten = checkpoints_unwritten_max(plan.lay.store, budget.checkpoint_most);
	net.log(me + budget_line(nb, budget));
	if (const std::string why = budget.refusal(); !why.empty())
		die("node %d: %s (model-info --budget)", id, why.c_str());
	// what fits in flight (layout_budget): the protocol keeps to it, and the sockets' buffers are the budget's
	Layout lay = plan.lay;
	lay.set.chunks_in_flight = budget.chunks_in_flight;
	lay.set.steps_in_flight = budget.steps_in_flight;
	net.bufs = budget.udp;
	if (const std::string why = udp_bufs_short(net.bufs); !why.empty())	// the host's limit, not the plan's
		die("node %d: %s", id, why.c_str());
	protocol = std::make_unique<NodeProtocol>(lay, id, net, cmp, disk);
	net.on_wake = [&protocol] { protocol->link_free(now_ns()); };
	cmp.protocol = protocol.get();
	net.log(me + "incarnation " + std::to_string(disk.incarnation) + ", " + std::to_string(disk.held.size()) + " checkpoints in storage");
	if (plan.break_sum)
		net.log(me + "broken on purpose: break_sum " + std::to_string(plan.break_sum));
	net.start();
	shards.start();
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
	auto counts = [&] {
		last_counts = now_ns();
		net.log(me + net.counts_line());
		net.log(me + protocol_counts(*protocol));
		net.log(me + cmp.times_line());
	};
	Stalls stalls;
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
	return 0;	// its threads ended, its storage written, as what holds them goes (RealCompute, ShardServer,
			// DiskStore)
}
