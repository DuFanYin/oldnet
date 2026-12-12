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

// what the protocol sent of values and pulled (NodeProtocol::Counts), and the most bytes of values it kept
std::string protocol_counts(const NodeProtocol &k)
{
	const NodeProtocol::Counts &c = k.counts;
	char b[1000];
	snprintf(b, sizeof(b),
		 "values pushed %llu (%llu bytes), by rule L %llu (%llu bytes) in %llu times; answered %llu (%llu bytes); "
		 "checkpoints pushed %llu (%llu bytes), answered %llu (%llu bytes); pulls %llu (at once %llu times; names: partial sums %llu, "
		 "inputs %llu, tokens %llu); said no %llu; values kept at most %llu bytes; values put together from pieces %llu, "
		 "pieces again %llu, pieces that did not fit %llu; partial sums sent to nodes under another switch %llu (%llu bytes); "
		 "names asked about %llu, pulled by piece %llu; pieces given when pulled by piece %llu (%llu bytes); "
		 "rule L pushes to every taker %llu",
		 (unsigned long long)c.pushed, (unsigned long long)c.pushed_bytes, (unsigned long long)c.pushed_rule_l,
		 (unsigned long long)c.pushed_rule_l_bytes, (unsigned long long)c.rule_l_times, (unsigned long long)c.answered,
		 (unsigned long long)c.answered_bytes, (unsigned long long)c.checkpoints_pushed, (unsigned long long)c.checkpoints_pushed_bytes,
		 (unsigned long long)c.checkpoints_answered, (unsigned long long)c.checkpoints_answered_bytes, (unsigned long long)c.pulls,
		 (unsigned long long)c.pulls_at_once, (unsigned long long)c.pulled_partials, (unsigned long long)c.pulled_inputs,
		 (unsigned long long)c.pulled_tokens, (unsigned long long)c.said_no, (unsigned long long)c.held_most,
		 (unsigned long long)c.pieces_whole, (unsigned long long)c.pieces_again, (unsigned long long)c.pieces_wrong,
		 (unsigned long long)c.pushed_away, (unsigned long long)c.pushed_away_bytes, (unsigned long long)c.asked,
		 (unsigned long long)c.pulled_pieces, (unsigned long long)c.repaired, (unsigned long long)c.repaired_bytes,
		 (unsigned long long)c.pushed_rule_l_all);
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
	loop.log_slow(me, [&net](const std::string &s) { net.log(s); });
	double pace = 0;	// a shard it sends: read from its storage, and on one host the link
	for (double r : { plan.dev.storage.mbs, plan.fetch_mbs })
		if (r > 0)
			pace = pace > 0 ? std::min(pace, r) : r;
	ShardServer shards(plan.addr[id].first, plan.addr[id].second + FETCH_PORT_OFFSET, pace,
			   [&disk](int q) { return disk.holds(q); });
	RealCompute cmp(plan, id, loop, net, disk);
	protocol = std::make_unique<NodeProtocol>(plan.lay, id, net, cmp, disk);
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
