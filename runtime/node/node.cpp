// compute-node --plan <file> --id <n>: node n of a run (run_plan.h), one device. Its protocol (protocol/device/device.h:
// its node and the coordinators it holds while it has taken their role over) on a real network (endpoint.h: its two
// endpoints, its node's and its coordinator endpoint, on one core and one link up), the model (compute.h) and a storage
// that outlives the process (disk_storage.h). It runs until it is killed, or asked to end (SIGINT, SIGTERM,
// SIGHUP: it then writes its counts, ends its threads and what its storage still had to write, and exits 0). SIGUSR1:
// its counts, now.
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>

#include "device/clock.h"
#include "protocol/device/device.h"
#include "protocol/node/node.h"
#include "protocol/node/node_checks.h"
#include "runtime/node/budget.h"
#include "runtime/node/compute.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/node/mem.h"
#include "runtime/process.h"
#include "runtime/node/disk_storage.h"

using namespace device;
using namespace model;
using namespace protocol;

namespace runtime {

namespace {

// A request that has not gone on for a second, once a second: how far it is and what it waits
// for, as the simulation tells of a node left behind (a value: kind.all-reduce@shard/step, and who said no).
struct StallReport {
	std::map<uint32_t, std::pair<int64_t, uint64_t>> seen;	// by request: attempt and step, since when

	void check(const Node &protocol, uint64_t t)
	{
		std::erase_if(seen, [&](const auto &e) { return !protocol.requests().count(e.first); });
		for (const auto &[k, d] : protocol.requests()) {
			const protocol::NodeRequest &c = d.request;
			if (t - c.heard.coordinators.last() > ms_ns(protocol.set.failure_timeout_ms))	// no coordinator asks about it now
				continue;
			const int64_t at = ((int64_t)attempt_count(c.attempt()) << 32) + (c.kv_cache().held() ? c.kv_cache().done() : no_step);
			auto it = seen.find(k);
			if (it == seen.end() || it->second.first != at) {
				seen[k] = { at, t };
				continue;
			}
			const uint64_t since = it->second.second;
			if (c.shape().last() >= 0 && c.kv_cache().done() >= c.shape().last())
				continue;
			if (t - since < 1000000000ULL)
				continue;
			log_own(std::format("request {} still for {:.1f} s at {}", k, (t - since) / 1e9, protocol::describe_wait(d).c_str()));
		}
	}
};

// Its memory at its most, by what holds it: each time its resident memory has grown a MiB past what it last told, what
// the budget's items that change as it runs hold now (budget.h): the values kept and those coming in pieces, the kept
// graphs, the datagrams held to go later, and what malloc has in use and free in its heap. A node over its memory is
// killed (memory.max): its last such line is its memory just before.
struct MemoryHigh {
	int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
	uint64_t told = 0;	// resident bytes when it last told

	void check(const Node &protocol, RealCompute &cmp, const Endpoint &net)
	{
		char b[128];
		const ssize_t r = fd >= 0 ? pread(fd, b, sizeof(b) - 1, 0) : -1;
		if (r <= 0)
			return;
		b[r] = 0;
		unsigned long size = 0, resident = 0, shared = 0;
		if (sscanf(b, "%lu %lu %lu", &size, &resident, &shared) != 3)
			return;
		const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE), res = resident * page;
		if (res < told + (1u << 20))
			return;
		told = res;
		uint64_t kept = 0, pieces = 0;
		for (const auto &[k, d] : protocol.requests()) {
			kept += d.request.values().bytes();
			for (const auto &[n, v] : d.receiving.all_incoming())
				pieces += v.buf.capacity() + v.parity.capacity() + v.have.capacity() * sizeof(uint64_t);
		}
		auto mib = [](uint64_t x) { return x / 1048576.0; };
#if defined(__GLIBC__)
		const struct mallinfo2 m = mallinfo2();
		const std::string s = std::format(
			 "memory at its most: resident {:.2f} MiB (shared {:.2f}): values kept {:.2f}, in pieces {:.2f}, graphs kept "
			 "{:.2f}, datagrams held {:.2f}; malloc in use {:.2f} (mapped {:.2f}), free in its heap {:.2f}",
			 mib(res), mib(shared * page), mib(kept), mib(pieces), mib(cmp.graphs_kept_bytes()), mib(net.held_out_bytes()),
			 mib(m.uordblks + m.hblkhd), mib(m.hblkhd), mib(m.fordblks));
#else
		const std::string s = std::format("memory at its most: resident {:.2f} MiB (shared {:.2f}): values kept {:.2f}, in pieces {:.2f}, "
			 "graphs kept {:.2f}, datagrams held {:.2f}", mib(res), mib(shared * page), mib(kept), mib(pieces),
			 mib(cmp.graphs_kept_bytes()), mib(net.held_out_bytes()));
#endif
		log_own(s);
	}
};

// its stage's budget, item by item (MiB), for the log
std::string budget_line(const NodeBudget &n, const Budget &b)
{
	auto mib = [](uint64_t x) { return x / 1048576.0; };
	const std::string s = std::format("budget of stage {} (layers {}-{}): weights {:.2f}, KV cache {:.2f}, values kept {:.2f}, in flight {:.2f}, graphs {:.2f}, "
		 "network {:.2f}, checkpoints {:.2f}, scratch {:.2f}, fixed {:.2f}, page tables {:.2f}: running {:.2f}; loading {:.2f} "
		 "(load buffers {:.2f}); peak {:.2f} MiB; chunks_in_flight {}, steps_in_flight {}, retention_chunks {}",
		 n.g, n.first, n.last, mib(n.stage.held), mib(n.stage.kv_cache), mib(n.values_kept), mib(n.values_in_flight),
		 mib(n.graphs), mib(n.network), mib(n.checkpoints), mib(n.stage.scratch), mib(fixed_running), mib(n.pages()),
		 mib(n.running()), mib(n.loading()), mib(n.stage.load.bytes()), mib(n.peak()), b.chunks_in_flight,
		 b.steps_in_flight, b.retention_chunks);
	if (!b.memory)
		return s + " (the plan says no memory: nothing refused)";
	return s + std::format(" of {:.2f}", mib(b.memory));
}

} // namespace

}	// namespace runtime

using namespace runtime;

int main(int argc, char **argv)
try {
	std::string plan_path;
	int id = -1;
	for (int i = 1; i + 1 < argc; i += 2) {
		const std::string a = argv[i];
		if (a == "--plan")
			plan_path = argv[i + 1];
		else if (a == "--id")
			id = atoi(argv[i + 1]);
		else
			throw std::invalid_argument("usage: compute-node --plan <file> --id <n>");
	}
	if (plan_path.empty() || id < 0)
		throw std::invalid_argument("usage: compute-node --plan <file> --id <n>");
	process_setup();
	tight_malloc();
	log_owner(std::format("node {}: ", id));
	RunPlan read = read_plan(plan_path);
	const Budget budget = plan_budget(read);	// its memory by the plan (budget.h): a plan it does not fit is refused, here too
	const RunPlan plan = node_plan(std::move(read), budget);
	if (!plan.layout.is_node(id))
		throw std::invalid_argument(std::format("node {}: the plan has {} nodes", id, plan.layout.N));
	device::dilate(plan.log_t0, plan.dilation);	// before any thread, and before the clock is read for the run
	if (plan.log_t0)
		log_since(plan.log_t0);
	log_own(budget_line(budget.node.at(plan.layout.stage(plan.layout.home(id))), budget));
	if (const std::string why = budget.refusal(); !why.empty())
		throw std::runtime_error(std::format("node {}: {} (model-info --budget)", id, why));
	if (const std::string why = udp_bufs_short(budget.udp); !why.empty())	// the host's limit, not the plan's
		throw std::runtime_error(std::format("node {}: {}", id, why));

	// Made in the order each needs the ones before: the device (its core with the plan's core line, its storage), its
	// storage, its compute, its network; then its protocol, which holds them; then each is started with where what it
	// does goes, the protocol last
	Loop loop;
	HostDevice dev(loop, plan.dev.core, plan.dev.storage);
	DiskStorage disk(plan.dir, id, plan.layout.stores[id], dev.shared, checkpoints_unwritten_max(plan.layout.store, budget.checkpoint_most));
	loop.log_slow("", [](const std::string &s) { log_own(s); });
	RealCompute cmp(plan, id, loop, dev, disk);
	const int coordinator_id = plan.layout.coordinator_of(id);
	auto at = [&](int e) {
		Endpoint::At a{ e, "", 0 };
		if (!plan_address(plan, e, a.ip, a.port))
			throw std::invalid_argument(std::format("node {}: the plan gives endpoint {} no address", id, e));
		return a;
	};
	Endpoint net(plan, { at(id), at(coordinator_id) }, loop, dev, budget.udp);
	protocol::Device device(plan.layout, plan.link, plan.set, id, net.way_out(id), net.way_out(coordinator_id), cmp, disk);
	cmp.start(device.node);
	disk.start({ [&dev, &device](uint32_t r, int q, int32_t st, bool ok, std::vector<char> &&data) {
			    dev.post([&device, r, q, st, ok, data = std::move(data)]() mutable {
				    device.node.checkpoint_read_done(device_ns(), r, q, st, ok, std::move(data));
			    });
		    },
		     [&dev, &device](uint32_t r, int q, int32_t st) {
			     dev.post([&device, r, q, st] { device.node.checkpoint_written(device_ns(), r, q, st); });
		     },
		     [&dev, &device](int q, int r, bool ok, std::vector<char> &&data) {
			     dev.post([&device, q, r, ok, data = std::move(data)]() mutable {
				     device.node.shard_read_done(device_ns(), q, r, ok, std::move(data));
			     });
		     },
		     [&dev, &device](int q, int r) { dev.post([&device, q, r] { device.node.shard_written(device_ns(), q, r); }); },
		     [&cmp](int g, int T, const std::vector<int32_t> &tokens, std::vector<char> &out, uint64_t &rows) {
			     return cmp.read_rows(g, T, tokens, out, rows);
		     },
		     [&dev, &device](uint32_t r, int g, int32_t st, bool ok, std::vector<char> &&data) {
			     dev.post([&device, r, g, st, ok, data = std::move(data)]() mutable {
				     device.node.rows_read_done(device_ns(), r, g, st, ok, std::move(data));
			     });
		     } });
	net.start([&device](int e, Msg &&m) { device.message(e, device_ns(), std::move(m)); }, [&device] { device.woken(device_ns()); });
	log_own("incarnation " + std::to_string(disk.incarnation) + ", " + std::to_string(disk.held.size()) + " checkpoints in storage");
	device.node.start(device_ns(), disk.incarnation, disk.shards(), disk.held);
	uint64_t last_counts = device_ns(), last_stalls = device_ns();
	bool counts_asked = false;	// experiments.run asks for them before it ends the run
	int ended_by = 0;
	loop.on_signal([&](int sig) {
		if (ends_process(sig)) {
			ended_by = sig;
			loop.stop();
		} else if (sig == SIGUSR1)
			counts_asked = true;
	});
	// its counts lines (log.h): the network's, the protocol's, the loop's thread's CPU (what the device's core is
	// charged for its in and out stands for: experiments' report sets them side by side), the core's, the steps'
	auto counts = [&] {
		last_counts = device_ns();
		log_own(net.counts_line(id));
		log_line("coordinator " + std::to_string(coordinator_id) + ": " + net.counts_line(coordinator_id));
		CountsLine p("protocol");
		p.add(device.node.counts());
		p.add(device.up.counts());
		log_own(p.s);
		CountsLine l("loop");
		rusage u{};
		getrusage(RUSAGE_THREAD, &u);
		l.put("loop_user_ns", (uint64_t)u.ru_utime.tv_sec * 1000000000ULL + (uint64_t)u.ru_utime.tv_usec * 1000);
		l.put("loop_sys_ns", (uint64_t)u.ru_stime.tv_sec * 1000000000ULL + (uint64_t)u.ru_stime.tv_usec * 1000);
		log_own(l.s);
		if (dev.charged()) {
			CountsLine c("core");
			c.add(dev.counts);
			log_own(c.s);
		}
		if (dev.shared.storage.on()) {	// its storage's pieces, and the time they waited for others'
			CountsLine st("storage");
			const device::StorageQueue::Counts sc = dev.shared.storage_counts();
			st.put("storage_pieces", sc.pieces);
			st.put("storage_waited_ns", sc.waited_ns);
			log_own(st.s);
		}
		log_own(cmp.counts_line());
	};
	StallReport stalls;
	MemoryHigh memory;
	bool tick_waits = false;	// a tick waits for the core: the next is not asked for meanwhile
	loop.run(device.node.tick_ns(), [&] {
		if (!tick_waits) {
			tick_waits = true;
			dev.run([&] {	// the node's, then the coordinators' its device holds: one turn of the core
				tick_waits = false;
				device.tick(device_ns());
			});
		}
		if (device_ns() - last_counts > 10000000000ULL || counts_asked) {	// every 10 s, or asked
			counts_asked = false;
			counts();
		}
		if (device_ns() - last_stalls >= 1000000000ULL) {
			last_stalls = device_ns();
			stalls.check(device.node, last_stalls);
		}
		memory.check(device.node, cmp, net);
	});
	process_ending();
	log_own(std::string("asked to end (") + strsignal(ended_by) + ")");
	counts();
	return 0;	// its threads ended, its storage written, as what holds them goes (RealCompute, DiskStorage)
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
