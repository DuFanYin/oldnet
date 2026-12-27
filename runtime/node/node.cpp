// compute-node --plan <file> --id <n>: node n of a run (run_plan.h), one device. Its protocol (protocol/node/node.h:
// the node) on a real network (endpoint.h: its endpoint, on one core and one link up), the model (compute.h) and a
// storage that outlives the process (disk_storage.h). It runs until it is killed, or asked to end (SIGINT, SIGTERM,
// SIGHUP: it then writes its counts, ends its threads and what its storage still had to write, and exits 0). SIGUSR1:
// its counts, now. A storage it could not read a log of it has emptied, and starts again in its own place
// (NodeStorage::wipe_and_restart).
//
// The node writes nothing itself. Its process says, as events (device/line.h): start (incarnation, logs, values: it
// starts, its storage holding so many logs of so many values; whoever reads the events takes the node's state as
// NodeState{} from here); after each event of the node's, the events between its state then and before
// (protocol/node/state.h); and what its parts know of themselves: loaded (shard.cpp), core, wrong and kv_cache_lost
// (compute.h), restarts (disk_storage.cpp). Its counts, every ten seconds and at its end; and sentences for a person:
// its budget, a request that stands still, its memory at its most.
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <random>
#include <set>
#include <stdexcept>
#include <string>

#include "common/line.h"
#include "device/clock.h"
#include "protocol/node/node.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/node/budget.h"
#include "runtime/node/compute.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/mem.h"
#include "runtime/process.h"

using namespace device;
using namespace model;
using namespace protocol;

namespace runtime {

namespace {

// A request that has not gone on for a second, once a second: where the node is and what it waits for
// (Node::describe_waiting), as the simulation tells of a node left behind.
struct StallReport {
	struct At {  // of the lane: its run, its KV cache and step
		uint32_t run = 0;
		int32_t cache = no_step, step = no_step;
		bool operator==(const At &) const = default;
	};
	At was;
	uint64_t since = 0;

	void check(const Node &protocol, uint64_t t)
	{
		const LaneRecord &r = protocol.lane().record();
		const At at{ protocol.lane().run_number(), r.kv_cache_step, r.computing_step };
		if (at != was || at.run == 0) {
			was = at;
			since = t;
		} else if (t - since >= 1000000000ULL)
			log_own(std::format("request {} still for {:.1f} s: {}", protocol.lane().request().str(),
				(t - since) / 1e9, protocol.describe_waiting()));
	}
};

// Its memory at its most, by what holds it: each time its resident memory has grown a MiB past what it last told, what
// the budget's items that change as it runs hold now (budget.h): the values it holds, those coming in pieces and what
// it makes for others (Node::memory_bytes), the kept graphs, the datagrams held to go later, and what malloc has in use
// and free in its heap. A node over its memory is killed (memory.max): its last such line is its memory just before.
struct MemoryHigh {
	int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
	uint64_t told = 0;  // resident bytes when it last told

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
		auto mib = [](uint64_t x) { return x / 1048576.0; };
		const std::string s = std::format(
			"memory at its most: resident {:.2f} MiB (shared {:.2f}): values held {:.2f}, graphs kept {:.2f}, "
			"datagrams held {:.2f}",
			mib(res), mib(shared * page), mib(protocol.memory_bytes()), mib(cmp.graphs_kept_bytes()),
			mib(net.held_out_bytes()));
#if defined(__GLIBC__)
		const struct mallinfo2 m = mallinfo2();
		log_own(s +
			std::format("; malloc in use {:.2f} (mapped {:.2f}), free in its heap {:.2f}",
				mib(m.uordblks + m.hblkhd), mib(m.hblkhd), mib(m.fordblks)));
#else
		log_own(s);
#endif
	}
};

// its stage's budget, item by item (MiB), of the memory its device has, for the log
std::string budget_line(const planning::NodeBudget &n, uint64_t memory)
{
	auto mib = [](uint64_t x) { return x / 1048576.0; };
	const std::string s = std::format(
		"budget of stage {} (layers {}-{}): weights {:.2f}, KV cache {:.2f}, values kept {:.2f}, in flight {:.2f}, graphs {:.2f}, "
		"network {:.2f}, serving {:.2f}, pulled {:.2f}, scratch {:.2f}, fixed {:.2f}, page tables {:.2f}: running {:.2f}; "
		"loading {:.2f} (load buffers {:.2f}); peak {:.2f} MiB",
		n.stage_index, n.first, n.last, mib(n.stage.held), mib(n.stage.kv_cache), mib(n.values_kept),
		mib(n.values_in_flight), mib(n.graphs), mib(n.network), mib(n.for_peers), mib(n.pulling),
		mib(n.stage.scratch), mib(planning::fixed_running), mib(n.pages()), mib(n.running()), mib(n.loading()),
		mib(n.stage.load_bytes()), mib(n.peak()));
	if (!memory)
		return s + " (the plan says no memory: nothing refused)";
	return s + std::format(" of {:.2f}", mib(memory));
}

}  // namespace

}  // namespace runtime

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
	const RunPlan plan = read_plan(plan_path);
	// its memory by the plan (budget.h): a plan it does not fit, or that says other than its budget takes, is
	// refused, here too
	const ModelBudget budget = plan_budget(plan);
	if (!plan.layout.is_node(id))
		throw std::invalid_argument(std::format("node {}: the plan has {} nodes", id, plan.layout.N));
	device::dilate(plan.log_t0, plan.dilation);  // before any thread, and before the clock is read for the run
	if (plan.log_t0)
		log_since(plan.log_t0);
	const planning::KindBudget &mine = budget.kind_of(id);
	log_own(budget_line(budget.node.at(plan.layout.stage(plan.layout.home_shard(id))), mine.memory));
	if (const std::string why = budget.refusal(); !why.empty())
		throw std::runtime_error(std::format("node {}: {} (model-info --budget)", id, why));
	if (const std::string why = plan_differs(plan, budget); !why.empty())
		throw std::runtime_error(std::format("node {}: {} (model-info --budget)", id, why));
	if (const std::string why = udp_bufs_short(mine.udp); !why.empty())  // the host's limit, not the plan's
		throw std::runtime_error(std::format("node {}: {}", id, why));

	// Made in the order each needs the ones before: the device (its core with the plan's core line, its storage),
	// its storage, its compute, its network; then its protocol, which holds them; then each is started with where
	// what it does goes, the protocol last
	Loop loop;
	HostDevice dev(loop, plan.devices.at(id).core, plan.devices.at(id).storage);
	DiskStorage disk(
		plan.dir, id, plan.layout.assigned_shards_by_node[id], plan.layout.assigned_tables(id), dev.shared);
	loop.log_slow("", [](const std::string &s) { log_own(s); });
	RealCompute cmp(plan, id, loop, dev, disk);
	Endpoint::At at{ id, "", 0 };
	if (!plan_address(plan, id, at.ip, at.port))
		throw std::invalid_argument(std::format("node {}: the plan gives it no address", id));
	Endpoint net(plan, at, loop, dev, mine.udp);
	Node node(plan.layout, plan.shape, plan.set, id, net.way_out(), cmp, disk);
	cmp.start(node);
	disk.start({ [&dev, &node](const protocol::ValueName &range, bool ok, std::vector<char> &&data) {
		dev.post([&node, range, ok, data = std::move(data)]() mutable {
			node.input(device_ns(), StorageAnswer::range_read(range, ok, std::move(data)));
		});
	},
		[&dev, &node](const protocol::ValueName &range) {
		dev.post([&node, range] { node.input(device_ns(), StorageAnswer::range_written(range)); });
	},
		[&cmp](int stage, int token_count, const std::vector<int32_t> &tokens, std::vector<char> &out,
			uint64_t &rows) { return cmp.read_rows(stage, token_count, tokens, out, rows); },
		[&dev, &node](uint32_t r, int stage, int32_t st, bool ok, std::vector<char> &&data) {
		dev.post([&node, r, stage, st, ok, data = std::move(data)]() mutable {
			node.input(device_ns(), StorageAnswer::rows_read(r, stage, st, ok, std::move(data)));
		});
	},
		[&dev, &node](const LogId &log, const protocol::ValueName &name, bool ok, std::vector<char> &&data) {
		dev.post([&node, log, name, ok, data = std::move(data)]() mutable {
			node.input(device_ns(), StorageAnswer::log_read(log, name, ok, std::move(data)));
		});
	},
		[&dev, &node](const LogId &log, const protocol::ValueName &name) {
		dev.post([&node, log, name] { node.input(device_ns(), StorageAnswer::log_written(log, name)); });
	},
		[&dev, &node](const RequestMark &mark) {
		dev.post([&node, mark] { node.input(device_ns(), StorageAnswer::mark_written(mark)); });
	},
		// the process again, from its first line: the same program with what it was given, in this process's
		// place (its threads end with it, and nothing it had open goes over)
		[argv] {
		close_range(
			3, ~0U, CLOSE_RANGE_CLOEXEC);  // (as it goes: a thread at work until then finds its files open)
		execv("/proc/self/exe", argv);
		std::println(stderr, "cannot start again: {}", strerror(errno));
		_exit(1);
	} });
	net.start([&node](int from, std::vector<char> &&bytes) {
		node.input(device_ns(), DatagramInput{ from, std::move(bytes) });
	});
	// Its link up asks to be called at a time, between its ticks (Node::next_link_wakeup_at): asked after each
	// event, the call an event of its own then, in the core's turn; set once for a time, and again when the node
	// says an earlier one
	uint64_t link_call = 0;  // the time of the call set, until it is run (0: none)
	// What happened to the node is said after each event too: the events between its state now and the last said
	NodeState was;
	const auto says = [&] {
		NodeState now = node.state();
		if (now == was)
			return;
		for (const NodeEvent &e : events_between(was, now))
			log_own(device::Line(e).str());
		was = std::move(now);
	};
	dev.after_event = [&] {
		says();
		const uint64_t t = node.next_link_wakeup_at();
		if (!t || (link_call && link_call <= t))
			return;
		link_call = t;
		loop.at(t, [&, t] {
			if (link_call != t)  // asked for an earlier time since
				return;
			dev.run([&] {
				link_call = 0;
				node.input(device_ns(), WakeupInput::link);
			});
		});
	};
	size_t logged = 0;
	for (const StoredLog &l : disk.stored_logs())
		logged += l.names.size();
	log_own(device::Line("start")
			.put("incarnation", disk.incarnation)
			.put("logs", disk.stored_logs().size())
			.put("values", logged)
			.str());
	// its incarnation: the number, and a draw of the system's entropy that no other process has
	node.start(device_ns(), protocol::Incarnation{ disk.incarnation, std::random_device{}() }, disk.shards(),
		disk.tables());
	says();
	uint64_t last_counts = device_ns(), last_stalls = device_ns();
	bool counts_asked = false;  // experiments.run asks for them before it ends the run
	int ended_by = 0;
	loop.on_signal([&](int sig) {
		if (ends_process(sig)) {
			ended_by = sig;
			loop.stop();
		} else if (sig == SIGUSR1)
			counts_asked = true;
	});
	// its counts lines (device/line.h): the network's, the protocol's, the loop's thread's CPU (what the device's
	// core is charged for its in and out stands for: experiments' report sets them side by side), the core's, the
	// steps'
	auto counts = [&] {
		last_counts = device_ns();
		log_own(net.counts_line());
		log_own(device::Line("counts protocol").add(node.counts()).str());
		rusage u{};
		getrusage(RUSAGE_THREAD, &u);
		log_own(device::Line("counts loop")
				.put("loop_user_ns",
					(uint64_t)u.ru_utime.tv_sec * 1000000000ULL +
						(uint64_t)u.ru_utime.tv_usec * 1000)
				.put("loop_sys_ns",
					(uint64_t)u.ru_stime.tv_sec * 1000000000ULL +
						(uint64_t)u.ru_stime.tv_usec * 1000)
				.str());
		// the requests it knows of that did not end: none, once every node heard that they did
		log_own(device::Line("counts held")
				.put("held_requests", (uint64_t)node.request_headers().held_request_count())
				.put("held_kv_caches", cmp.runs_held())
				.str());
		if (dev.charged())
			log_own(device::Line("counts core").add(dev.counts).str());
		if (dev.shared.storage.on()) {  // its storage's pieces, and the time they waited for others'
			const device::StorageQueue::Counts sc = dev.shared.storage_counts();
			log_own(device::Line("counts storage")
					.put("storage_pieces", sc.pieces)
					.put("storage_waited_ns", sc.waited_ns)
					.str());
		}
		log_own(cmp.counts_line());
	};
	StallReport stalls;
	MemoryHigh memory;
	bool tick_waits = false;  // a tick waits for the core: the next is not asked for meanwhile
	loop.run(node.tick_ns(), [&] {
		if (!tick_waits) {
			tick_waits = true;
			dev.run([&] {  // one turn of the core
				tick_waits = false;
				node.input(device_ns(), WakeupInput::tick);
			});
		}
		if (device_ns() - last_counts > 10000000000ULL || counts_asked) {  // every 10 s, or asked
			counts_asked = false;
			counts();
		}
		if (device_ns() - last_stalls >= 1000000000ULL) {
			last_stalls = device_ns();
			stalls.check(node, last_stalls);
		}
		memory.check(node, cmp, net);
	});
	process_ending();
	log_own(std::string("asked to end (") + strsignal(ended_by) + ")");
	counts();
	return 0;  // its threads ended, its storage written, as what holds them goes (RealCompute, DiskStorage)
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
