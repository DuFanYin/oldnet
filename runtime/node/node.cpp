// compute-node --plan <file> --id <n>: the process of node n of a run (run_plan.h).
//
// It joins the node's protocol (protocol/node/node.h) to a network (udp_network.h), to the model (compute.h), and to a
// storage that outlives the process (disk_storage.h). If the plan says that the node stands for a small device, it also
// takes that device's time (runtime/emulated/device.h).
//
// It runs until it is killed or asked to end. Asked to end (SIGINT, SIGTERM, SIGHUP), it logs its counts, ends its
// threads, writes what its storage still had to write, and exits 0. On SIGUSR1 it logs its counts and goes on. If its
// storage is not to be trusted any more, it marks it to be wiped and restarts in its own place
// (NodeStorage::wipe_and_restart).
//
// It logs these events (common/line.h):
// - start (incarnation, logs, values): the node starts, and its storage holds so many logs with so many values. Whoever
//   reads the events takes the node's state to be NodeState{} from here on;
// - after each event of the node, what has changed of its state (protocol/node/state.h);
// - what its parts know of themselves: loaded (shard.cpp), core, wrong and kv_cache_lost (compute.h), and restarts
//   (disk_storage.cpp).
// It logs its counts every ten seconds and at its end. It logs sentences for a person: its budget, a request that
// stands still, and its memory at its most.
#include <fcntl.h>
#include <malloc.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/file_descriptor.h"
#include "common/line.h"
#include "device/clock.h"
#include "protocol/node/node.h"
#include "runtime/emulated/device.h"
#include "runtime/input_gate.h"
#include "runtime/log.h"
#include "runtime/loop.h"
#include "runtime/node/budget.h"
#include "runtime/node/compute.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/storage_thread.h"
#include "runtime/node/trim_memory.h"
#include "runtime/options.h"
#include "runtime/process.h"
#include "runtime/run_plan.h"
#include "runtime/udp_network.h"

using namespace device;
using namespace protocol;

namespace runtime {

namespace {

constexpr uint64_t second_ns = 1000000000;

double mib(uint64_t bytes) { return bytes / 1048576.0; }

// Logs, once a second, a request that has not gone on for a second: where the node is with it, and what it waits for.
class StallReport {
public:
	void check(const Node &node, uint64_t now)
	{
		const LaneRecord &record = node.lane().record();
		const Progress progress{ node.lane().run_number(), record.kv_cache_step, record.computing_step };
		if (progress != last_ || progress.run_number == 0) {
			last_ = progress;
			since_ = now;
		} else if (now - since_ >= second_ns)
			log_own(std::format("request {} still for {:.1f} s: {}", node.lane().request().str(),
				(now - since_) / 1e9, node.describe_waiting()));
	}

private:
	struct Progress {
		uint32_t run_number = 0;
		int32_t kv_cache_step = no_step, computing_step = no_step;
		bool operator==(const Progress &) const = default;
	};
	Progress last_;
	uint64_t since_ = 0;
};

// Logs the node's memory each time it has grown by a MiB more than it ever was: how much is resident, and what the
// items of its budget that change as it runs hold of it (budget.h). Of a node that is killed for its memory, the last
// such line says what held it.
class PeakMemoryReport {
public:
	void check(const Node &node, const RealCompute &compute, size_t waiting_datagram_bytes)
	{
		char text[128];
		const ssize_t size = statm_.is_open() ? pread(statm_.number(), text, sizeof(text) - 1, 0) : -1;
		if (size <= 0)
			return;
		text[size] = 0;
		unsigned long all_pages = 0, resident_pages = 0, shared_pages = 0;
		if (sscanf(text, "%lu %lu %lu", &all_pages, &resident_pages, &shared_pages) != 3)
			return;
		const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE), resident = resident_pages * page;
		if (resident < logged_ + (1u << 20))
			return;
		logged_ = resident;
		std::string line = std::format(
			"memory at its most: resident {:.2f} MiB (shared {:.2f}): values held {:.2f}, graphs kept {:.2f}, "
			"datagrams held {:.2f}",
			mib(resident), mib(shared_pages * page), mib(node.held_bytes().values()),
			mib(compute.graphs_kept_bytes()), mib(waiting_datagram_bytes));
#if defined(__GLIBC__)
		const struct mallinfo2 heap = mallinfo2();
		line += std::format("; malloc in use {:.2f} (mapped {:.2f}), free in its heap {:.2f}",
			mib(heap.uordblks + heap.hblkhd), mib(heap.hblkhd), mib(heap.fordblks));
#endif
		log_own(line);
	}

private:
	const common::FileDescriptor statm_{ open("/proc/self/statm", O_RDONLY | O_CLOEXEC) };
	uint64_t logged_ = 0;  // resident bytes, in the last line
};

// The budget of the node's stage, item by item, and the memory that its device has (0: the plan does not say).
std::string budget_line(const planning::NodeBudget &node, uint64_t memory)
{
	const std::string line = std::format(
		"budget of stage {} (layers {}-{}): weights {:.2f}, KV cache {:.2f}, values kept {:.2f}, in flight {:.2f}, graphs {:.2f}, "
		"network {:.2f}, serving {:.2f}, nodes {:.2f}, to storage {:.2f}, snapshot installed {:.2f}, scratch {:.2f}, fixed {:.2f}, page tables {:.2f}: "
		"running {:.2f}; loading {:.2f} (load buffers {:.2f}); peak {:.2f} MiB",
		node.stage_index, node.first, node.last, mib(node.stage.weights), mib(node.stage.kv_cache),
		mib(node.values_kept), mib(node.values_in_flight), mib(node.graphs), mib(node.network),
		mib(node.for_peers), mib(node.bookkeeping), mib(node.to_storage), mib(node.snapshot_install),
		mib(node.stage.scratch), mib(planning::fixed_running), mib(node.page_tables_bytes()),
		mib(node.running()), mib(node.loading()), mib(node.stage.load_bytes()), mib(node.peak()));
	return line + (memory ? std::format(" of {:.2f}", mib(memory)) : " (the plan says no memory: nothing refused)");
}

// Logs the node's budget. Throws if the node cannot run by it: if a node of the plan does not fit its device, if the
// plan says other than its budget settles, or if this host does not give the node's socket its buffers.
void check_budget(const RunPlan &plan, int id, const ModelBudget &model_budget)
{
	const planning::Budget &budget = model_budget.budget;
	const planning::KindBudget &kind = budget.kind_of(id);
	const int stage = plan.layout.stage(plan.layout.home_shard(id));
	log_own(budget_line(budget.node.at((size_t)stage), kind.memory));
	if (const std::string why = budget.refusal(); !why.empty())
		throw std::runtime_error(std::format("node {}: {} (model-info --budget)", id, why));
	if (const std::optional<std::string> why = difference_from_plan(plan, model_budget))
		throw std::runtime_error(std::format("node {}: {} (model-info --budget)", id, *why));
	if (const auto has_buffers = check_host_buffers(kind.udp); !has_buffers)
		throw std::runtime_error(std::format("node {}: {}", id, has_buffers.error()));
}

// The process again from its first line: the same program, given the same, in this process's place. Its threads end
// with it. Nothing that it had open goes over: each file is closed as the new program takes over and not before, since
// a thread may be at work until then.
[[noreturn]] void restart_process(char **argv)
{
	close_range(3, ~0U, CLOSE_RANGE_CLOEXEC);
	execv("/proc/self/exe", argv);
	std::println(stderr, "cannot start again: {}", strerror(errno));
	_exit(1);
}

// ---------------------------------------------------------------- the node

// The node and all that it runs on. The parts are made in the order that each needs the ones before it, and they go in
// the opposite order: so when the storage goes, and has the last writes done, nothing else is left that uses it.
class NodeProcess {
public:
	// argv: what the program was started with, to start it again.
	NodeProcess(const RunPlan &plan, int id, const planning::UdpBuffers &buffers, char **argv);
	void run();  // until it is asked to end

private:
	void start();
	void on_signal(int signal);
	void on_tick();
	void log_new_events();
	void set_link_wakeup();
	void log_counts();

	char **const argv_;
	Loop loop_;
	StorageThread storage_thread_;
	const std::unique_ptr<EmulatedDevice> emulated_;  // the small device that the node stands for. Null: none
	InputGate at_once_;
	InputGate &gate_;
	DiskStorage storage_;
	RealCompute compute_;
	UdpNetwork network_;
	Node node_;

	NodeState logged_state_;         // the state that the events logged so far lead to
	uint64_t link_wakeup_at_ = 0;    // when the uplink's next call is (0: none is set)
	bool is_tick_waiting_ = false;   // a tick waits at the gate
	bool are_counts_asked_ = false;  // by SIGUSR1: experiments.run asks for them before it ends the run
	Node::MostHeld most_held_;       // at the end of each tick
	uint64_t counts_logged_at_ = 0, stall_checked_at_ = 0;
	int end_signal_ = 0;
	StallReport stall_report_;
	PeakMemoryReport memory_report_;
};

NodeProcess::NodeProcess(const RunPlan &plan, int id, const planning::UdpBuffers &buffers, char **argv)
	: argv_(argv),
	  storage_thread_(plan.devices.at(id).storage),
	  emulated_(EmulatedDevice::for_node(plan, id, loop_, storage_thread_)),
	  at_once_(loop_),
	  gate_(emulated_ ? emulated_->gate() : at_once_),
	  storage_(plan.dir, id, plan.layout.assigned_shards(id), plan.layout.assigned_tables(id), storage_thread_),
	  compute_(plan, id, gate_, storage_, storage_thread_,
		  emulated_ ? model::MakeComputeDevice(
				      [this](const model::Model &model) { return emulated_->compute_device(model); })
			    : model::MakeComputeDevice()),
	  network_(plan, id, plan.node_addresses[(size_t)id], loop_, gate_, buffers),
	  node_(plan.layout, plan.shape, plan.settings, id, emulated_ ? emulated_->network(network_) : network_,
		  compute_, storage_)
{
}

void NodeProcess::run()
{
	start();
	counts_logged_at_ = stall_checked_at_ = device_ns();
	loop_.on_signal([this](int signal) { on_signal(signal); });
	loop_.run(node_.tick_interval(), [this] { on_tick(); });
	release_signals();
	log_own(std::format("asked to end ({})", strsignal(end_signal_)));
	log_counts();
}

// Each part is told where what it does goes. The protocol starts last: it asks the others at once.
void NodeProcess::start()
{
	compute_.start(node_);
	storage_.start({
		.answer =
			[this](StorageAnswer &&answer) {
		gate_.post(
			[this, answer = std::move(answer)]() mutable { node_.input(device_ns(), std::move(answer)); });
	},
		.read_rows =
			[this](int stage, int token_count, const std::vector<int32_t> &tokens) {
		return compute_.shard_slot().read_rows(stage, token_count, tokens);
	},
		.restart = [this] { restart_process(argv_); },
	});
	network_.start([this](int sender, std::vector<char> &&bytes) {
		node_.input(device_ns(), DatagramInput{ sender, std::move(bytes) });
	});
	gate_.after_input = [this] {
		log_new_events();
		set_link_wakeup();
	};
	size_t value_count = 0;
	for (const StoredLog &log : storage_.stored_logs())
		value_count += log.names.size();
	log_own(common::Line("start")
			.put("incarnation", storage_.incarnation())
			.put("logs", storage_.stored_logs().size())
			.put("values", value_count)
			.str());
	// The incarnation's second half is drawn from the system's entropy: no other process has the same.
	node_.start(device_ns(), Incarnation{ storage_.incarnation(), std::random_device{}() }, storage_.shards(),
		storage_.tables());
	log_new_events();
}

void NodeProcess::on_signal(int signal)
{
	if (is_end_signal(signal)) {
		end_signal_ = signal;
		loop_.stop();
	} else if (signal == SIGUSR1)
		are_counts_asked_ = true;
}

void NodeProcess::on_tick()
{
	if (!is_tick_waiting_) {  // (while one waits for the core, no other is asked for)
		is_tick_waiting_ = true;
		gate_.run([this] {
			is_tick_waiting_ = false;
			node_.input(device_ns(), WakeupInput::tick);
			most_held_.note(node_.held_bytes());
		});
	}
	if (are_counts_asked_ || device_ns() - counts_logged_at_ > 10 * second_ns) {
		are_counts_asked_ = false;
		log_counts();
	}
	if (const uint64_t now = device_ns(); now - stall_checked_at_ >= second_ns) {
		stall_checked_at_ = now;
		stall_report_.check(node_, now);
	}
	memory_report_.check(node_, compute_, emulated_ ? emulated_->waiting_bytes() : 0);
}

// What happened to the node is what its state is now and was not when this was last called, after the input before.
void NodeProcess::log_new_events()
{
	NodeState state = node_.state();
	if (state == logged_state_)
		return;
	std::vector<std::string> lines;
	for (const NodeEvent &event : events_between(logged_state_, state))
		lines.push_back(common::Line(event).str());
	log_own_at_once(lines);
	logged_state_ = std::move(state);
}

// The node's uplink wants to be called at a time that may be before the next tick (Node::next_link_wakeup_at). One call
// is set for it, and another if the node then wants an earlier one.
void NodeProcess::set_link_wakeup()
{
	const uint64_t wakeup_at = node_.next_link_wakeup_at();
	if (!wakeup_at || (link_wakeup_at_ && link_wakeup_at_ <= wakeup_at))
		return;
	link_wakeup_at_ = wakeup_at;
	loop_.at(wakeup_at, [this, wakeup_at] {
		if (link_wakeup_at_ != wakeup_at)  // an earlier one was set since
			return;
		gate_.run([this] {
			link_wakeup_at_ = 0;
			node_.input(device_ns(), WakeupInput::link);
		});
	});
}

// The counts lines: the network's, the protocol's, the CPU that the loop's thread took, what the node holds, the small
// device's core, the storage and the steps.
void NodeProcess::log_counts()
{
	counts_logged_at_ = device_ns();
	log_own(network_.counts_line());
	log_own(common::Line("counts protocol").add(node_.counts()).str());
	rusage usage{};
	getrusage(RUSAGE_THREAD, &usage);
	const auto ns = [](const timeval &time) {
		return (uint64_t)time.tv_sec * 1000000000 + (uint64_t)time.tv_usec * 1000;
	};
	log_own(common::Line("counts loop")
			.put("loop_user_ns", ns(usage.ru_utime))
			.put("loop_sys_ns", ns(usage.ru_stime))
			.str());
	// held_requests: those that it knows of and that did not end.
	log_own(common::Line("counts held")
			.put("held_requests", (uint64_t)node_.request_headers().held_request_count())
			.put("held_kv_caches", (int)compute_.holds_kv_cache())
			.str());
	log_own(common::Line("counts memory").add(most_held_).str());
	if (emulated_)
		emulated_->log_counts();
	common::Line storage("counts storage");
	if (storage_thread_.has_duration()) {
		const StorageQueue::Counts counts = storage_thread_.counts();
		storage.put("storage_pieces", counts.turns).put("storage_waited_ns", counts.waited_ns);
	}
	const Node::StoredBytes stored = node_.stored_bytes();
	log_own(storage.put("stored_weights_bytes", stored.weights)
			.put("stored_tables_bytes", stored.tables)
			.put("stored_snapshots_bytes", stored.snapshots)
			.put("stored_log_bytes", storage_.log_bytes())
			.str());
	log_own(compute_.counts_line());
}

// The program. Returns its exit status.
int run_node(int argc, char **argv)
{
	const Options options(argc, argv, { "--plan", "--id" });
	const std::string plan_path = options.text("--plan");
	const int id = options.number("--id", -1);
	if (plan_path.empty() || id < 0)
		throw std::invalid_argument("usage: compute-node --plan <file> --id <n>");
	set_up_signals();
	tight_malloc();
	set_log_owner(std::format("node {}: ", id));
	const RunPlan plan = read_plan(plan_path);
	const ModelBudget model_budget = plan_budget(plan);
	if (!plan.layout.is_node(id))
		throw std::invalid_argument(std::format("node {}: the plan has {} nodes", id, plan.layout.N));
	device::dilate(plan.log_t0, plan.dilation);  // before any thread, and before the clock is read for the run
	if (plan.log_t0)
		set_log_origin(plan.log_t0);
	check_budget(plan, id, model_budget);
	NodeProcess process(plan, id, model_budget.budget.kind_of(id).udp, argv);
	process.run();
	return 0;
}

}  // namespace

}  // namespace runtime

int main(int argc, char **argv)
try {
	return runtime::run_node(argc, argv);
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
