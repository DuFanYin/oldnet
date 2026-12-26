#include "simulator/run/build.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>

#include "simulator/cluster/faults.h"

using namespace protocol;

namespace simulator {

Layout layout_of(const SimulateOptions &o)
{
	return block_layout(o.G, o.P, o.G * o.P * o.replication + o.spares, o.store);
}

// the settings wanted: the options', the times that follow from the network (derive_times) and the failure timeout
// that follows from the run's conditions (planning::failure_timeout_ms), but those the options set
Settings wanted(const SimulateOptions &o)
{
	Settings set = o.set;
	Settings derived = set;
	derive_times(derived, o.net);
	if (!o.given.count("set ask_again_ms"))
		set.ask_again_ms = derived.ask_again_ms;
	if (!o.given.count("set up_mbit"))
		set.up_mbit = derived.up_mbit;
	if (!o.given.count("set down_mbit"))
		set.down_mbit = derived.down_mbit;
	if (!o.given.count("set failure_timeout_ms"))
		set.failure_timeout_ms = planning::failure_timeout_ms(conditions_of(o, layout_of(o), set), set.failure_timeout_ms);
	return set;
}

// The plan of a run with a model's data (SimulateOptions::data): the layout's budget by the planning, as a real node's
// plan has it (planning/budget.h), of the settings wanted, on the run's network (the device's core its core, as a run's
// plan gives it) and the run's device: its memory the options' (--mem-mb), else what the compute node may use of its own
// (device/spec.h); its sockets' limits and its graphs' cap the compute node's. Throws if the data is of another layout
planning::Budget planned(const SimulateOptions &o, const Layout &layout, const Settings &set)
{
	const device::DeviceFacts &node = device::compute_node;
	device::DeviceSpec dev = o.config.device;
	dev.core = o.config.core();
	if (!dev.memory)
		dev.memory = (uint64_t)(node.memory_mib * 1048576);
	if (!dev.sock.said())
		dev.sock = node.sock;
	device::NetworkSpec net = o.net;
	net.core = dev.core;
	const uint64_t graph_cap = node.graph_cap_mib < 0 ? UINT64_MAX : (uint64_t)(node.graph_cap_mib * 1048576);
	return planning::layout_budget(*o.data, layout, net, set, graph_cap, dev);
}

// A run's settings: those wanted, and with a model's data its plan made and judged. A plan
// whose heaviest node does not fit is refused, as a real node refuses it: nothing runs
static Settings settings_of(const SimulateOptions &o, const Layout &layout)
{
	const Settings set = wanted(o);
	if (!o.data)
		return set;
	if (const std::string why = planned(o, layout, set).refusal(); !why.empty())
		throw std::invalid_argument(std::format("--model-data: {}", why));
	return set;
}

constexpr double slowed = 3.0;	// a slow node's compute takes this many times as long (SimulateOptions::slow)

// A step of T tokens on stage g computed, all its stretches, s
static double compute_s(const ModelOnLayout &w, int g, int T)
{
	return w.stretch_ns(g, T) * (w.own_allreduces(g) + (w.hands_off(g) ? 1 : 0) + 1) / 1e9;
}

// ... and its waits, its compute so many times as long (planning/budget.h)
static planning::StageStep stage_step(const ModelOnLayout &w, const device::NetworkSpec &net, int g, int T, double slow = 1)
{
	return planning::stage_step(w.shape, g, slow * compute_s(w, g, T), T, w.layout.P, net, w.set);
}

// The conditions of a run (planning/budget.h), as its simulation has them: what the model takes by its profile
planning::Conditions conditions_of(const SimulateOptions &o, const Layout &layout, const Settings &set)
{
	const ModelOnLayout w(layout, set, o.config.model);
	planning::Demands m;
	m.shape = w.shape;
	for (int g = 0; g < layout.G; g++)
		m.compute_s.push_back(compute_s(w, g, 1));
	m.head_s = o.config.model.head_ms / 1e3;
	m.checkpoint_bytes = w.checkpoint_most();
	device::NetworkSpec net = o.net;
	net.core = o.config.core();
	return planning::conditions(m, layout, net, set, o.config.device);
}

// The longest a recovery takes (Recovery), of the run's facts:
// - what is lost is found, and nodes are where it was: the coordinator lost too, another takes its role over (two failure
//   timeouts and two polls); it hears of every node, and sends one (a timeout and a half, and a poll); that one goes by
//   what it last heard, and leaves its own shard with no node, and another is sent there (a poll); and a node that has
//   nothing to do with it is lost meanwhile, and every node is to be heard of again (a timeout and a half): five timeouts
//   and four polls;
// - a shard is pulled of the one node left whose storage holds it, which gives it to each of the others that are to
//   (Layout::store shards' nodes, but itself), and written; and read, once the read its storage is at is over (the shard
//   it was on, or what others asked of it);
// - a step on the slowest stage, on a slow node, for every lane: its compute and its waits, what it gives, to each node of
//   the shard that takes it, its values written and read, and what is lost on the way asked again: of the pieces that
//   come to it at each wait, until the last has come
Recovery recovery_of(const SimulateOptions &o, const Layout &layout, const Settings &set)
{
	const planning::Conditions c = conditions_of(o, layout, set);
	const ModelOnLayout w(layout, set, o.config.model);
	device::NetworkSpec net = o.net;
	net.core = o.config.core();
	const double timeout = set.failure_timeout_ms / 1e3, poll = set.poll_ms / 1e3;
	const int each = (layout.N + layout.S - 1) / layout.S;	// a shard's nodes
	Recovery r;
	r.found_s = 5 * timeout + 4 * poll;
	r.pull_s = c.pull_s + c.load_s;	// (written as fast as it is read)
	r.pulls_most = each * layout.store - 1;
	r.load_s = 2 * c.load_s;
	r.stages = layout.G;
	const double gone = 1 - std::pow(1 - std::min(0.9, o.net.loss + o.net.late), 2);	// an ask, or its answer
	auto step = [&](int T) {
		double most = 0;
		for (int g = 0; g < layout.G; g++) {
			const planning::StageStep x = stage_step(w, net, g, T, o.slow.empty() ? 1 : slowed);
			const double pieces = std::max(1.0, x.up_bytes / device::piece_bytes);
			const double again = gone > 0 ? gone / (1 - gone) + std::log(pieces) / -std::log(gone) : 0;
			const int waits = w.own_allreduces(g) + 2 + (g == layout.G - 1 ? 1 : 0);	// ... the step's input, its rows, the head
			double s = x.s + (each - 1) * x.up_bytes * 8 / (net.up_mbit * 1e6) + waits * again * (set.ask_again_ms + o.net.burst_ms) / 1e3;
			if (o.config.device.storage.on())
				s += 2 * o.config.device.storage.ns(waits, (size_t)x.up_bytes) / 1e9;
			if (g == layout.G - 1)
				s += o.config.model.head_ms / 1e3 * (o.slow.empty() ? 1 : slowed) + c.trip_s + c.tick_s;
			most = std::max(most, s);
		}
		return most * set.requests_at_once;
	};
	r.token_s = step(1);
	r.chunk_s = step(set.chunk_len);
	return r;
}

	r.load_s = c.load_s;
			const planning::StageStep x = stage_step(w, net, g, T);
			through.up_s = std::max(through.up_s, x.up_bytes / r.up);
// The simulation of a run: its nodes, its requesters, its faults on the queue (run attaches the oracle). All of it here:
// the same seed, the same run.
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &o, uint64_t seed, bool *bad)
{
	const Layout layout = layout_of(o);
	const Settings set = settings_of(o, layout);
	auto sim = std::make_unique<SimulatedCluster>(layout, set, o.net, o.config, seed);
	if (!o.slow.empty()) {
		sim->env.slow.assign((size_t)layout.N, 1.0);
		for (int n : o.slow)
			if (n >= 0 && n < layout.N)
				sim->env.slow[(size_t)n] = slowed;
	}
	// the requests: the first at `start`; each next `stagger` after the one before is done, or `every` after it started;
	// each of a requester of its own, or all of one
	for (int k = 0; k < o.requests; k++) {
		std::vector<int32_t> prompt((size_t)o.prompt);
		for (int i = 0; i < o.prompt; i++)
			prompt[(size_t)i] = (int32_t)(mix64(1000 + (uint64_t)k, (uint64_t)i) % (uint64_t)o.config.model.vocab);
		sim->add_request(prompt, o.n_gen, o.start + (o.every >= 0 ? k * o.every : 0), o.every >= 0 ? -1 : o.stagger, o.one_requester && k > 0 ? 0 : -1);
	}
	for (const std::string &f : o.faults)
		if (!schedule(sim.get(), f) && bad)
			*bad = true;
	return sim;
}

// The longest a run may take: generous, from the run's facts. Each request's steps six times over, a step through every
// stage (its compute, a trip for each all-reduce it waits at and one for its hand-on: the link's delay, its jitter
// twice, an ask again and two ticks) and the head's; the gap before it. Each fault: two failure timeouts, a shard
// loaded (read, and pulled at a fifth of the slower link) and a checkpoint's steps again. From the last fault's time (later
// as one aimed at a moment comes to be due)
uint64_t longest(const SimulateOptions &o, const SimulatedCluster &sim)
{
	const SimulationEnvironment &w = sim.env;
	const double trip = (o.net.delay_ms + 2 * o.net.jitter_ms + w.set.ask_again_ms + 2 * w.set.tick_ms) / 1e3;
	double step = o.config.model.head_ms / 1e3 + trip;
	for (int g = 0; g < w.layout.G; g++)
		step += o.config.model.ms_of(g) / 1e3 + (w.model.n_allreduces(g * w.layout.P, false) + 1) * trip;
	const double link = std::max(1.0, std::min(o.net.up_mbit, o.net.down_mbit));
	const double load = conditions_of(o, w.layout, w.set).load_s + o.config.model.shard_mb * 8 / link * 5;
	double s = o.start + load;
	int32_t steps = 0;
	for (const auto &[k, ref] : w.refs) {
		s += std::max(o.stagger, o.every) + 6 * (ref.last() + 1) * step;
		steps = std::max(steps, ref.last() + 1);
	}
	const int32_t again = w.set.checkpoint_every > 0 ? std::min(steps, w.set.checkpoint_every) : steps;
	s += (double)o.faults.size() * (2 * w.set.failure_timeout_ms / 1e3 + load + again * step);
	return sim.faults_until + s_ns(s);
}

}	// namespace simulator
