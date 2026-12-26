#include "simulator/run/build.h"

#include <algorithm>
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

// the settings wanted: the options', the times that follow from the network (derive_times), but those the options set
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
	if (!dev.memory)
		dev.memory = (uint64_t)(node.memory_mib * 1048576);
	if (!dev.sock.said())
		dev.sock = node.sock;
	device::NetworkSpec net = o.net;
	net.core = dev.core;
	const uint64_t graph_cap = node.graph_cap_mib < 0 ? UINT64_MAX : (uint64_t)(node.graph_cap_mib * 1048576);
	return planning::layout_budget(*o.data, layout, net, set, graph_cap, dev);
}

// A run's settings: those wanted, and with a model's data the steps in flight and kept that its plan decides. A plan
// whose heaviest node does not fit is refused, as a real node refuses it: nothing runs
static Settings settings_of(const SimulateOptions &o, const Layout &layout)
{
	const Settings set = wanted(o);
	if (!o.data)
		return set;
	const planning::Budget b = planned(o, layout, set);
	if (const std::string why = b.refusal(); !why.empty())
		throw std::invalid_argument(std::format("--model-data: {}", why));
	return b.settings(set);
}

// The conditions of a run (planning/numbers.h), as its simulation has them: the layout, the network, the device, and the
// model's times on the layout by its profile. A step of a token on a stage: its compute, each all-reduce's and the
// handoff's time on the link and its trips, and the ask that starts it (a trip and a tick)
planning::Conditions conditions_of(const SimulateOptions &o, const Layout &layout, const Settings &set)
{
	const ModelOnLayout w(layout, set, o.config.model);
	const FakeModel &m = o.config.model;
	planning::Conditions c;
	c.N = layout.N;
	c.G = layout.G;
	c.P = layout.P;
	c.copies = planning::copies_a_giver(layout);
	c.trip_s = o.net.trip_ms() / 1e3;
	c.tick_s = set.tick_ms / 1e3;
	c.up_mbit = o.net.up_mbit;
	c.loss = set.loss;
	c.poll_s = std::max((double)(header_most + device::ip_udp_header_bytes) * 8 / (o.net.up_mbit * 1e6),
			    (double)(o.config.message_in_ns() + o.config.device.core.out) / 1e9);
	c.storage_mbs = o.config.device.storage.mbs;
	c.load_s = m.load_ms / 1e3;
	c.pull_s = device::wire_bytes((size_t)(m.shard_mb * 1e6)) * 8 / (o.net.up_mbit * 1e6);
	c.checkpoint_bytes = w.checkpoint_most();
	const double ask = c.trip_s + c.tick_s;
	auto up = [&](const AllreduceBytes &a, bool handoff) {
		const size_t bytes = a.own + a.added;
		return device::allreduce_load(layout.P, bytes, device::allreduce_in_slices(o.net.up_mbit, o.net.trip_ms(), layout.P, bytes, a.own, handoff),
					      a.own, handoff).up;
	};
	for (int g = 0; g < layout.G; g++) {
		double step = w.stretch_ns(g, 1) * (w.own_allreduces(g) + (w.hands_off(g) ? 1 : 0) + 1) / 1e9 + ask, bytes = 0;
		for (const AllreduceBytes &a : w.shape.stages[(size_t)g].allreduces) {
			step += device::allreduce_ms_as_sent(o.net, layout.P, a.own + a.added, a.own) / 1e3;
			bytes += up(a, false);
		}
		if (w.hands_off(g)) {
			const AllreduceBytes a = w.shape.stages[(size_t)g].handoff;
			step += device::allreduce_ms_as_sent(o.net, layout.P, a.own + a.added, a.own, true) / 1e3;
			bytes += up(a, true);
		} else
			bytes += device::wire_bytes(w.handed_bytes());
		c.step_s = std::max(c.step_s, step);
		c.token_s += step;
		c.step_up_bytes = std::max(c.step_up_bytes, bytes);
	}
	c.token_s += m.head_ms / 1e3 + ask;
	return c;
}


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
				sim->env.slow[(size_t)n] = 3.0;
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
	const double load = o.config.model.load_ms / 1e3 + o.config.model.shard_mb * 8 / link * 5;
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
