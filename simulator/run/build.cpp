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
		set.failure_timeout_ms =
			planning::failure_timeout_ms(conditions_of(o, layout_of(o), set), set.failure_timeout_ms, set.poll_ms, set.meet_ms);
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

// What a step of T tokens on stage g puts in a node's log: what it takes of others and makes, but its rows of the tables,
// which are little (protocol::logged)
static double logged_bytes(const ModelOnLayout &w, int g, int T)
{
	const auto of = [&](const AllreduceBytes &a) { return (double)((a.own + a.added) * (size_t)T); };	// its sum, or a node's part of it
	double bytes = 0;
	for (const AllreduceBytes &a : w.shape.stages[(size_t)g].allreduces)
		bytes += of(a);
	if (g > 0)
		bytes += (double)(w.handed_bytes() * (size_t)T) + (w.hands_in(g) ? of(w.shape.stages[(size_t)g - 1].handoff) : 0);
	if (g < w.layout.G - 1)
		bytes += (double)(w.handed_bytes() * (size_t)T) + (w.hands_off(g) ? of(w.shape.stages[(size_t)g].handoff) : 0);
	return bytes;
}

// The conditions of a run (planning/budget.h), as its simulation has them: what the model takes by its profile
planning::Conditions conditions_of(const SimulateOptions &o, const Layout &layout, const Settings &set)
{
	const ModelOnLayout w(layout, set, o.config.model);
	planning::Demands m;
	m.shape = w.shape;
	for (int g = 0; g < layout.G; g++)
		m.compute_s.push_back(compute_s(w, g, 1));
	device::NetworkSpec net = o.net;
	net.core = o.config.core();
	return planning::conditions(m, layout, net, set, o.config.device);
}

// The longest a recovery takes (Recovery), of the run's facts:
// - what is lost is found, and nodes are where it was: every node finds a shard lost a timeout after any heard of its
//   nodes, and the one to go goes at a meeting period on its shard's lowest's word; it may leave its own shard with no
//   node, and another goes there; and a node that has nothing to do with it is lost meanwhile, and every node is to be
//   heard of again. Five timeouts and four polls, a bound wider than these;
// - a shard is pulled of the one node left whose storage holds it, which gives it to each of the others that are to
//   (Layout::store shards' nodes, but itself), what is lost on the way sent again, and at each range's end asked again until
//   its last piece has come; and written; and read, once the read its storage is at is over (the shard it was on, or what
//   others asked of it);
// - a step on the slowest stage, on a slow node: its compute and its waits, what it gives, to each node of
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
	const Rates rates = rates_of(o, layout, set);
	r.pull_s = c.pull_s / (1 - std::min(0.9, o.net.loss + o.net.late)) + rates.shard_bytes / rates.range_bytes * rates.range_again_s + c.load_s;	// (written as fast as it is read)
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
		return most;
	};
	r.token_s = step(1);
	r.chunk_s = step(set.chunk_len);
	return r;
}

// What a wait for so many pieces takes longer on average, for those lost on the way: the asks' rounds until the last has
// come. The first loss, unless the parity mends it (one piece of each run), costs one; the more pieces, the more rounds
static double asked_again_s(const SimulateOptions &o, const Settings &set, double pieces, bool parity)
{
	const double p = std::min(0.9, o.net.loss + o.net.late), gone = 1 - (1 - p) * (1 - p);	// a piece; an ask, or its answer
	if (p <= 0)
		return 0;
	const double none = std::pow(1 - p, pieces), one = pieces * p * std::pow(1 - p, pieces - 1);
	const double first = 1 - none - (parity ? one : 0), more = std::max(0.0, std::log(std::max(1.0, pieces * p)) / -std::log(gone));
	return (first / (1 - gone) + more) * set.ask_again_ms / 1e3;
}

// What sets a recovery's pace, of the run's facts: its links, storages and times, with nothing else on them. Of the bytes
// a shard is sent in, each piece with its heads, those lost on the way are sent again
Rates rates_of(const SimulateOptions &o, const Layout &layout, const Settings &set)
{
	const planning::Conditions c = conditions_of(o, layout, set);
	const ModelOnLayout w(layout, set, o.config.model);
	device::NetworkSpec net = o.net;
	net.core = o.config.core();
	const device::StorageSpec &storage = o.config.device.storage;
	Rates r;
	r.timeout_s = set.failure_timeout_ms / 1e3;
	r.told_s = planning::told_s(layout.N, set.meet_ms / 1e3, c.trip_s);
	const double sent = (double)(piece_bytes + piece_head_bytes + device::ip_udp_header_bytes) / piece_bytes / (1 - std::min(0.9, o.net.loss + o.net.late));
	const double range = std::min(set.range_kb * 1024.0, o.config.model.shard_mb * 1e6);
	r.shard_bytes = o.config.model.shard_mb * 1e6 * sent;
	r.range_bytes = range * sent;
	r.table_bytes = o.config.model.tables_mb * 1e6 * sent;
	// (lost one after another, a range's pieces are as many losses alone as bursts it takes to send)
	const double each = o.net.burst_ms > 0 ? std::max((double)piece_bytes, net.up_mbit * 1e3 / 8 * o.net.burst_ms) : piece_bytes;
	r.range_again_s = asked_again_s(o, set, range / each, false);
	r.up = net.up_mbit * 1e6 / 8;
	r.down = net.down_mbit * 1e6 / 8;
	r.storage = storage.mbs * 1e6;
	r.answer_s = 2 * c.trip_s + c.tick_s;
	r.load_s = c.load_s;
	r.piece_s = device::storage_piece_ns(storage) / 1e9;
	r.stages = layout.G;
	r.round_s = set.asks_kept ? 0 : (2.0 * layout.N / layout.G - 1) * set.ask_again_ms / 1e3;
	const double head_s = o.config.model.head_ms / 1e3, ask_s = c.trip_s + c.tick_s;
	auto step = [&](int T, Rates::Step &one, Rates::Step &through) {
		through.wait_s = ask_s;
		through.compute_s = head_s;
		for (int g = 0; g < layout.G; g++) {
			const planning::StageStep x = stage_step(w, net, g, T);
			const int waits = w.own_allreduces(g) + 2 + (g == layout.G - 1 ? 1 : 0);	// ... its input, its rows, the head
			const double again = waits * asked_again_s(o, set, layout.P * std::max(1.0, x.up_bytes / piece_bytes / waits), set.parity);
			const double s = x.s + again, compute = stage_step(w, net, g, T, 2).s - x.s;	// (a slow node's compute alone is longer)
			const double log = r.storage > 0 ? logged_bytes(w, g, T) / r.storage : 0, caught_up = std::max(s, log);
			if (caught_up > one.s(1))
				one = Rates::Step{ compute, caught_up - compute, log, 0, {} };
			through.compute_s += compute;
			through.wait_s += s - compute;
			through.log_s = std::max(through.log_s, log);
			through.up_s = std::max(through.up_s, x.up_bytes / r.up);
			through.up_each.push_back(x.up_bytes / r.up);
		}
	};
	step(1, r.token, r.token_through);
	step(set.chunk_len, r.chunk, r.chunk_through);
	r.token.up_s = r.token_through.up_s;
	r.chunk.up_s = r.chunk_through.up_s;
	return r;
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
// loaded (read, and pulled at a fifth of the slower link) and the request's steps again, of its log. From the last
// fault's time (later as one aimed at a moment comes to be due)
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
	s += (double)o.faults.size() * (2 * w.set.failure_timeout_ms / 1e3 + load + steps * step);
	return sim.faults_until + s_ns(s);
}

}	// namespace simulator
