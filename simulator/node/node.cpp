#include "simulator/node/node.h"

#include <deque>
#include <functional>
#include <memory>
#include <utility>

using namespace protocol;

namespace simulator {

void NodeIo::send(int to, std::vector<char> &&d)
{
	WorkMeter::Outside o(m.meter);
	const uint64_t t = m.sends(env.model.carries(d) != ModelOnLayout::Carries::says);
	if (t <= env.queue.now)
		net.send(m.id, to, std::move(d));
	else
		m.later_for(t - env.queue.now, [this, to, d = std::move(d)]() mutable { net.send(m.id, to, std::move(d)); });
}

void NodeIo::log(const std::string &line)
{
	WorkMeter::Outside o(m.meter);
	env.record.log(line);
}

SimulatedNode::SimulatedNode(SimulationEnvironment &env_, Network &net, int id)
	: machine(env_, id), store(env_, machine), compute(env_, machine, store), env(env_)
{
	machine.io = std::make_unique<NodeIo>(env, net, machine);
	store.shards = env.layout.stores[(size_t)id];
	store.tables = env.layout.tables_held(id);
}

void SimulatedNode::process_gone()
{
	machine.held.clear();
	machine.on_resume.clear();
	machine.core_anew();
	compute.reset();
	store.lose_unwritten();
}

void SimulatedNode::start()
{
	const int n = machine.id;
	machine.incarnation++;
	const uint64_t life = ++machine.life;
	machine.power = Power::up;
	// its device boots: its clock 1 to 5 s at its process's start, whatever it was before
	machine.booted = env.queue.now;
	machine.boot_clock = s_ns(1) + mix64(env.seed ^ 0x626f6f74, (uint64_t)n << 32 | machine.incarnation) % s_ns(4);
	process_gone();
	machine.requesters_known.clear();
	if (machine.node)
		machine.past += machine.node->counts();
	machine.node = std::make_unique<Node>(env.layout, env.model.shape, env.set, n, *machine.io, compute, store);
	WorkMeter::InProtocol in(machine.meter, WorkMeter::Input::call);
	// its life: the incarnation, and a draw of its own (of the seed: the same seed, the same run)
	const Life l{ machine.incarnation, (uint32_t)mix64(env.seed ^ 0x64726177, (uint64_t)n << 32 | life) };
	machine.node->start(machine.clock(), l, store.shards, store.tables);
}

void SimulatedNode::power_off()
{
	machine.power = Power::off;
	machine.storage_lost();
	machine.life++;
	process_gone();
}

void SimulatedNode::stop(bool kernel_too)
{
	machine.power = Power::stopped;
	machine.frozen = kernel_too;
}

void SimulatedNode::resume(EndpointProcesses &hosts)
{
	machine.power = Power::up;
	std::deque<std::pair<int, std::vector<char>>> h = std::move(machine.held);
	machine.held.clear();
	for (auto &[from, d] : h)
		hosts.take(machine.id, from, std::move(d));
	std::vector<std::function<void()>> r = std::move(machine.on_resume);
	machine.on_resume.clear();
	for (auto &fn : r)
		fn();
	machine.drain_core();
}

void SimulatedNode::wipe()
{
	machine.incarnation = 0;
	store.wipe();
}

protocol::OffLayout SimulatedNode::as_loaded() const
{
	OffLayout o = store.said(env.layout, machine.id);
	o.no_tables = !compute.tables_loaded;
	return o;
}

void SimulatedNode::take(int from, std::vector<char> &&d)
{
	if (machine.power == Power::stopped) {
		if (!machine.frozen)
			machine.held.emplace_back(from, std::move(d));
		return;
	}
	const ModelOnLayout::Carries c = env.model.carries(d);
	const WorkMeter::Input kind = c == ModelOnLayout::Carries::says ? WorkMeter::Input::message : c == ModelOnLayout::Carries::piece ? WorkMeter::Input::piece : WorkMeter::Input::bulk;
	machine.to_protocol(Machine::Pending{ kind, from, std::move(d), {} });
}

}	// namespace simulator
