#include "simulator/node/node.h"

#include <functional>
#include <memory>
#include <set>
#include <utility>

#include "common/numbers.h"
#include "common/time.h"

using namespace protocol;

namespace simulator {

namespace {

// Streams of the seed (rng.h).
constexpr uint64_t boot_stream = 0x626f6f74;
constexpr uint64_t nonce_stream = 0x64726177;

WorkMeter::Input input_kind(ModelOnLayout::DatagramContent content)
{
	switch (content) {
	case ModelOnLayout::DatagramContent::message:
		return WorkMeter::Input::message;
	case ModelOnLayout::DatagramContent::piece:
		return WorkMeter::Input::piece;
	case ModelOnLayout::DatagramContent::bulk_piece:
		return WorkMeter::Input::bulk_piece;
	}
	return WorkMeter::Input::message;
}

}  // namespace

void SimulatedNodeNetwork::send(int to, std::vector<char> &&datagram)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const Time leaves_at = device_.charge_send(env_.model.content_of(datagram));
	if (leaves_at <= env_.queue.now) {
		network_.send(device_.id, to, std::move(datagram));
		return;
	}
	device_.call_after(leaves_at - env_.queue.now, [this, to, datagram = std::move(datagram)]() mutable {
		network_.send(device_.id, to, std::move(datagram));
	});
}

SimulatedNode::SimulatedNode(SimulationEnvironment &env, Network &network, int id)
	: device(env, id),
	  storage(env, device),
	  compute(env, device, storage),
	  env_(env)
{
	device.io = std::make_unique<SimulatedNodeNetwork>(env, network, device);
	storage.shards = env.layout.assigned_shards_by_node[id];
	storage.tables = env.layout.assigned_tables(id);
}

void SimulatedNode::drop_process_state()
{
	device.waiting_datagrams.clear();
	device.calls_on_resume.clear();
	device.reset_core();
	compute.reset();
	storage.drop_unwritten();
}

void SimulatedNode::start()
{
	const auto draw = [&](uint64_t stream, uint64_t number) {
		return mix64(env_.seed ^ stream, static_cast<uint64_t>(device.id) << 32 | number);
	};
	device.incarnation++;
	const uint64_t power_epoch = ++device.power_epoch;
	device.power = Power::running;
	// The clock starts at 1 to 5 s, whatever it was before.
	device.booted_at = env_.queue.now;
	device.clock_at_boot =
		Time::from_ns(common::s_to_ns(1) + draw(boot_stream, device.incarnation) % common::s_to_ns(4));
	drop_process_state();
	device.known_requesters.clear();
	if (device.node)
		device.past_counts += device.node->counts();
	device.of_process = {};
	counted_before = { .core_charged_ns = device.core_charged_ns,
		.core_wait_count = device.core_wait_count,
		.core_wait_ns = device.core_wait_ns,
		.storage_wait_ns = device.storage_wait_ns(),
		.compute = compute.counts };
	device.node = std::make_unique<Node>(
		env_.layout, env_.model.shape, env_.settings, device.id, *device.io, compute, storage);
	WorkMeter::ProtocolSection section(device.meter, WorkMeter::Input::answer);
	const Incarnation incarnation{ .number = device.incarnation,
		.nonce = static_cast<uint32_t>(draw(nonce_stream, power_epoch)) };
	device.node->start(device.local_time(), incarnation, storage.shards, storage.tables);
}

void SimulatedNode::power_off()
{
	device.power = Power::off;
	device.power_epoch++;
	drop_process_state();
}

void SimulatedNode::stop()
{
	device.power = Power::stopped;
	device.is_frozen = false;
}

void SimulatedNode::freeze()
{
	device.power = Power::stopped;
	device.is_frozen = true;
}

void SimulatedNode::resume()
{
	device.power = Power::running;
	for (WaitingDatagram &datagram : std::exchange(device.waiting_datagrams, {}))
		receive(datagram.from, std::move(datagram.bytes));
	for (const std::function<void()> &call : std::exchange(device.calls_on_resume, {}))
		call();
	device.schedule_core_turn();
}

void SimulatedNode::wipe()
{
	device.incarnation = 0;
	storage.wipe();
}

protocol::StorageDiff SimulatedNode::storage_diff_at_load() const
{
	const int stage = env_.layout.stage(compute.shard);
	std::set<int> tables = storage.tables;
	if (compute.are_tables_loaded)
		tables.insert(stage);
	else
		tables.erase(stage);
	return env_.layout.make_storage_diff(device.id, storage.shards, tables);
}

void SimulatedNode::receive(int from, std::vector<char> &&datagram)
{
	if (device.power == Power::stopped) {  // and not frozen: the network gives a frozen node nothing
		device.waiting_datagrams.push_back({ .from = from, .bytes = std::move(datagram) });
		return;
	}
	const WorkMeter::Input kind = input_kind(env_.model.content_of(datagram));
	device.give_input({ .kind = kind, .from = from, .datagram = std::move(datagram) });
}

}  // namespace simulator
