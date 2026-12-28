#include "simulator/node/device.h"

#include <algorithm>

using namespace device;
using namespace protocol;

namespace simulator {

namespace {

constexpr uint64_t answer_stream = 0x636200000000ULL;

// The average work of the protocol on an input of this kind, in instructions. A `link` input is charged by the pieces
// it sends instead (SimulatedDevice::charge_send).
uint64_t average_work(const InputInstructions &instructions, WorkMeter::Input kind)
{
	switch (kind) {
	case WorkMeter::Input::message:
		return instructions.message;
	case WorkMeter::Input::piece:
		return instructions.piece;
	case WorkMeter::Input::bulk_piece:
		return instructions.bulk_piece;
	case WorkMeter::Input::tick:
		return instructions.tick;
	case WorkMeter::Input::answer:
		return instructions.answer;
	case WorkMeter::Input::noted_answer:
		return instructions.noted_answer;
	case WorkMeter::Input::link:
		return 0;
	}
	return 0;
}

}  // namespace

SimulatedDevice::SimulatedDevice(SimulationEnvironment &env, int id)
	: env(env),
	  id(id),
	  spec(env.devices.at(id)),
	  callback_random(mix64(env.seed, answer_stream + (uint64_t)id)),
	  meter(env),
	  storage_(device::max_storage_turn_ns(spec.storage))
{
}

void SimulatedDevice::call_after(uint64_t delay, std::function<void()> callback)
{
	env.queue.push(env.queue.now + delay, EventKind::device_callback, id, power_epoch,
		env.queue.put_callback(std::move(callback)));
}

void SimulatedDevice::on_callback(uint64_t at_power_epoch, uint32_t slot)
{
	std::function<void()> callback = env.queue.take_callback(slot);
	if (power_epoch != at_power_epoch || power == Power::off)
		return;
	if (power == Power::stopped)
		calls_on_resume.push_back(std::move(callback));
	else
		callback();
}

// ---- its storage

uint64_t SimulatedDevice::add_storage_job(StorageTier tier, std::function<uint64_t()> start, std::function<void()> done)
{
	const uint64_t id = storage_.push((int)tier, takes_turns(tier), env.queue.now);
	if (!spec.storage.has_duration()) {
		storage_.cancel(id);
		call_after(0, [start = std::move(start), done = std::move(done)] {
			start();
			done();
		});
		return id;
	}
	storage_calls_[id] = StorageCalls{ .start = std::move(start), .done = std::move(done) };
	start_storage_turn();
	return id;
}

void SimulatedDevice::cancel_storage_job(uint64_t id)
{
	storage_.cancel(id);
	storage_calls_.erase(id);
}

void SimulatedDevice::drop_storage_jobs()
{
	storage_.clear();
	storage_calls_.clear();
	is_storage_running_ = false;
	storage_wakeup_at_ = 0;
}

// Starts the next turn, if the storage is free. The queue says of which job, and when it may start.
void SimulatedDevice::start_storage_turn()
{
	if (is_storage_running_)
		return;
	const std::optional<device::StorageQueue::NextTurn> next =
		storage_.find_next_turn(env.queue.now, storage_free_at_);
	if (!next)
		return;
	if (next->starts_at > env.queue.now) {
		wake_storage_at(next->starts_at);
		return;
	}
	StorageCalls &calls = storage_calls_[next->id];
	if (!next->has_begun)
		storage_.begin(next->id, calls.start ? calls.start() : 0);
	const uint64_t waited_before = storage_.counts().waited_ns;
	const device::StorageQueue::Turn turn = storage_.take_turn(next->id, next->starts_at);
	storage_wait_ns += storage_.counts().waited_ns - waited_before;
	storage_free_at_ = turn.ends_at;
	std::function<void()> done;  // empty: more turns follow
	if (turn.is_last) {
		done = std::move(calls.done);
		storage_calls_.erase(next->id);
	}
	is_storage_running_ = true;
	auto turn_ended = [this, done = std::move(done)] {
		is_storage_running_ = false;
		if (done)
			done();
		start_storage_turn();
	};
	// The storage goes on while the process is stopped. A turn that ended meanwhile is done at once.
	const uint64_t left = turn.ends_at > env.queue.now ? turn.ends_at - env.queue.now : 0;
	call_after(left, std::move(turn_ended));
}

// Looks for the next turn at that time, unless it is already going to look sooner.
void SimulatedDevice::wake_storage_at(uint64_t at)
{
	if (storage_wakeup_at_ && storage_wakeup_at_ <= at)
		return;
	storage_wakeup_at_ = at;
	call_after(at - env.queue.now, [this, at] {
		if (storage_wakeup_at_ == at)
			storage_wakeup_at_ = 0;
		start_storage_turn();
	});
}

// ---- its core

void SimulatedDevice::give_compute_answer_later(std::function<void(Node &)> callback)
{
	const double max_delay_ms = env.config.model.max_callback_delay_ms;
	const uint64_t delay = max_delay_ms > 0 ? (uint64_t)(max_delay_ms * 1e6 * callback_random.uniform()) : 0;
	call_after(delay, [this, callback = std::move(callback)]() mutable {
		give_answer([this, callback = std::move(callback)] { callback(*node); });
	});
}

void SimulatedDevice::give_input(ProtocolInput &&input)
{
	if (is_core_free()) {
		handle_input(std::move(input));
		return;
	}
	input.arrived_at = env.queue.now;
	waiting_for_core_.push_back(std::move(input));
	schedule_core_turn();
}

void SimulatedDevice::schedule_core_turn()
{
	if (is_core_turn_due_ || waiting_for_core_.empty() || power != Power::running)
		return;
	is_core_turn_due_ = true;
	env.queue.push(std::max(env.queue.now, core.free_at()), EventKind::core_turn, id, power_epoch);
}

// Runs the waiting inputs while the core is free, then asks for another turn when it will be free again.
void SimulatedDevice::on_core_turn(uint64_t at_power_epoch)
{
	if (power_epoch != at_power_epoch)
		return;
	is_core_turn_due_ = false;
	while (!waiting_for_core_.empty() && power == Power::running && core.free_at() <= env.queue.now) {
		ProtocolInput input = std::move(waiting_for_core_.front());
		waiting_for_core_.pop_front();
		const uint64_t waited = env.queue.now - input.arrived_at;
		core_wait_count++;
		core_wait_ns += waited;
		max_core_wait_ns = std::max(max_core_wait_ns, waited);
		handle_input(std::move(input));
	}
	schedule_core_turn();
}

// A tick takes its turn on the core like any input. Ticks go on while the node is stopped, but give it no input.
void SimulatedDevice::on_tick(uint64_t at_power_epoch)
{
	if (power_epoch != at_power_epoch || power == Power::off)
		return;
	if (power == Power::running)
		give_input({ .kind = WorkMeter::Input::tick });
	env.queue.push(env.queue.now + node->tick_interval(), EventKind::tick, id, power_epoch);
}

void SimulatedDevice::handle_input(ProtocolInput &&input)
{
	const uint64_t work = average_work(env.config.model.input_instructions, input.kind);
	switch (input.kind) {
	case WorkMeter::Input::message:
	case WorkMeter::Input::piece:
	case WorkMeter::Input::bulk_piece: {
		// The kernel's work on the datagram.
		charge_core(spec.core.datagram_in_ns);
		charge_instructions(work);
		env.record.mix_into_hash(
			(uint64_t)id << 32 ^ (uint64_t)(uint32_t)input.from << 8 ^ input.datagram.size());
		WorkMeter::ProtocolSection section(meter, input.kind);
		node->input(local_time(), DatagramInput{ .sender = input.from, .bytes = std::move(input.datagram) });
		break;
	}
	case WorkMeter::Input::tick: {
		charge_instructions(work);
		env.record.mix_into_hash(0x7c ^ (uint64_t)id);
		WorkMeter::ProtocolSection section(meter, input.kind);
		node->input(local_time(), WakeupInput::tick);
		break;
	}
	case WorkMeter::Input::answer:
	case WorkMeter::Input::noted_answer: {
		charge_instructions(work);
		WorkMeter::ProtocolSection section(meter, input.kind);
		input.callback();
		break;
	}
	case WorkMeter::Input::link: {
		// From here on the node can ask for another call (schedule_link_wakeup).
		link_wakeup_at_ = 0;
		WorkMeter::ProtocolSection section(meter, input.kind);
		node->input(local_time(), WakeupInput::link);
		break;
	}
	}
	schedule_link_wakeup();
	if (on_input_handled)
		on_input_handled();
}

void SimulatedDevice::schedule_link_wakeup()
{
	const uint64_t free_at = node ? node->next_link_wakeup_at() : 0;  // 0: it asks for no call
	if (!free_at)
		return;
	const uint64_t at = std::max(world_time(free_at), env.queue.now);
	const bool is_asked = link_wakeup_at_ && link_wakeup_power_epoch_ == power_epoch;
	if (is_asked && link_wakeup_at_ <= at)
		return;
	link_wakeup_at_ = at;
	link_wakeup_power_epoch_ = power_epoch;
	call_after(at - env.queue.now, [this, at] {
		// Unless the node has asked for an earlier time since.
		if (link_wakeup_at_ == at && link_wakeup_power_epoch_ == power_epoch)
			give_input({ .kind = WorkMeter::Input::link });
	});
}

uint64_t SimulatedDevice::charge_send(ModelOnLayout::DatagramContent content)
{
	if (content != ModelOnLayout::DatagramContent::message) {
		charge_instructions(env.config.model.input_instructions.sent_piece);
		meter.record_piece_sent();
	}
	return charge_core(spec.core.datagram_out_ns);
}

void SimulatedDevice::reset_core()
{
	core = CoreTimeline{};
	waiting_for_core_.clear();
	is_core_turn_due_ = false;
}

}  // namespace simulator
