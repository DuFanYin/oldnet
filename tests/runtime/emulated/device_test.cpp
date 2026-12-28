// Tests of the small device that a node of a run stands for, made as the plan says (runtime/emulated/device.h).
#include "runtime/emulated/device.h"

#include <unistd.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/clock.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"
#include "tests/runtime/emulated/harness.h"
#include "tests/runtime/harness.h"

namespace {

// A plan of a node for each kind of device named (empty: the nominal one), with these lines.
RunPlan planned(const std::string &lines, const std::vector<std::string> &kinds = { "" })
{
	const std::string path = plan_with(lines, kinds);
	RunPlan plan = read_plan(path);
	unlink(path.c_str());
	return plan;
}

}  // namespace

// In a run of two kinds of device each node gets its own kind's: what its core takes for a datagram in and out, and how
// much longer it computes. Its compute waits behind its core, and its network sends once its core has.
TEST(device_of_a_node_is_of_its_own_kind)
{
	const TinyModel tiny;
	CpuBackend cpu(1);
	Model model;
	CHECK(model.load(tiny.path, ShardSpec::of_layers(1, 1).with_head_rows(0, TinyModel::vocab).split_over(2, 0)));
	std::string lines = "set chunk_len 8\npad 4 4 100\ncache_kib 2048\ncore 2000000 1000000 0 0\n"
			    "device slow pad 9 9 50\ndevice slow core 4000000 3000000 0 0\n";
	for (const std::string &line : measured(model.w, cpu.backend, 8, model.hp.n_used).plan_lines())
		lines += line + "\n";
	for (const std::string &line : made_up_ops({}).plan_lines())  // 1 ns an instruction
		lines += line + "\n";
	const RunPlan plan = planned(lines, { "", "slow", "" });
	struct Kind {
		uint64_t in_ns, out_ns, times_more;
	};
	const Kind nominal{ 2000000, 1000000, 4 }, slow{ 4000000, 3000000, 9 };
	for (int id = 0; id < 3; id++) {
		const Kind &want = id == 1 ? slow : nominal;
		Loop loop;
		StorageThread storage_thread;
		const std::unique_ptr<EmulatedDevice> device = EmulatedDevice::for_node(plan, id, loop, storage_thread);
		CHECK(device != nullptr);
		const std::unique_ptr<ComputeDevice> compute = device->compute_device(model);
		NotedNetwork real;
		protocol::NodeNetwork &network = device->network(real);

		const uint64_t arrived = device_ns();
		{
			const FrozenClock
				frozen;  // the datagram is sent before the core is done with the one that came
			device->gate().take_datagram(arrived, [] {});
			CHECK(device->gate().opens_at() == arrived + want.in_ns);
			network.send(0, numbered(0, 10));
			CHECK(device->gate().opens_at() == arrived + want.in_ns + want.out_ns);
			CHECK(real.sent.empty() && device->waiting_bytes() == 10);
		}

		compute->work_outside_step([] {
			retire(1000000);
			return (uint64_t)0;
		});
		CHECK(device_ns() >= arrived + want.in_ns + want.out_ns + (1 + want.times_more) * 1000000);
		// The work counts 1 ms of the host's by the made-up costs. What the host really took of it, less than
		// that, is not the device's to add.
		const uint64_t more_ns = dynamic_cast<const EmulatedComputeDevice &>(*compute).counts().pad_ns;
		CHECK(more_ns >= want.times_more * 1000000 && more_ns < (1 + want.times_more) * 1100000);
	}
}

// A plan that says nothing of a device is of the host itself. One that says only its storage charges no core: an event
// runs at once, and a datagram goes straight to the network.
TEST(device_is_only_what_the_plan_says_of_it)
{
	Loop loop;
	StorageThread storage_thread;
	CHECK(EmulatedDevice::for_node(planned(""), 0, loop, storage_thread) == nullptr);
	const RunPlan storage_alone = planned("storage_mbs 20\nstorage_ms 0.5\n");
	const std::unique_ptr<EmulatedDevice> device = EmulatedDevice::for_node(storage_alone, 0, loop, storage_thread);
	CHECK(device != nullptr);
	NotedNetwork real;
	CHECK(&device->network(real) == &real);
	bool ran = false;
	device->gate().take_datagram(device_ns(), [&] { ran = true; });
	CHECK(ran && device->gate().is_open() && device->waiting_bytes() == 0);
}

// A CPU is emulated by the host's costs. A plan that says such a CPU and no costs is refused as the device is made, not
// before: calibrate reads that plan to measure them.
TEST(device_with_a_cpu_needs_the_hosts_costs)
{
	Loop loop;
	StorageThread storage_thread;
	const std::string cpu = "pad 4 4 100\ncache_kib 2048\n", products = "products 8 1 300\n", ops = "ops 8 120 1\n";
	CHECK_THROWS(EmulatedDevice::for_node(planned(cpu), 0, loop, storage_thread), std::runtime_error);
	CHECK_THROWS(EmulatedDevice::for_node(planned(cpu + products), 0, loop, storage_thread), std::runtime_error);
	CHECK_THROWS(EmulatedDevice::for_node(planned(cpu + ops), 0, loop, storage_thread), std::runtime_error);
	CHECK(EmulatedDevice::for_node(planned(cpu + ops + products), 0, loop, storage_thread) != nullptr);
}
