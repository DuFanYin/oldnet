// Tests of what a node's shard slot (runtime/node/shard.h) checks before it reads.
#include "runtime/node/shard.h"

#include <cstdint>
#include <format>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/clock.h"
#include "model/run/cpu_backend.h"
#include "protocol/io/compute.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/storage_thread.h"
#include "runtime/run_plan.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"
#include "tests/runtime/harness.h"
#include "tests/waiting.h"

using namespace model;
using namespace runtime;
using device::device_ns;

// A step's rows are each in their table, from the first to the last. One that is not is the program's fault, not a read
// that failed. A table that this node does not read is not looked at.
TEST(shard_rows_are_in_their_tables)
{
	TableInfo tables[tab_n];
	tables[tab_embd].there = true;
	tables[tab_embd].n_rows = 10;
	const auto refused = [&](std::vector<int32_t> rows, TableId of) {
		StepRows ids;
		ids.ids[of] = std::move(rows);
		try {
			check_rows(tables, ids);
		} catch (const std::logic_error &) {
			return true;
		}
		return false;
	};
	CHECK(!refused({ 0, 9 }, tab_embd) && refused({ 0, 10 }, tab_embd) && refused({ -1 }, tab_embd));
	CHECK(!refused({ 7 }, tab_ple));
}

// A load that waits for the storage is given up once another is asked. The protocol is told of the newest load alone,
// once the storage has had the time to read it, and of a load that is dropped not at all.
TEST(shard_load_in_the_storage_is_given_up_for_a_newer_one)
{
	const TinyModel tiny;
	RunPlan plan = take_plan(plan_with(""));
	plan.model = tiny.path;
	plan.settings.n_ctx = 64;
	const device::StorageSpec spec{ .rate_mbs = 2 };
	StorageThread storage_thread(spec);
	// The storage is busy with this until the test lets it go on, however long the loads take the host.
	std::promise<void> may_go_on;
	storage_thread.add_job(StorageAccess::read, protocol::Priority::background, device_ns(),
		[busy = may_go_on.get_future().share()] {
		busy.wait();
		return StorageWork{};
	}, [](uint64_t) {});
	CpuBackend cpu(1);
	CpuTurns turns;
	std::mutex mutex;
	std::vector<uint32_t> loaded;
	auto slot = std::make_unique<ShardSlot>(plan, 0, cpu.backend, turns, storage_thread, MakeComputeDevice{},
		ShardSlot::Hooks{ .log = [](const std::string &) {}, .loaded = [&](const protocol::ShardLoaded &load) {
		const std::lock_guard<std::mutex> lock(mutex);
		loaded.push_back(load.ok ? load.load_epoch : 0);
	} });
	const auto loads = [&] {
		const std::lock_guard<std::mutex> lock(mutex);
		return loaded;
	};
	uint64_t bytes = 0;
	// The host has read this load's weights, so it waits for the storage, or is about to.
	const auto is_read = [&](uint32_t epoch) {
		return slot->with_cpu(protocol::cpu_turn_order(1), [&](ShardSlot::ShardOnCpu &shard) {
			if (!shard.runner() || shard.load_epoch() != epoch)
				return false;
			bytes = shard.model()->w.bytes;
			return true;
		});
	};
	const auto always = [] { return true; };
	slot->load(0, 1, { .weights = true }, always);
	CHECK(tests::wait_until([&] { return is_read(1); }));
	const uint64_t asked_at = device_ns();
	slot->load(0, 2, { .weights = true }, always);
	CHECK(tests::wait_until([&] { return is_read(2); }));  // one thread loads, so it gave the first up
	CHECK(loads().empty());
	may_go_on.set_value();
	CHECK(tests::wait_until([&] { return !loads().empty(); }));
	const uint64_t took = device_ns() - asked_at;
	CHECK(took >= spec.duration_ns(0, bytes), std::format("{} ns for {} bytes at 2 MB/s", took, bytes));
	slot->load(0, 3, { .weights = true }, always);
	CHECK(tests::wait_until([&] { return is_read(3); }));
	slot->drop_load();
	slot.reset();
	CHECK(loads() == std::vector<uint32_t>({ 2 }));
}
