// Tests of what a node's shard slot (runtime/node/shard.h) checks before it reads.
#include "runtime/node/shard.h"

#include <cstdint>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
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

using namespace model;
using namespace runtime;

// A step's rows are each in their table, from the first to the last; one that is not is the program's fault, not a read
// that failed. A table this node does not read is not looked at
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

// A load whose weights the storage is still reading is given up once another is asked. The protocol is told of the
// newest load alone, once the storage has had the time to read it.
TEST(shard_load_in_the_storage_is_given_up_for_a_newer_one)
{
	const TinyModel tiny;
	const std::string plan_file = plan_with("");
	RunPlan plan = read_plan(plan_file);
	unlink(plan_file.c_str());
	plan.model = tiny.path;
	plan.set.n_ctx = 64;
	const device::StorageSpec spec{ .mbs = 2 };
	StorageThread storage_thread(spec);
	CpuBackend cpu(1);
	CpuTurns turns;
	std::mutex mutex;
	std::vector<uint32_t> loaded;
	ShardSlot slot(plan, 0, cpu.backend, turns, storage_thread, {},
		{ [](const std::string &) {}, [&](uint32_t epoch, bool ok) {
		std::lock_guard<std::mutex> lock(mutex);
		loaded.push_back(ok ? epoch : 0);
	} });
	const auto loads = [&] {
		std::lock_guard<std::mutex> lock(mutex);
		return loaded;
	};
	const auto always = [] { return true; };
	slot.load(0, 1, true, false, always);
	device::sleep_ns(100'000'000);
	CHECK(loads().empty() && storage_thread.counts().pieces > 0);  // the first is being read
	const uint64_t asked_at = device::device_ns();
	slot.load(0, 2, true, false, always);
	while (loads().empty() && device::device_ns() - asked_at < 10'000'000'000)
		device::sleep_ns(1'000'000);
	const uint64_t took = device::device_ns() - asked_at;
	uint64_t bytes = 0;
	slot.with_cpu(protocol::cpu_turn_order(1), [&](ShardSlot::Held &held) { bytes = held.model()->w.bytes; });
	CHECK(loads() == std::vector<uint32_t>({ 2 }));
	CHECK(took >= spec.ns(0, bytes) * 9 / 10, std::format("{} ns for {} bytes at 2 MB/s", took, bytes));
	device::sleep_ns(50'000'000);
	CHECK(loads().size() == 1);
}
