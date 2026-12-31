// Tests that what a unit says it takes at most (max_memory_bytes) is what the allocator hands out when it is full: no
// less, and not far more. This file replaces the program's operator new to count.
#include <malloc.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "protocol/base/memory.h"
#include "protocol/exchange/kept_ask_table.h"
#include "protocol/exchange/peer_log_progress.h"
#include "protocol/exchange/provider_slots.h"
#include "protocol/membership/liveness.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/membership/roster.h"
#include "protocol/transport/uplink.h"
#include "tests/check.h"
#include "tests/protocol/exchange/provider_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

// What the blocks allocated now take, each as allocated_bytes() says. It is reckoned from the size asked for, not from
// the block that malloc gave: a block used before may be 16 bytes larger than needed, so that would depend on the tests
// run earlier. The tests of this program run on one thread.
int64_t held_bytes = 0;

// The size asked for is kept before the block, in as many bytes as leave it aligned.
constexpr size_t size_header = alignof(std::max_align_t);

}  // namespace

void *operator new(size_t size)
{
	void *const start = std::malloc(size_header + size);
	if (!start)
		throw std::bad_alloc();
	*static_cast<size_t *>(start) = size;
	held_bytes += static_cast<int64_t>(allocated_bytes(size));
	return static_cast<char *>(start) + size_header;
}
void operator delete(void *block) noexcept
{
	if (!block)
		return;
	void *const start = static_cast<char *>(block) - size_header;
	held_bytes -= static_cast<int64_t>(allocated_bytes(*static_cast<size_t *>(start)));
	std::free(start);
}
void operator delete(void *block, size_t) noexcept { operator delete(block); }

namespace {

// make() returns a full unit in a unique_ptr. What it holds besides itself is at most `bound`, and at least
// `least_share` of it.
template <class Make> void check_bound(const std::string &unit, uint64_t bound, double least_share, Make &&make)
{
	const int64_t before = held_bytes;
	const auto full = make();
	const int64_t held = held_bytes - before - static_cast<int64_t>(allocated_bytes(sizeof(*full)));
	CHECK(held <= static_cast<int64_t>(bound) &&
			static_cast<double>(held) >= least_share * static_cast<double>(bound),
		std::format("{} holds {} bytes; its bound is {}", unit, held, bound));
}

const Layout layout = make_block_layout(2, 4, 80, 2);  // eight shards of ten nodes
const Timing timing;

GroupConfig make_config()
{
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	group_config.max_requesters = 1;
	return group_config;
}
const GroupConfig config = make_config();

StorageDiff with_extra_shard()
{
	StorageDiff storage_diff;
	storage_diff.add_extra(layout.S - 1);
	return storage_diff;
}

}  // namespace

// malloc takes this much for a block that it cuts anew, and never less. The sanitizer's malloc takes other amounts.
#ifndef __SANITIZE_ADDRESS__
TEST(held_memory_an_allocation_is_counted_as_malloc_takes_it)
{
	for (const size_t size : std::initializer_list<size_t>{ 1, 24, 25, 40, 41, 100, 1000 }) {
		std::vector<void *> blocks(1000);
		size_t least = SIZE_MAX;
		for (void *&block : blocks) {
			block = std::malloc(size);
			least = std::min(least, malloc_usable_size(block) + sizeof(size_t));
		}
		for (void *block : blocks)
			std::free(block);
		CHECK_EQ(least, allocated_bytes(size));
	}
}
#endif

// Every node has said what it stores and echoed, and then left an ask unanswered.
TEST(held_memory_of_the_peer_records)
{
	check_bound("PeerRecords", PeerRecords::max_memory_bytes(layout, config), 0.9, [] {
		auto peer_records = std::make_unique<PeerRecords>(timing, config.link, layout.N);
		const uint64_t start = common::s_to_ns(1);
		peer_records->start_process(at(start), Incarnation{ 1, 1 });
		for (int32_t node = 0; node < layout.N + config.max_requesters; node++) {
			Datagram datagram;
			datagram.sender = node;
			datagram.stamp = Stamp{ Incarnation{ 1, 7 }, at(start) };
			datagram.echo = Stamp{ peer_records->incarnation(), at(start) };
			if (node < layout.N)
				datagram.node_record.storage_diff = with_extra_shard();
			peer_records->record_datagram(datagram, at(start));
			peer_records->record_ask(node, at(start + 1));
		}
		return peer_records;
	});
}

TEST(held_memory_of_the_liveness)
{
	check_bound("Liveness", Liveness::max_memory_bytes(layout), 0.8,
		[] { return std::make_unique<Liveness>(timing, config.link, layout.N); });
}

TEST(held_memory_of_the_roster)
{
	const Env env{ 0, layout, config, timing, 0, Duration{} };
	Placement placement(env.graph);
	for (int32_t node = 0; node < layout.N; node++)  // so that what follows takes nothing more in `placement`
		placement.update_node(node, (layout.home_shard(node) + 1) % layout.S, { 0, 1, 2, 3, 4, 5, 6, 7 },
			with_extra_shard().extra_shards());
	check_bound("Roster", Roster::max_memory_bytes(layout, config), 0.8, [&] {
		auto roster = std::make_unique<Roster>(env, placement);
		for (int32_t node = 1; node < layout.N; node++) {
			Datagram datagram;
			datagram.sender = node;
			datagram.stamp = Stamp{ Incarnation{ 1, 7 }, at(1) };
			datagram.roster_entries = { RosterEntry{ node, Incarnation{ 1, 7 }, 1,
				(layout.home_shard(node) + 1) % layout.S, with_extra_shard(),
				{ 0, 1, 2, 3, 4, 5, 6, 7 } } };
			roster->record_datagram(datagram, Incarnation{ 1, 1 }, at(1));
		}
		return roster;
	});
}

// Each node is a guest, has left one shard and stores one beyond the layout: what the budget expects.
TEST(held_memory_of_the_placement)
{
	const Graph graph(layout, config);
	check_bound("Placement", Placement::expected_memory_bytes(layout), 0.6, [&] {
		auto placement = std::make_unique<Placement>(graph);
		for (int32_t node = 0; node < layout.N; node++) {
			const int32_t home = layout.home_shard(node);
			placement->update_node(
				node, (home + 1) % layout.S, { (home + 2) % layout.S }, { (home + 3) % layout.S });
		}
		return placement;
	});
}

TEST(held_memory_of_the_log_progress)
{
	check_bound("PeerLogProgress", PeerLogProgress::max_memory_bytes(layout.G, layout.N), 0.9, [] {
		auto progress = std::make_unique<PeerLogProgress>(layout.G, layout.N);
		for (int32_t node = 0; node < layout.N; node++)
			progress->set_progress(node, { layout.stage(layout.home_shard(node)), node },
				{ (layout.stage(layout.home_shard(node)) + 1) % layout.G, node });
		return progress;
	});
}

TEST(held_memory_of_the_provider_slots)
{
	constexpr int providers = 5;
	constexpr uint64_t names = 200;
	check_bound("ProviderSlots", ProviderSlots::max_memory_bytes(providers, names), 0.9, [&] {
		auto slots = std::make_unique<ProviderSlots>(providers);
		for (int32_t node = 0; node < static_cast<int32_t>(names); node++)
			slots->add_asked_count(node, 1);
		return slots;
	});
}

// Every ask is for a name of its own and for as many ranges as one datagram asks for.
TEST(held_memory_of_the_kept_asks)
{
	constexpr size_t asks = 200;
	const provider_fixture::OneProvider fixture;
	check_bound("KeptAskTable", KeptAskTable::max_memory_bytes(asks), 0.95, [&] {
		auto table = std::make_unique<KeptAskTable>(fixture.env, fixture.verify, fixture.local_values,
			LocalPlace::run, ByPriority<size_t>{ { asks, 0, 0, 0 } });
		for (int32_t step = 0; step < static_cast<int32_t>(asks); step++)
			for (uint32_t range = 0; range < PieceAssembly::max_missing_ranges; range++)
				table->add(Ask{ stage_output_name(fixture.request, 0, step), 2 * range * piece_bytes,
						   piece_bytes },
					1, { .came_at = at(100), .read_through = {} });
		return table;
	});
}

// The link is never idle, and each piece that leaves is the first of a value of two, of which the other is never asked
// for. So each has a record and a place of its own, and the place stays in `owed`. They are at their most just before a
// scan, which comes at the first tick after a refresh interval.
TEST(held_memory_of_what_the_uplink_sent)
{
	const Link link = config.link;
	const uint64_t bound = Uplink::max_sent_record_bytes(timing, link);
	const SharedBytes bytes = share(std::vector<char>(2 * piece_bytes));
	const int64_t before = held_bytes;
	Uplink uplink(timing, link, 0, 2 * piece_bytes);
	int64_t most = 0;
	int32_t step = 0;
	uint64_t scanned_at = 0;
	for (uint64_t now = 0; ns(now) < 2 * timing.failure_timeout; now += timing.max_wakeup_delay.ns()) {
		// until the link has been given as much as it takes ahead, and a piece waits
		do {
			const Ask ask{ stage_output_name(RequestId{ 99, 1 }, 0, step++), 0, piece_bytes };
			uplink.enqueue_pieces(1, ask, bytes, { .came_at = at(now), .read_through = at(now) }, link);
			uplink.send_ready_pieces(at(now), [](int32_t) { return false; },
				[&](int32_t, Piece &&piece) { uplink.occupy_link(piece.bytes.size(), at(now)); });
		} while (!uplink.next_wakeup_at());
		most = std::max(most, held_bytes - before);
		if (ns(now - scanned_at) >= timing.refresh_interval + timing.tick_interval) {
			scanned_at = now;
			uplink.expire_records(at(now));
		}
	}
	CHECK(most <= static_cast<int64_t>(bound) && static_cast<double>(most) >= 0.9 * static_cast<double>(bound),
		std::format("the uplink holds {} bytes; its bound is {}", most, bound));
}
