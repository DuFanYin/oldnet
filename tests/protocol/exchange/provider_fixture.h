// Node 0 of the lane fixture, asked for values by others. For tests of the asks it keeps and of what it sends.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/exchange/kept_ask_table.h"
#include "protocol/exchange/provider.h"
#include "protocol/optimize/kept_asks.h"
#include "tests/protocol/serving/lane_fixture.h"
#include "tests/protocol/times.h"

namespace provider_fixture {

using namespace protocol;

constexpr uint32_t piece_size = piece_bytes;
inline const RequestId other_request{ 9, 1 };  // a request the lane does not compute

// The fixture's config with this size for a shard of stage 0, ranges of `range_bytes`, and this uplink rate.
inline GroupConfig make_config(uint64_t range_bytes, uint64_t shard_bytes, double up_mbit = Link{}.up_mbit)
{
	GroupConfig group_config = lane_fixture::OneLane::make_group_config(make_block_layout(2, 1, 5, 1));
	group_config.range_bytes = range_bytes;
	group_config.model.stages[0].weights_bytes = shard_bytes;
	group_config.link.up_mbit = up_mbit;
	return group_config;
}

// The node with its lane, its storage, its uplink, and its providing side with kept asks on. A read from its storage
// finishes when the test says so.
struct OneProvider : lane_fixture::OneLane {
	const Timing &timing = env.timing;
	const Link &link = env.config.link;
	Uplink uplink;
	std::optional<OnDemandValues> on_demand_values;
	LocalValues local_values;
	Provider provider;
	KeptAskProvider kept_ask_provider;
	NodeRecord node_record;
	uint64_t now = common::s_to_ns(1);
	explicit OneProvider(GroupConfig used_config = make_config(GroupConfig{}.range_bytes, 0),
		uint64_t max_value_bytes = 100 * piece_size, Layout used_layout = make_block_layout(2, 1, 5, 1))
		: OneLane(0, std::move(used_config), std::move(used_layout)),
		  uplink(env.timing, env.config.link, 0, max_value_bytes),
		  local_values(env, lane, headers, logs, hosted_shard, stored_objects, storage, env.config.range_bytes,
			  changes),
		  provider(env, verify, uplink, local_values),
		  kept_ask_provider(env, verify, local_values)
	{
		node_record.shard = hosted_shard.current_shard();
		provider.attach(&kept_ask_provider);
	}
	std::map<ValueName, std::vector<char>> logged_values;  // what its logs hold, as the storage reads it
	void put_in_log(const LogId &id, const ValueName &name, std::vector<char> bytes)
	{
		logs.put(id, name, share(std::vector<char>(bytes)), storage);
		logged_values[name] = std::move(bytes);
	}
	// The lane computes `request`: the request itself is here, and the node says its weights are loaded.
	void start_run()
	{
		switch_request(request);
		node_record.is_loaded = true;
	}
	// The lane computes this request, in place of the one before if there is one.
	void switch_request(const RequestId &next_request)
	{
		begin_request(next_request);
		put_request(next_request);
		on_demand_values.emplace(*lane.run(), hosted_shard, compute);
		local_values.on_run_changed(&*on_demand_values);
		provider.on_run_changed();
	}
	std::set<std::pair<int32_t, ValueName>> recorded_asks;  // who asked for what, so far
	Answer receive_ask(
		int32_t node, const ValueName &name, Priority priority = Priority::step, bool only_if_held = false)
	{
		Datagram datagram;
		datagram.sender = node;
		datagram.asks = { Ask{ name, 0, 0, only_if_held, priority } };
		recorded_asks.emplace(node, name);
		return provider.answer_asks(datagram, node_record, at(now)).answers.at(0);
	}
	// How many of recorded_asks this table keeps.
	size_t count_kept(const KeptAskTable &table) const
	{
		return static_cast<size_t>(std::count_if(recorded_asks.begin(), recorded_asks.end(),
			[&](const auto &ask) { return table.find(ask.second, ask.first) != nullptr; }));
	}
	// How many of them the hook keeps.
	size_t count_kept_by_hook() const
	{
		std::set<int32_t> askers;
		for (const auto &[asker, name] : recorded_asks)
			askers.insert(asker);
		size_t count = 0;
		for (int32_t asker : askers)
			count += kept_ask_provider.expected_refresh_from(asker).count;
		return count;
	}
	// The names of the run that came to be held or were dropped since the last call, table rows read from its
	// storage included.
	std::vector<ValueName> take_held_changes()
	{
		std::vector<ValueName> held_changed = ChangeList::take(changes.held_changed);
		for (const ValueName &name : ChangeList::take(changes.new_header_values))
			held_changed.push_back(name);
		for (const ValueName &name : changes.logs_read_for_peers)
			if (name.kind == ValueKind::table_rows)
				held_changed.push_back(name);
		return held_changed;
	}
	// Looks at the kept asks, as a node does in its reconcile. Returns the nodes to tell that their value will not
	// come.
	std::set<int32_t> answer_kept_asks()
	{
		const std::vector<ValueName> held_changed = take_held_changes();
		std::set<int32_t> unavailable_askers;
		if (lane.run())
			unavailable_askers =
				provider.answer_kept_asks(LocalPlace::run, held_changed, node_record, at(now));
		provider.answer_kept_asks(LocalPlace::stored_objects, ChangeList::take(changes.ranges_read_for_peers),
			node_record, at(now));
		provider.answer_kept_asks(
			LocalPlace::logs, ChangeList::take(changes.logs_read_for_peers), node_record, at(now));
		return unavailable_askers;
	}
	std::map<std::pair<int32_t, ValueName>, std::vector<char>> sent_bytes;  // the bytes sent, by receiver and name
	// One tick: finishes the reads that were started, looks at the kept asks, sends what the uplink takes until the
	// next tick, and starts new reads. received: the names each node was sent pieces of.
	void run_tick(std::map<int32_t, std::set<ValueName>> &received)
	{
		for (const auto &[id, name] : std::exchange(storage.log_reads, {})) {
			logs.finish_read(id, name, true);
			local_values.finish_log_read(name, true, std::vector<char>(logged_values.at(name)), at(now));
		}
		for (const ValueName &name : std::exchange(storage.ranges, {})) {
			const uint64_t offset = static_cast<uint64_t>(name.step) * env.config.range_bytes;
			local_values.finish_range_read(name, true,
				std::vector<char>(
					std::min(env.config.range_bytes, env.graph.stored_object_bytes(name) - offset),
					'a'),
				at(now));
		}
		for (const auto &[name, tokens] : std::exchange(storage.rows, {}))
			local_values.finish_rows_read(name, std::vector<char>(piece_size, 'r'), at(now));
		if (lane.run())
			on_demand_values->start_ready_jobs();
		answer_kept_asks();
		// As often as the uplink asks to be called, until the next tick.
		for (uint64_t send_at = now; send_at != 0 && at(send_at) < at(now) + timing.tick_interval;
			send_at = uplink.next_wakeup_at().value_or(no_time).ns())
			uplink.send_ready_pieces(
				at(send_at), [](int32_t) { return false; }, [&](int32_t node, const Piece &piece) {
				uplink.occupy_link(piece.bytes.size(), at(send_at));
				received[node].insert(piece.name);
				sent_bytes[{ node, piece.name }].insert(
					sent_bytes[{ node, piece.name }].end(), piece.bytes.begin(), piece.bytes.end());
			});
		local_values.start_reads(at(now));
	}
};

}  // namespace provider_fixture
