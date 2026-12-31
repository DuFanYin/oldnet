// A node of a small two-stage layout that asks for what it lacks. For tests of whom it asks, when, and for what.
#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/exchange/fetcher.h"
#include "protocol/membership/membership.h"
#include "protocol/optimize/kept_asks.h"
#include "protocol/serving/on_demand_values.h"
#include "tests/protocol/exchange/peers_fixture.h"
#include "tests/protocol/serving/lane_fixture.h"
#include "tests/protocol/times.h"

namespace fetcher_fixture {

using namespace protocol;

// The node with its lane, its storage, what it knows of the others, and its fetching side with kept asks on. The test
// moves `now`. What another node says arrives at once.
struct OneFetcher : lane_fixture::OneLane {
	const Timing &timing = env.timing;
	const uint64_t retry_interval = timing.retry_interval(env.config.link).ns();
	std::vector<int32_t> changed_nodes;
	Membership membership;
	std::optional<OnDemandValues> on_demand_values;
	Fetcher fetcher;
	KeptAskFetcher kept_ask_fetcher;
	uint64_t now = common::s_to_ns(1);
	explicit OneFetcher(int32_t id = 1, const Layout &block_layout = make_block_layout(2, 1, 8, 1))
		: OneFetcher(id, block_layout, make_group_config(block_layout))
	{
	}
	OneFetcher(int32_t id, const Layout &block_layout, const GroupConfig &block_config)
		: OneLane(id, block_config, block_layout),
		  membership(env, changed_nodes),
		  fetcher(env, verify, membership.peer_records(), membership.placement(), membership.liveness(),
			  stored_objects, hosted_shard, storage, headers, logs, lane),
		  kept_ask_fetcher(env, membership.peer_records(), lane, hosted_shard, headers, fetcher)
	{
		fetcher.attach(&kept_ask_fetcher);
	}
	// The lane computes `request` from its start: the request itself is here and the shard's weights are loaded.
	void start_run()
	{
		load_weights();
		switch_request(request);
	}
	// The lane computes this request, in place of the one before if there is one.
	void switch_request(const RequestId &next_request)
	{
		begin_request(next_request);
		put_request(next_request);
		on_demand_values.emplace(*lane.run(), hosted_shard, compute);
		fetcher.on_run_changed(&*on_demand_values);
		advance();
	}
	// The lane does all it can.
	void advance()
	{
		while (lane.run()->advance()) {
		}
	}
	// The node says how far it is in the lane's request: its KV cache is after step `kv_cache_step`, and its log is
	// complete through `log_step`. It has just heard this node. alive_node: it has also just heard that node (-1:
	// none).
	void receive_record(
		int32_t node, int32_t kv_cache_step, int32_t log_step = before_first_step, int32_t alive_node = -1)
	{
		peers_fixture::receive_record(membership, lane.run() ? lane.request() : request, log_step, node,
			layout.home_shard(node), kv_cache_step, now, now, -1, alive_node);
	}
	// A datagram from the node, in the incarnation it always speaks in.
	Datagram make_datagram(int32_t node) const
	{
		Datagram datagram;
		datagram.sender = node;
		datagram.stamp = Stamp{ peers_fixture::incarnation_of(node), at(now) };
		datagram.echo = Stamp{ membership.peer_records().incarnation(), at(now) };
		return datagram;
	}
	void receive_answer(int32_t node, const ValueName &name, bool is_held, bool is_ask_kept = false)
	{
		Datagram datagram = make_datagram(node);
		const Answer::Kind not_held = is_ask_kept ? Answer::Kind::ask_kept : Answer::Kind::not_held;
		datagram.answers = { Answer{ name, is_held ? Answer::Kind::sending : not_held } };
		fetcher.record_answers(datagram);
	}
	// A piece of a value of `size` bytes arrives from the node.
	void receive_piece(
		int32_t node, const ValueName &name, uint32_t size, uint32_t piece_index = 0, uint8_t parity_count = 0)
	{
		fetcher.take_piece(Piece{ name, piece_index * piece_bytes, size, std::vector<char>(piece_bytes, 'x'),
					   parity_count },
			node, peers_fixture::incarnation_of(node), at(now));
	}
	// What it asks for at this moment, as in a node's reconcile. shard_peers: who is with it on its shard.
	// more_for_storage: what it is to pull into its storage besides the weights.
	OutgoingAsks prepare_asks(const ShardPeers &shard_peers = {}, const MoreForStorage &more_for_storage = {})
	{
		if (lane.run())
			lane.run()->record_idle_since(at(now));
		const std::vector<ValueName> held_changed = changes.take_held_changed_of_run();
		ChangeList since_last = std::exchange(changes, {});
		since_last.held_changed = held_changed;
		since_last.changed_nodes = membership.take_changed_nodes(at(now));
		return fetcher.prepare_asks(since_last, shard_peers, more_for_storage, at(now));
	}
};

// The nodes that were asked for this name, in order.
inline std::vector<int32_t> nodes_asked_for(const OutgoingAsks &outgoing, const ValueName &name)
{
	std::vector<int32_t> nodes;
	for (const OutgoingAsks::OutgoingAsk &outgoing_ask : outgoing.all)
		if (outgoing_ask.ask && outgoing_ask.ask->name == name)
			nodes.push_back(outgoing_ask.node);
	return nodes;
}
inline std::set<ValueName> names_asked_of(const OutgoingAsks &outgoing, int32_t node)
{
	std::set<ValueName> names;
	for (const OutgoingAsks::OutgoingAsk &outgoing_ask : outgoing.all)
		if (outgoing_ask.ask && outgoing_ask.node == node)
			names.insert(outgoing_ask.ask->name);
	return names;
}

}  // namespace fetcher_fixture
