// Tests of Placement (protocol/membership/placement.h): a shard's list as the nodes say where they are, a value's
// candidates in the order they are tried, and each asker's counterpart among the nodes present. Most use two stages of
// two shards and nine nodes: node n's home is n mod 4, so shard 0 has three.
#include <algorithm>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/membership/placement.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Layout layout = make_block_layout(2, 2, 9, 1);
const RequestId request{ 9, 1 };

// A group config for the layout, with one range for each shard's weights and for the tables of each stage that reads
// some.
GroupConfig make_config(const Layout &layout)
{
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	for (int stage = 0; stage < layout.G; stage++) {
		group_config.model.stages[(size_t)stage].weights_bytes = group_config.range_bytes;
		group_config.model.stages[(size_t)stage].tables_bytes =
			layout.reads_tables(stage) ? group_config.range_bytes : 0;
	}
	return group_config;
}

// The nodes on the lists of a stage's shards, shard by shard.
std::vector<int32_t> nodes_of_stage(const Placement &placement, int stage)
{
	std::vector<int32_t> nodes;
	for (int32_t shard : placement.graph.stage_shards(stage))
		for (int32_t node : placement.listed_nodes(shard))
			nodes.push_back(node);
	return nodes;
}

}  // namespace

// Who is on which list, as each node said, and the candidates of each kind of value, in order.
TEST(placement_lists_the_candidates_of_each_kind_of_value)
{
	const Graph graph(layout, make_config(layout));
	const Placement placement(graph);
	CHECK(placement.listed_nodes(0) == (std::vector<int32_t>{ 0, 4, 8 }) &&
		placement.listed_nodes(1) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(nodes_of_stage(placement, 0) == (std::vector<int32_t>{ 0, 4, 8, 1, 5 }));
	// A node away from its home is on the list of the shard it is on, after that shard's own nodes, and still on
	// its home's list. The tables change when it moves, and only then.
	Placement moved(graph);
	CHECK(moved.update_node(6, 1, {}, {}));
	CHECK(!moved.update_node(6, 1, {}, {}));
	CHECK(moved.listed_nodes(1) == (std::vector<int32_t>{ 1, 5, 6 }));
	CHECK(moved.listed_nodes(2) == placement.listed_nodes(2));
	CHECK(nodes_of_stage(moved, 0) == (std::vector<int32_t>{ 0, 4, 8, 1, 5, 6 }) &&
		moved.candidate_nodes(graph.candidates(weights_name(1, 0))) == (std::vector<int32_t>{ 1, 5, 6 }));
	CHECK(moved.guest_shard_of(6) == 1);
	CHECK(moved.is_listed_on(6, 1));
	CHECK(moved.is_listed_on(6, 2));
	CHECK(!moved.is_listed_on(6, 3));
	CHECK(moved.update_node(6, 3, {}, {}));
	CHECK(moved.listed_nodes(1) == placement.listed_nodes(1));
	CHECK(moved.listed_nodes(3).back() == 6);
	CHECK(moved.update_node(6, 2, {}, {}));
	// On no shard: still on its home's list, but not on the shard.
	const uint64_t version_before = moved.version();
	CHECK(moved.update_node(6, -1, {}, {}));
	CHECK(!moved.update_node(6, -1, {}, {}));
	CHECK(moved.version() == version_before + 1);
	CHECK(!moved.is_on_shard(6, 2));
	CHECK(moved.listed_nodes(2) == placement.listed_nodes(2));
	CHECK(moved.update_node(6, 2, {}, {}));
	CHECK(moved.guest_shard_of(6) == -1);
	CHECK(moved.listed_nodes(3) == placement.listed_nodes(3));
	CHECK(nodes_of_stage(moved, 1) == nodes_of_stage(placement, 1));
	CHECK(!moved.update_node(layout.N, 0, {}, {}));
	CHECK(placement.candidate_nodes(graph.candidates(partial_sum_name(request, 1, 3, 5))) ==
		(std::vector<int32_t>{ 1, 5 }));
	CHECK(placement.candidate_nodes(graph.candidates(sum_name(request, 0, 3, 5))) == nodes_of_stage(placement, 0));
	// added by the next stage
	CHECK(placement.candidate_nodes(graph.candidates(sum_name(request, 0, handoff_allreduce, 5))) ==
		nodes_of_stage(placement, 1));
	// A stage output: the stage's nodes, which make it, then the next stage's, which take it.
	std::vector<int32_t> outputs = nodes_of_stage(placement, 0);
	for (int32_t node : nodes_of_stage(placement, 1))
		outputs.push_back(node);
	CHECK(placement.candidate_nodes(graph.candidates(stage_output_name(request, 0, 5))) == outputs &&
		placement.candidate_nodes(graph.candidates(stage_output_name(request, 1, 5))) ==
			nodes_of_stage(placement, 1));
	// A token: the nodes of the last stage, which make it; those of stage 0, which take it; its requester.
	std::vector<int32_t> tokens = nodes_of_stage(placement, 1);
	for (int32_t node : nodes_of_stage(placement, 0))
		tokens.push_back(node);
	tokens.push_back(9);
	// The request: every node, stage by stage, then its requester.
	std::vector<int32_t> every = outputs;
	every.push_back(9);
	CHECK(placement.candidate_nodes(graph.candidates(token_name(request, 5))) == tokens &&
		placement.candidate_nodes(graph.candidates(request_name(request))) == every);
	// A shard's weights: the nodes that store them, then those on the shard.
	CHECK(placement.candidate_nodes(graph.candidates(weights_name(1, 0))) == (std::vector<int32_t>{ 1, 5 }));
	// A stage's tables: the nodes that store them by the layout. The same for its table rows.
	CHECK(placement.candidate_nodes(graph.candidates(tables_name(0, 0))) ==
			placement.candidate_nodes(graph.candidates(table_rows_name(request, 0, 3))) &&
		!placement.candidate_nodes(graph.candidates(tables_name(0, 0))).empty());
	// None of these has a counterpart.
	CHECK(placement.counterpart(weights_name(1, 0), 1, 6) == -1 &&
		placement.counterpart(tables_name(0, 0), 1, 6) == -1);
	// A node still holds values from a shard it left. It is a candidate for what is made there, after the nodes on
	// the shard, but it is not on the shard's list. What it says last is all that counts.
	Placement with_former(graph);
	CHECK(with_former.update_node(6, 2, { 1 }, {}));
	CHECK(!with_former.update_node(6, 2, { 1 }, {}));
	CHECK(with_former.listed_nodes(1) == placement.listed_nodes(1));
	CHECK(nodes_of_stage(with_former, 0) == nodes_of_stage(placement, 0));
	CHECK(with_former.candidate_nodes(graph.candidates(partial_sum_name(request, 1, 3, 5))) ==
		(std::vector<int32_t>{ 1, 5, 6 }));
	// Stage 0's output: its nodes and node 6, then stage 1's others, which take it.
	std::vector<int32_t> outputs_with_former{ 0, 4, 8, 1, 5, 6 };
	for (int32_t node : nodes_of_stage(placement, 1))
		if (node != 6)
			outputs_with_former.push_back(node);
	CHECK(with_former.candidate_nodes(graph.candidates(stage_output_name(request, 0, 5))) == outputs_with_former &&
		with_former.candidate_nodes(graph.candidates(weights_name(1, 0))) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(with_former.update_node(6, 2, { 0 }, {}) && !with_former.update_node(6, 2, { 0, 0 }, {}) &&
		with_former.candidate_nodes(graph.candidates(partial_sum_name(request, 1, 3, 5))) ==
			(std::vector<int32_t>{ 1, 5 }));
	CHECK(with_former.candidate_nodes(graph.candidates(partial_sum_name(request, 0, 3, 5))) ==
		(std::vector<int32_t>{ 0, 4, 8, 6 }));
	CHECK(with_former.update_node(6, 2, {}, {}) &&
		with_former.candidate_nodes(graph.candidates(stage_output_name(request, 0, 5))) == outputs &&
		!with_former.update_node(layout.N, 0, { 1 }, {}));
	// it is on that shard: listed once
	CHECK(with_former.update_node(5, 1, { 1 }, {}) &&
		with_former.candidate_nodes(graph.candidates(partial_sum_name(request, 1, 3, 5))) ==
			(std::vector<int32_t>{ 1, 5 }));
	// Nodes that store a shard's weights beyond the layout. They are candidates for the weights, after all the
	// others, and for nothing made on the shard. What each says last is all that counts.
	const auto weights = [&](int32_t shard) {
		return with_former.candidate_nodes(graph.candidates(weights_name(shard, 0)));
	};
	CHECK(with_former.update_node(6, 2, {}, { 1 }));
	CHECK(!with_former.update_node(6, 2, {}, { 1 }));
	CHECK(with_former.update_node(0, 0, {}, { 1 }));
	CHECK(weights(1) == (std::vector<int32_t>{ 1, 5, 0, 6 }));
	CHECK(with_former.candidate_nodes(graph.candidates(partial_sum_name(request, 1, 3, 5))) ==
		(std::vector<int32_t>{ 1, 5 }));
	CHECK(with_former.update_node(6, 2, {}, { 3, 0 }));
	CHECK(weights(1) == (std::vector<int32_t>{ 1, 5, 0 }));
	CHECK(weights(0) == (std::vector<int32_t>{ 0, 4, 8, 6 }));
	CHECK(weights(3) == (std::vector<int32_t>{ 3, 7, 6 }));
	CHECK(weights(2) == placement.candidate_nodes(graph.candidates(weights_name(2, 0))));
	CHECK(!with_former.update_node(6, 2, {}, { 0, 3, 3 }));
	CHECK(with_former.update_node(6, 2, {}, {}));
	CHECK(weights(0) == placement.candidate_nodes(graph.candidates(weights_name(0, 0))));
	CHECK(!with_former.update_node(layout.N, 0, {}, { 0 }));
	// A node goes to another shard, with former and extra shards, and comes back: every list is as before.
	const Layout nine_shards = make_block_layout(3, 3, 22, 3);
	const Graph graph3(nine_shards, make_config(nine_shards));
	Placement returned(graph3);
	const Placement plain(graph3);
	CHECK(returned.update_node(20, 7, { 0 }, { 3 }) &&
		returned.update_node(20, nine_shards.home_shard(20), {}, {}));
	for (int stage = 0; stage < nine_shards.G; stage++)
		CHECK(nodes_of_stage(returned, stage) == nodes_of_stage(plain, stage) &&
			returned.candidate_nodes(graph3.candidates(stage_output_name(request, stage, 5))) ==
				plain.candidate_nodes(graph3.candidates(stage_output_name(request, stage, 5))));
	CHECK(returned.candidate_nodes(graph3.candidates(token_name(request, 5))) ==
		plain.candidate_nodes(graph3.candidates(token_name(request, 5))));
}

// The counterpart is the producer at the asker's own position on the shard that makes the value for it, so each
// producer has one asker. Three stages of three shards and 22 nodes: three on each of shards 0 to 3, two on each of the
// others.
TEST(placement_pairs_askers_and_producers_by_position)
{
	const Layout nine_shards = make_block_layout(3, 3, 22, 3);
	const Graph graph(nine_shards, make_config(nine_shards));
	const Placement placement(graph);
	CHECK(placement.listed_nodes(3) == (std::vector<int32_t>{ 3, 12, 21 }) &&
		placement.listed_nodes(0) == (std::vector<int32_t>{ 0, 9, 18 }));
	// Stage 1's output, taken by stage 2: six askers and six producers, each paired by rank and by position on the
	// shard.
	std::set<int32_t> producers;
	for (int32_t node : nodes_of_stage(placement, 2))
		producers.insert(
			placement.counterpart(stage_output_name(request, 1, 5), nine_shards.home_shard(node), node));
	CHECK(producers == (std::set<int32_t>{ 3, 4, 5, 12, 13, 14 }));
	CHECK(placement.counterpart(stage_output_name(request, 1, 5), 7, 7) == 4 &&
		placement.counterpart(stage_output_name(request, 1, 5), 7, 16) == 13);
	// Stage 0's output: its shards have three nodes too, so the third node on shard 3 has a producer of its own.
	CHECK(placement.counterpart(stage_output_name(request, 0, 5), 3, 3) == 0);
	CHECK(placement.counterpart(stage_output_name(request, 0, 5), 3, 12) == 9);
	CHECK(placement.counterpart(stage_output_name(request, 0, 5), 3, 21) == 18);
	CHECK(placement.counterpart(stage_output_name(request, 0, 5), 4, 13) == 10);
	// A partial sum: from its shard. A slice of a sum: from the shard of the slice's rank, in the stage that adds
	// the sum. A token: from the last stage's shard of the asker's rank.
	CHECK(placement.counterpart(partial_sum_name(request, 4, 0, 5), 3, 12) == 13 &&
		placement.counterpart(slice_name(partial_sum_name(request, 4, handoff_allreduce, 5), 0), 6, 6) == 4);
	CHECK(placement.counterpart(slice_name(sum_name(request, 1, 0, 5), 1), 3, 3) == 4 &&
		placement.counterpart(slice_name(sum_name(request, 1, 0, 5), 1), 5, 14) == 13);
	CHECK(placement.counterpart(slice_name(sum_name(request, 0, handoff_allreduce, 5), 2), 3, 12) == 14 &&
		placement.counterpart(token_name(request, 5), 1, 10) == 16);
	// More askers on a shard than producers: they start over (a guest on shard 7 is its third node). There is no
	// counterpart for a value the asker's own shard makes, nor for a whole sum, which any node that added it holds.
	Placement with_guest(graph);
	with_guest.update_node(20, 7, {}, {});
	CHECK(with_guest.counterpart(stage_output_name(request, 1, 5), 7, 20) == 4 &&
		with_guest.counterpart(stage_output_name(request, 1, 5), 7, 16) == 13);
	CHECK(placement.counterpart(partial_sum_name(request, 4, 0, 5), 4, 4) == -1 &&
		placement.counterpart(slice_name(sum_name(request, 1, 0, 5), 1), 4, 13) == -1);
	CHECK(placement.counterpart(sum_name(request, 1, 0, 5), 3, 3) == -1 &&
		placement.counterpart(token_name(request, 5), 7, 7) == -1);
}

// The pairing among the nodes present. If a producer fails, the askers are spread over the others, one each before any
// has two. If an asker fails too, the rest are one to one again. A node on another shard, or on none, is not paired at
// its home, though its home's list keeps it. Guests come after the nodes at home, by id. A guest finds the same
// position in its own placement, which has it at its home.
TEST(placement_pairs_only_the_nodes_present)
{
	// shard 3 (stage 1, rank 0): nodes 3, 12, 21; shard 0: nodes 0, 9, 18
	const Layout nine_shards = make_block_layout(3, 3, 22, 3);
	const Graph graph(nine_shards, make_config(nine_shards));
	Placement placement(graph);
	const ValueName output = stage_output_name(request, 0, 5);
	const auto set_failed = [&](const std::set<int32_t> &failed) {
		for (int32_t node = 0; node < nine_shards.N; node++)
			placement.set_failed(node, failed.count(node) > 0);
	};
	const auto counterpart_of = [&](int32_t asker) { return placement.counterpart(output, 3, asker); };
	CHECK(counterpart_of(3) == 0 && counterpart_of(12) == 9 && counterpart_of(21) == 18);
	set_failed({ 9 });
	CHECK(counterpart_of(3) == 0);
	CHECK(counterpart_of(12) == 18);
	CHECK(counterpart_of(21) == 0);
	CHECK(placement.counterpart(output, 3, 12, true) == 9);
	set_failed({ 9, 12 });
	CHECK(counterpart_of(3) == 0 && counterpart_of(21) == 18);
	set_failed({ 0, 9, 18 });
	CHECK(counterpart_of(3) == -1);
	set_failed({});
	// Node 9 goes to shard 4, node 18 to none.
	CHECK(placement.is_on_shard(9, 0) && !placement.is_on_shard(9, 4));
	placement.update_node(9, 4, {}, {});
	CHECK(placement.is_on_shard(9, 4));
	CHECK(!placement.is_on_shard(9, 0));
	CHECK(placement.is_on_shard(0, 0));
	CHECK(counterpart_of(12) == 18);
	CHECK(placement.counterpart(output, 3, 12, true) == 18);
	placement.update_node(18, -1, {}, {});
	CHECK(!placement.is_on_shard(18, 0) && placement.guest_shard_of(18) == -1 &&
		placement.listed_nodes(0) == (std::vector<int32_t>{ 0, 9, 18 }));
	CHECK(counterpart_of(3) == 0 && counterpart_of(12) == 0);
	placement.update_node(18, 0, {}, {});
	placement.update_node(9, 0, {}, {});
	CHECK(placement.is_on_shard(18, 0));
	CHECK(placement.is_on_shard(9, 0));
	CHECK(!placement.is_on_shard(9, 4));
	CHECK(counterpart_of(12) == 9);
	// Nodes 4 and 13, at home on shard 4, are guests of shard 3: the fourth and the fifth node on it.
	placement.update_node(4, 3, {}, {});
	placement.update_node(13, 3, {}, {});
	CHECK(counterpart_of(4) == 0 && counterpart_of(13) == 9 && counterpart_of(21) == 18);
	// node 13's own: it has node 4 as a guest of shard 3, and itself only at its home
	Placement placement_of_13(graph);
	placement_of_13.update_node(4, 3, {}, {});
	CHECK(placement_of_13.counterpart(output, 3, 13) == 9);
}

// Random moves, former shards, extra shards and failures, against lists put together here. A name's candidates are each
// listed once, where they first come, and their keys are in that order. The counterparts are counted off among the
// nodes present. count_listed_before counts the lists before a shard.
TEST(placement_equals_plain_lists_after_random_changes)
{
	const Layout layout = make_block_layout(3, 2, 32, 2);
	const Graph graph(layout, make_config(layout));
	Placement placement(graph);
	struct NodeState {
		int32_t shard;
		std::vector<int32_t> former_shards, extra_shards;
		bool has_failed = false;
	};
	std::vector<NodeState> states((size_t)layout.N);
	for (int32_t node = 0; node < layout.N; node++)
		states[(size_t)node].shard = layout.home_shard(node);
	uint32_t seed = 7;
	const auto one_of = [&](int n) {
		return (int32_t)((seed = seed * 1103515245u + 12345u) / 65536u % (uint32_t)n);
	};
	const auto contains = [](const std::vector<int32_t> &list, int32_t shard) {
		return std::find(list.begin(), list.end(), shard) != list.end();
	};
	for (int iteration = 0; iteration < 3000; iteration++) {
		const int32_t node = one_of(layout.N);
		NodeState &state = states[(size_t)node];
		if (one_of(4) == 0)
			placement.set_failed(node, state.has_failed = !state.has_failed);
		else {
			state.shard = one_of(3) ? layout.home_shard(node) : one_of(layout.S + 1) - 1;
			state.former_shards.clear(), state.extra_shards.clear();
			for (int32_t shard = 0; shard < layout.S; shard++) {
				if (one_of(8) == 0)
					state.former_shards.push_back(shard);
				if (one_of(8) == 0)
					state.extra_shards.push_back(shard);
			}
			placement.update_node(node, state.shard, state.former_shards, state.extra_shards);
		}
		// Adds the nodes that `accepts` takes, by id, each once.
		std::vector<int32_t> expected;
		const auto add = [&](auto &&accepts) {
			for (int32_t other = 0; other < layout.N; other++)
				if (accepts(other, states[(size_t)other]) && !contains(expected, other))
					expected.push_back(other);
		};
		const auto add_present = [&](int32_t shard) {
			add([&](int32_t other, const NodeState &) { return layout.home_shard(other) == shard; });
			add([&](int32_t other, const NodeState &other_state) {
				return layout.home_shard(other) != shard && other_state.shard == shard;
			});
		};
		const auto add_former = [&](int32_t shard) {
			add([&](int32_t, const NodeState &other_state) {
				return contains(other_state.former_shards, shard);
			});
		};
		const auto check_candidates = [&](const ValueName &name) {
			const std::vector<int32_t> nodes = placement.candidate_nodes(graph.candidates(name));
			std::vector<uint64_t> keys;
			for (int32_t other : nodes)
				keys.push_back(*placement.candidate_key(graph.candidates(name), other));
			bool others_have_no_key = true;
			for (int32_t other = 0; other < layout.N; other++)
				others_have_no_key = others_have_no_key &&
					(contains(nodes, other) ||
						!placement.candidate_key(graph.candidates(name), other));
			CHECK(nodes == expected && std::is_sorted(keys.begin(), keys.end()) && others_have_no_key,
				std::format("{} after {}", name.str(), iteration));
			// Visited one key at a time they are the same, and a round from any start comes to each once.
			const Candidates candidates = graph.candidates(name);
			std::vector<uint64_t> one_by_one;
			for (std::optional<uint64_t> key = placement.next_key_from(candidates, 0);
				key && one_by_one.size() <= nodes.size();
				key = placement.next_key_from(candidates, *key + 1))
				one_by_one.push_back(*key);
			const uint64_t start_key = one_of(2)
				? placement.start_key_for(candidates, (uint32_t)one_of(1000))
				: keys.empty() ? 0
					       : keys[(size_t)one_of((int)keys.size())] + (uint64_t)one_of(2);
			Placement::CandidateCursor cursor;
			std::vector<int32_t> round;
			for (std::optional<int32_t> other = placement.advance_cursor(candidates, cursor, start_key);
				other && round.size() <= nodes.size();
				other = placement.advance_cursor(candidates, cursor, start_key))
				round.push_back(*other);
			const auto at_start = std::find_if(nodes.begin(), nodes.end(), [&](int32_t other) {
				return *placement.candidate_key(candidates, other) >= start_key;
			});
			std::vector<int32_t> from_start(at_start, nodes.end());
			from_start.insert(from_start.end(), nodes.begin(), at_start);
			CHECK(one_by_one == keys && round == from_start,
				std::format("{} after {}: one by one", name.str(), iteration));
			expected.clear();
		};
		const int stage = one_of(layout.G);
		for (int rank = 0; rank < 2; rank++)
			add_present(layout.shard(stage, rank)), add_former(layout.shard(stage, rank));
		check_candidates(sum_name(request, stage, 0, 5));
		for (int rank = 0; rank < 2; rank++)
			add_present(layout.shard(stage, rank)), add_former(layout.shard(stage, rank));
		for (int rank = 0; rank < 2 && stage + 1 < layout.G; rank++)
			add_present(layout.shard(stage + 1, rank));
		check_candidates(stage_output_name(request, stage, 5));
		const int32_t shard = one_of(layout.S), asker_shard = (shard + 1 + one_of(layout.S - 1)) % layout.S;
		add_present(shard), add_former(shard);
		check_candidates(partial_sum_name(request, shard, 0, 5));
		add([&](int32_t other, const NodeState &) {
			return layout.assigned_shards_by_node[(size_t)other].count(shard) > 0;
		});
		add_present(shard);
		add([&](int32_t, const NodeState &other_state) { return contains(other_state.extra_shards, shard); });
		check_candidates(weights_name(shard, 0));
		// The askers present on shard `asker_shard`, and the producers present on `shard`, in list order.
		std::vector<int32_t> askers, producers;
		for (const auto &[list, shard] : { std::pair{ &askers, asker_shard }, std::pair{ &producers, shard } })
			for (bool guests : { false, true })
				for (int32_t other = 0; other < layout.N; other++)
					if (states[(size_t)other].shard == shard &&
						(layout.home_shard(other) != shard) == guests &&
						!states[(size_t)other].has_failed)
						list->push_back(other);
		for (size_t index = 0; index < askers.size(); index++)
			CHECK(placement.counterpart(partial_sum_name(request, shard, 0, 5), asker_shard,
				      askers[index]) == (producers.empty() ? -1 : producers[index % producers.size()]),
				std::format("after {}", iteration));
		size_t before = 0;
		for (int rank = 0; rank < 2; before += placement.listed_nodes(layout.shard(stage, rank++)).size())
			CHECK(placement.count_listed_before(stage, layout.shard(stage, rank)) == before);
		CHECK(placement.count_listed_before(stage, layout.shard(stage, 1) + 1) == before &&
			nodes_of_stage(placement, stage).size() == before);
	}
}
